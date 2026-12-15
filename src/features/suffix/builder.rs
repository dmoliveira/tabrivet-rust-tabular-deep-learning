use super::{MAX_ORDER, SuffixModel, check_ids};
use anyhow::{Result, ensure};

// Two linked lists per context during fitting. Links use one-based IDs
// (zero ends a list), so no per-context allocation or dense state table.
#[derive(Debug, Default)]
struct Node {
    children: u32,
    outcomes: u32,
}

#[derive(Debug)]
struct Link {
    id: u8,
    value: u32,
    next: u32,
}

/// Streaming builder for a [`SuffixModel`]. Each observation supplies
/// exactly one target, independent of other rows and session boundaries.
#[derive(Debug)]
pub struct SuffixBuilder {
    states: usize,
    order: usize,
    max_bytes: usize,
    rows: u32,
    nodes: Vec<Node>,
    links: Vec<Link>,
}

// Two u32 offset arrays (including sentinels), one byte per child,
// then a class byte and u32 count for each nonzero outcome.
fn packed_bytes(nodes: u64, links: u64) -> u64 {
    let children = nodes - 1;
    8 * (nodes + 1) + children + 5 * (links - children)
}

impl SuffixBuilder {
    /// `states` is 2–256; `order` is 0–16. Order zero learns only
    /// overall popularity. `max_bytes` caps the frozen sparse tables
    /// (see [`SuffixModel::storage_bytes`]), not process RAM. Training
    /// also uses a node per suffix and a link per child and outcome.
    pub fn new(states: usize, order: usize, max_bytes: usize) -> Result<Self> {
        ensure!((2..=256).contains(&states), "expected 2..=256 states");
        ensure!(order <= MAX_ORDER, "suffix order must be 0..={MAX_ORDER}");
        ensure!(max_bytes >= 21, "need 21 bytes for one global count");
        Ok(Self {
            states,
            order,
            max_bytes,
            rows: 0,
            nodes: vec![Node::default()],
            links: Vec::new(),
        })
    }

    fn list(&self, mut head: u32) -> impl Iterator<Item = (usize, &Link)> {
        std::iter::from_fn(move || {
            let i = head.checked_sub(1)? as usize;
            let link = &self.links[i];
            head = link.next;
            Some((i, link))
        })
    }

    /// Count one training target after an oldest-first history. Counts
    /// the empty suffix and each length through `min(order, history.len())`.
    /// To train on every event in a session, call once per prediction point.
    /// Accepts at most `u32::MAX` targets. Errors never count part of a row.
    pub fn observe(&mut self, history: &[u8], next: u8) -> Result<()> {
        ensure!(
            usize::from(next) < self.states,
            "next event ID out of bounds"
        );
        ensure!(self.rows < u32::MAX, "too many next-event observations");
        check_ids(self.states, history)?;
        let depth = self.order.min(history.len());
        let mut nodes = [0; MAX_ORDER + 1];
        let mut outcomes = [None; MAX_ORDER + 1];
        let mut common = 0;
        for &event in history.iter().rev().take(depth) {
            let head = self.nodes[nodes[common]].children;
            let Some((_, link)) = self.list(head).find(|(_, link)| link.id == event) else {
                break;
            };
            common += 1;
            nodes[common] = link.value as usize;
        }
        for i in 0..=common {
            let head = self.nodes[nodes[i]].outcomes;
            outcomes[i] = self
                .list(head)
                .find(|(_, link)| link.id == next)
                .map(|(j, _)| j);
        }
        let new_links = depth - common
            + outcomes[..=depth]
                .iter()
                .filter(|link| link.is_none())
                .count();
        let n = self.nodes.len() as u64 + (depth - common) as u64;
        let links = self.links.len() as u64 + new_links as u64;
        ensure!(
            links <= u64::from(u32::MAX) && packed_bytes(n, links) <= self.max_bytes as u64,
            "suffix tables exceed the index limit or {} bytes",
            self.max_bytes
        );
        self.nodes.try_reserve(depth - common)?;
        self.links.try_reserve(new_links)?;
        for i in common..depth {
            nodes[i + 1] = self.nodes.len();
            let parent = &mut self.nodes[nodes[i]];
            self.links.push(Link {
                id: history[history.len() - 1 - i],
                value: nodes[i + 1] as u32,
                next: parent.children,
            });
            parent.children = self.links.len() as u32;
            self.nodes.push(Node::default());
        }
        for i in 0..=depth {
            if let Some(index) = outcomes[i] {
                self.links[index].value += 1;
            } else {
                let node = &mut self.nodes[nodes[i]];
                self.links.push(Link {
                    id: next,
                    value: 1,
                    next: node.outcomes,
                });
                node.outcomes = self.links.len() as u32;
            }
        }
        self.rows += 1;
        Ok(())
    }

    /// Freeze the training counts into deterministic, sorted sparse rows.
    /// Requires at least one training observation.
    pub fn finish(self) -> Result<SuffixModel> {
        ensure!(self.rows > 0, "empty suffix training data");
        let n = self.nodes.len();
        let nnz = self.links.len() - (n - 1);
        let mut model = SuffixModel {
            states: self.states,
            order: self.order,
            children: Vec::with_capacity(n + 1),
            events: Vec::with_capacity(n - 1),
            offsets: Vec::with_capacity(n + 1),
            labels: Vec::with_capacity(nnz),
            counts: Vec::with_capacity(nnz),
            pool: None,
            source: None,
        };
        let mut queue = Vec::with_capacity(n);
        queue.push(0u32);
        let mut entries = Vec::with_capacity(self.states);
        for i in 0..n {
            let node = &self.nodes[queue[i] as usize];
            model.children.push(model.events.len() as u32);
            model.offsets.push(model.counts.len() as u32);
            for (head, ids, values) in [
                (node.children, &mut model.events, &mut queue),
                (node.outcomes, &mut model.labels, &mut model.counts),
            ] {
                entries.clear();
                entries.extend(self.list(head).map(|(_, link)| (link.id, link.value)));
                entries.sort_unstable_by_key(|&(id, _)| id);
                for &(id, value) in &entries {
                    ids.push(id);
                    values.push(value);
                }
            }
        }
        model.children.push(model.events.len() as u32);
        model.offsets.push(model.counts.len() as u32);
        debug_assert_eq!(
            model.storage_bytes() as u64,
            packed_bytes(n as u64, self.links.len() as u64)
        );
        Ok(model)
    }
}
