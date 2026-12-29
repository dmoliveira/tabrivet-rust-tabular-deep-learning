use super::*;

mod shared;
pub use shared::SharedLinkAudit;

/// Policy for empty secondary IDs. The primary ID is always required.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MissingLink {
    Reject,
    /// An empty cell supplies no constraint. It never joins unrelated rows.
    Ignore,
}

/// Exposure for one additional column. Counts all rows of a divided ID.
#[derive(Debug, Serialize, PartialEq, Eq)]
pub struct LinkAudit {
    pub column: String,
    pub distinct: usize,
    pub divided: usize,
    pub affected_rows: u64,
    pub missing_rows: u64,
}

/// Aggregate linked-group statistics. The contained CSV plan still routes by
/// primary key, so its fold sizes count primary keys and physical rows.
#[derive(Debug)]
pub struct LinkedPlan {
    pub plan: CsvFolds,
    pub components: usize,
    pub largest_component: u64,
    pub distinct_keys: usize,
    pub key_bytes: usize,
}

#[derive(Default)]
struct Budget {
    keys: usize,
    bytes: usize,
}

impl Budget {
    fn insert(&mut self, id: &str) -> Result<()> {
        self.keys += 1;
        self.bytes += id.len();
        ensure!(
            self.keys <= MAX_GROUPS && self.bytes <= MAX_ID_BYTES,
            "linked index exceeds {MAX_GROUPS} IDs or 16 MiB of ID text"
        );
        Ok(())
    }
}

fn secondary(raw: &str, row: u64, missing: MissingLink) -> Result<Option<&str>> {
    if raw.is_empty() && missing == MissingLink::Ignore {
        return Ok(None);
    }
    ensure!(
        raw.trim() == raw,
        "data row {row}: linked ID must be trimmed"
    );
    Ok(Some(key(raw, row)?))
}

#[derive(Default)]
struct Components {
    parent: Vec<usize>,
    size: Vec<usize>,
}

impl Components {
    fn add(&mut self) -> usize {
        let i = self.parent.len();
        self.parent.push(i);
        self.size.push(1);
        i
    }
    fn root(&mut self, mut i: usize) -> usize {
        while i != self.parent[i] {
            self.parent[i] = self.parent[self.parent[i]];
            i = self.parent[i];
        }
        i
    }
    fn join(&mut self, a: usize, b: usize) {
        let (mut x, mut y) = (self.root(a), self.root(b));
        if x == y {
            return;
        }
        if self.size[x] < self.size[y] {
            std::mem::swap(&mut x, &mut y);
        }
        self.parent[y] = x;
        self.size[x] += self.size[y];
    }
}

#[derive(Default)]
struct Exposure {
    first: usize,
    rows: u64,
    divided: bool,
}

impl CsvFolds {
    /// Find secondary IDs that cross the current plan's boundaries. Only
    /// aggregate counts leave this scan; the input fingerprint must match.
    pub fn audit_links(&self, columns: &[&str], missing: MissingLink) -> Result<Vec<LinkAudit>> {
        ensure!(!columns.is_empty(), "supply a secondary ID column");
        let (rows, indices) = Rows::columns(&self.path, &self.group, columns)?;
        let mut counts: Vec<_> = columns
            .iter()
            .map(|_| (BTreeMap::<String, Exposure>::new(), 0u64))
            .collect();
        let mut budget = Budget::default();
        self.visit(
            rows,
            || Ok(()),
            |row, fold, fields| {
                for (&col, (map, blanks)) in indices.iter().zip(&mut counts) {
                    let Some(id) = secondary(fields.raw_field(col), row, missing)? else {
                        *blanks += 1;
                        continue;
                    };
                    if let Some(e) = map.get_mut(id) {
                        e.divided |= e.first != fold;
                        e.rows += 1;
                    } else {
                        budget.insert(id)?;
                        map.insert(
                            id.to_owned(),
                            Exposure {
                                first: fold,
                                rows: 1,
                                divided: false,
                            },
                        );
                    }
                }
                Ok(())
            },
        )?;
        Ok(counts
            .into_iter()
            .zip(columns)
            .map(|((map, missing_rows), &name)| {
                let mut out = LinkAudit {
                    column: name.into(),
                    distinct: map.len(),
                    divided: 0,
                    affected_rows: 0,
                    missing_rows,
                };
                for e in map.into_values().filter(|e| e.divided) {
                    out.divided += 1;
                    out.affected_rows += e.rows;
                }
                out
            })
            .collect())
    }

    /// Keep the transitive closure of records sharing any supplied ID in one
    /// fold. Each column has a separate namespace. The combined index accepts
    /// at most 262,144 distinct keys and 16 MiB of UTF-8 key text.
    pub fn from_linked_csv(
        path: &Path,
        primary: &str,
        columns: &[&str],
        missing: MissingLink,
        folds: usize,
        seed: u64,
    ) -> Result<LinkedPlan> {
        ensure!((2..=1024).contains(&folds), "expected 2 to 1024 folds");
        ensure!(!columns.is_empty(), "supply a secondary ID column");
        let path = path.canonicalize()?;
        let (mut rows, indices) = Rows::columns(&path, primary, columns)?;
        let mut ids = BTreeMap::<String, Group>::new();
        let mut other = vec![BTreeMap::<String, usize>::new(); columns.len()];
        let mut components = Components::default();
        let mut budget = Budget::default();
        let mut id_bytes = 0;
        let mut row = 0;
        while let Some((id, fields)) = rows.next()? {
            row += 1;
            // Only primary keys need nodes. A secondary key points to its
            // first primary, which may subsequently join larger components.
            let node = if let Some(g) = ids.get_mut(id) {
                g.rows += 1;
                g.fold
            } else {
                budget.insert(id)?;
                id_bytes += id.len();
                let node = components.add();
                ids.insert(
                    id.to_owned(),
                    Group {
                        rows: 1,
                        fold: node,
                    },
                );
                node
            };
            for (&col, map) in indices.iter().zip(&mut other) {
                let Some(key) = secondary(fields.raw_field(col), row, missing)? else {
                    continue;
                };
                if let Some(&first) = map.get(key) {
                    components.join(first, node);
                } else {
                    budget.insert(key)?;
                    map.insert(key.to_owned(), node);
                }
            }
        }
        drop(other);
        let input = Dataset {
            rows: rows.count,
            groups: Some(ids.len() as u64),
            sha256: rows.decoder.into_sha256()?,
        };
        // Visit primary IDs in order. Rank components by their first member,
        // independent of input order, union direction or secondary names.
        let mut ranks = vec![usize::MAX; ids.len()];
        let mut totals = Vec::<u64>::new();
        for g in ids.values_mut() {
            let root = components.root(g.fold);
            if ranks[root] == usize::MAX {
                ranks[root] = totals.len();
                totals.push(0);
            }
            g.fold = ranks[root];
            totals[g.fold] += g.rows;
        }
        let components = totals.len();
        let largest_component = totals.iter().copied().max().unwrap_or(0);
        ensure!(
            components >= folds,
            "only {components} connected components for {folds} folds; largest component: {largest_component} rows"
        );
        let split = GroupFolds::from_counts(totals.into_iter().enumerate(), folds, seed)?;
        let mut sizes = vec![FoldSize::default(); folds];
        let mut largest = 0;
        for g in ids.values_mut() {
            g.fold = split.groups[&g.fold].fold;
            largest = largest.max(g.rows);
            sizes[g.fold].rows += g.rows;
            sizes[g.fold].groups += 1;
        }
        let plan = GroupFolds {
            groups: ids,
            sizes,
            largest,
        };
        Ok(LinkedPlan {
            plan: Self {
                path,
                input,
                group: primary.into(),
                id_bytes,
                seed,
                plan,
                config: None,
            },
            components,
            largest_component,
            distinct_keys: budget.keys,
            key_bytes: budget.bytes,
        })
    }
}
