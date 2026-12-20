//! OTTO: retain only the labelled prefixes and their offsets; no dense item pairs.
use anyhow::{Result, ensure};
use serde::Deserialize;
use serde_json::json;
use std::io::{self, BufRead};
use std::time::Instant;
use tabrivet::ranking::{RecentItems, interleave_lists, top_k};

const SESSIONS: usize = 12_899_779;
const EVENTS: usize = 216_716_096;
const K: usize = 20;
const BLOCK: usize = 4096;
const KINDS: [&str; 3] = ["clicks", "carts", "orders"];

#[derive(Deserialize)]
struct Session {
    session: usize,
    events: Vec<Event>,
}

#[derive(Deserialize)]
struct Event {
    aid: u32,
    ts: u64,
    #[serde(rename = "type")]
    kind: Kind,
}

#[derive(Deserialize, Clone, Copy)]
#[serde(rename_all = "lowercase")]
enum Kind {
    Clicks,
    Carts,
    Orders,
}

#[derive(Default)]
struct Hits {
    n: usize,
    seen: usize,
    pop: usize,
    recent: usize,
    mix: usize,
    repeat_hits: usize,
}

impl Hits {
    fn score(
        &mut self,
        prefix: &[u32],
        pop: &[u32],
        list: &[u32],
        target: u32,
        fill: bool,
    ) -> Result<()> {
        // Independent oracle: restart a linear scan of the preferred source at
        // each slot, rather than keeping cursors and a set of displayed IDs.
        let mut unique = Vec::with_capacity(K);
        for i in 0..prefix.len() {
            let item = prefix[if fill { prefix.len() - 1 - i } else { i }];
            if !unique.contains(&item) {
                unique.push(item);
                if unique.len() == K {
                    break;
                }
            }
        }
        ensure!(list.len() == K);
        for (i, item) in list.iter().enumerate() {
            let (first, second) = if !fill && (i + 1) % 5 == 0 {
                (pop, unique.as_slice())
            } else {
                (unique.as_slice(), pop)
            };
            let expected = first.iter().chain(second).find(|x| !list[..i].contains(x));
            ensure!(expected == Some(item), "shelf order mismatch");
        }
        let seen = prefix.contains(&target);
        ensure!(!fill || !unique.contains(&target) || list.contains(&target));
        self.n += 1;
        self.seen += usize::from(seen);
        self.pop += usize::from(pop.contains(&target));
        self.recent += usize::from(unique.contains(&target));
        self.mix += usize::from(list.contains(&target));
        self.repeat_hits += usize::from(seen && list.contains(&target));
        Ok(())
    }
}

fn main() -> Result<()> {
    let fill = std::env::args().nth(1).as_deref() == Some("--fill");
    let start = Instant::now();
    let mut counts = KINDS.map(|_| vec![0.; 2_000_000]);
    let mut items = Vec::with_capacity(EVENTS - SESSIONS);
    let mut targets = Vec::with_capacity(SESSIONS);
    let mut offsets = Vec::with_capacity(SESSIONS + 1);
    offsets.push(0);
    let mut tied = 0;
    let mut line = String::new();
    let mut input = io::stdin().lock();
    while input.read_line(&mut line)? != 0 {
        let Session {
            session,
            mut events,
        } = serde_json::from_str(&line)?;
        ensure!(session == targets.len() && session < SESSIONS && events.len() >= 2);
        ensure!(events.windows(2).all(|p| p[0].ts <= p[1].ts));
        ensure!(events.iter().all(|e| (e.aid as usize) < counts[0].len()));
        let last = events.pop().unwrap();
        tied += usize::from(events.last().unwrap().ts == last.ts);
        targets.push((last.kind as usize, last.aid));
        if !fill {
            events.reverse();
        }
        for e in events {
            counts[e.kind as usize][e.aid as usize] += 1.;
            items.push(e.aid);
        }
        offsets.push(items.len());
        line.clear();
    }
    ensure!(targets.len() == SESSIONS && items.len() == EVENTS - SESSIONS);
    let mut top = Vec::new();
    for freq in counts {
        let ids = top_k(&freq, K)?;
        ensure!(freq[ids[K - 1]] > 0.);
        top.push(ids.into_iter().map(|i| i as u32).collect::<Vec<_>>());
    }
    let fit_s = start.elapsed().as_secs_f64();
    let prefix = |i: usize| &items[offsets[i]..offsets[i + 1]];
    let mut hits = KINDS.map(|_| Hits::default());
    let mut times = Vec::new();
    let mut shelf = RecentItems::new(K)?;
    let mut buffer = vec![[[0; K]; 3]; if fill { BLOCK } else { 0 }];
    for begin in (0..SESSIONS).step_by(BLOCK) {
        let end = (begin + BLOCK).min(SESSIONS);
        let start = Instant::now();
        if fill {
            for (i, output) in (begin..end).zip(&mut buffer) {
                shelf.set_history(prefix(i));
                for (list, pop) in output.iter_mut().zip(&top) {
                    list.copy_from_slice(shelf.fill(pop));
                }
            }
            times.push(start.elapsed().as_nanos() as u64);
            for (j, &(kind, target)) in targets[begin..end].iter().enumerate() {
                hits[kind].score(
                    prefix(begin + j),
                    &top[kind],
                    &buffer[j][kind],
                    target,
                    true,
                )?;
            }
            continue;
        }
        let mut lists = Vec::with_capacity(3);
        for pop in &top {
            lists.push(
                interleave_lists((begin..end).map(prefix), (begin..end).map(|_| pop), 5, K)?
                    .collect::<Vec<_>>(),
            );
        }
        times.push(start.elapsed().as_nanos() as u64);
        for (j, &(kind, target)) in targets[begin..end].iter().enumerate() {
            hits[kind].score(
                prefix(begin + j),
                &top[kind],
                &lists[kind][j],
                target,
                false,
            )?;
        }
    }
    let mut weighted = [0.; 3];
    let mut report = json!({});
    for ((name, h), w) in KINDS.into_iter().zip(hits).zip([0.1, 0.3, 0.6]) {
        for (total, n) in weighted.iter_mut().zip([h.pop, h.recent, h.mix]) {
            *total += w * n as f64 / h.n as f64;
        }
        report[name] = json!({"targets":h.n, "repeats":h.seen, "pop_hits":h.pop,
            "recent_hits":h.recent, "mix_hits":h.mix, "mix_repeat_hits":h.repeat_hits,
            "mix_new_hits":h.mix-h.repeat_hits});
    }
    times.sort_unstable();
    let latency = [50, 95, 99].map(|p| times[(times.len() * p).div_ceil(100) - 1]);
    let result = json!({"sessions":SESSIONS, "events":EVENTS, "fit_events":items.len(),
        "equal_time_boundaries":tied, "fit_s":fit_s, "blocks":times.len(), "block_ns":latency,
        "mix_sessions_s":SESSIONS as f64*1e9/times.iter().sum::<u64>() as f64,
        "peak_bytes":proc_memstat::snapshot().peak_rss, "per_type":report,
        "weighted_recall20":{"pop":weighted[0],"recent":weighted[1],"mix":weighted[2]}});
    println!("{result}");
    Ok(())
}
