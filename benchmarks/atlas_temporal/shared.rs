//! Compare the same successor lists with and without a shared prefix.
use super::{BLOCK, K, KINDS, Lists, SESSIONS, Sessions, append};
use anyhow::{Result, ensure};
use serde::Serialize;
use serde_json::{Value, json};
use std::time::Instant;
use tabrivet::ranking::{NextItems, RecentItems};

fn generate<const SHARED: bool>(
    data: &Sessions,
    index: &NextItems,
    shelf: &mut RecentItems,
    begin: usize,
    results: &mut [Lists],
) -> u64 {
    let start = Instant::now();
    for (i, lists) in (begin..).zip(results) {
        let prefix = data.prefix(i);
        shelf.set_history(prefix);
        let next = index.after(*prefix.last().unwrap());
        if SHARED {
            shelf.extend_prefix(next);
        }
        for (list, popular) in lists.iter_mut().zip(&data.top) {
            let ids = if SHARED {
                shelf.fill(popular)
            } else {
                shelf.fill_from([next, popular])
            };
            list.copy_from_slice(ids);
        }
    }
    start.elapsed().as_nanos() as u64
}

#[derive(Default, Serialize)]
struct Counts {
    targets: usize,
    pop_hits: usize,
    next_hits: usize,
    next_new_hits: usize,
}

pub(super) fn compare(data: &Sessions, index: &NextItems, trial: usize) -> Result<Value> {
    let mut hits = KINDS.map(|_| Counts::default());
    let mut shelves = [RecentItems::new(K)?, RecentItems::new(K)?];
    let mut buffers = [(); 2].map(|_| vec![[[0; K]; 3]; BLOCK]);
    let mut times = [(); 2].map(|_| Vec::with_capacity(SESSIONS.div_ceil(BLOCK)));
    let mut expected = Vec::with_capacity(K);
    let mut full = 0;
    let mut positions = 0;
    for (block, begin) in (0..SESSIONS).step_by(BLOCK).enumerate() {
        let n = BLOCK.min(SESSIONS - begin);
        let first = (trial - 1 + block) % 2;
        for i in [first, 1 - first] {
            let shelf = &mut shelves[i];
            let output = &mut buffers[i][..n];
            times[i].push(if i == 0 {
                generate::<false>(data, index, shelf, begin, output)
            } else {
                generate::<true>(data, index, shelf, begin, output)
            });
        }
        ensure!(buffers[0][..n] == buffers[1][..n], "changed action list");
        positions += n * KINDS.len() * K;
        for (i, lists) in buffers[0][..n].iter().enumerate() {
            let row = data.prefix(begin + i);
            let (kind, target) = data.targets[begin + i];
            let popular = &data.top[kind];
            expected.clear();
            append(&mut expected, row.iter().rev().copied());
            let next = index.after(*row.last().unwrap());
            append(&mut expected, next.iter().copied());
            full += usize::from(expected.len() == K);
            append(&mut expected, popular.iter().copied());
            ensure!(expected == lists[kind], "unexpected successor order");
            let hit = expected.contains(&target);
            let count = &mut hits[kind];
            count.targets += 1;
            count.pop_hits += usize::from(popular.contains(&target));
            count.next_hits += usize::from(hit);
            count.next_new_hits += usize::from(hit && !row.contains(&target));
        }
    }
    let mut per_type = json!({});
    for (kind, counts) in KINDS.into_iter().zip(hits) {
        per_type[kind] = json!(counts);
    }
    Ok(json!({"trial":trial, "positions":positions, "full":full,
        "per_type":per_type, "block_times":times}))
}
