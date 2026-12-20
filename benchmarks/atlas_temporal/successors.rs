//! Fill spare OTTO slots with next-item counts before falling back to popularity.
mod session_data;
mod shared;
use anyhow::{Result, ensure};
use serde::Serialize;
use serde_json::{Value, json};
use session_data::{BLOCK, CATALOG, EVENTS, K, KINDS, SESSIONS, Sessions};
use std::{cmp::Reverse, collections::HashMap, time::Instant};
use tabrivet::ranking::{NextItems, RecentItems};

type Lists = [[u32; K]; 3];

fn audit(data: &Sessions, index: &NextItems) -> Result<Value> {
    let mut selected = vec![false; CATALOG];
    for id in (0..CATALOG).step_by(4096) {
        selected[id] = true;
    }
    for &id in data.top.iter().flatten() {
        selected[id as usize] = true;
    }
    let mut counts = HashMap::<u32, HashMap<u32, usize>>::new();
    let mut total = 0;
    for i in 0..SESSIONS {
        let row = data.prefix(i);
        for (&from, &to) in row.iter().zip(&row[1..]) {
            if from != to {
                total += 1;
                if selected[from as usize] {
                    *counts.entry(from).or_default().entry(to).or_default() += 1;
                }
            }
        }
    }
    ensure!(total == index.transitions());
    let (mut links, mut checked) = (0, 0);
    for (from, verify) in selected.into_iter().enumerate() {
        let actual = index.after(from as u32);
        ensure!(actual.len() <= K);
        for (i, &to) in actual.iter().enumerate() {
            ensure!((to as usize) < CATALOG && to as usize != from && !actual[..i].contains(&to));
        }
        links += actual.len();
        if verify {
            let mut row: Vec<_> = counts
                .remove(&(from as u32))
                .unwrap_or_default()
                .into_iter()
                .collect();
            row.sort_unstable_by_key(|&(id, n)| (Reverse(n), id));
            ensure!(actual.iter().copied().eq(row.iter().take(K).map(|r| r.0)));
            checked += 1;
        }
    }
    ensure!(counts.is_empty());
    Ok(json!({"sources_checked":checked, "links":links, "transitions":total}))
}

fn generate(
    data: &Sessions,
    index: Option<&NextItems>,
    shelf: &mut RecentItems,
    begin: usize,
    results: &mut [Lists],
) -> u64 {
    let start = Instant::now();
    for (i, lists) in (begin..).zip(results) {
        let row = data.prefix(i);
        shelf.set_history(row);
        let next = index.map(|idx| idx.after(*row.last().unwrap()));
        for (list, popular) in lists.iter_mut().zip(&data.top) {
            let output = match next {
                Some(items) => shelf.fill_from([items, popular]),
                None => shelf.fill(popular),
            };
            list.copy_from_slice(output);
        }
    }
    start.elapsed().as_nanos() as u64
}

#[derive(Default, Serialize)]
struct Hits {
    targets: usize,
    repeats: usize,
    pop_hits: usize,
    recent_hits: usize,
    fill_hits: usize,
    next_hits: usize,
    fill_new_hits: usize,
    next_new_hits: usize,
    gained: usize,
    lost: usize,
    repeat_losses: usize,
}

fn append(list: &mut Vec<u32>, source: impl Iterator<Item = u32>) {
    for id in source {
        if list.len() == K {
            break;
        }
        if !list.contains(&id) {
            list.push(id);
        }
    }
}

impl Hits {
    fn score(
        &mut self,
        prefix: &[u32],
        next: &[u32],
        popular: &[u32],
        target: u32,
        baseline: &[u32],
        candidate: &[u32],
    ) -> Result<()> {
        let mut expected = Vec::with_capacity(K);
        append(&mut expected, prefix.iter().rev().copied());
        let recent = expected.contains(&target);
        let keep = expected.len();
        append(&mut expected, popular.iter().copied());
        ensure!(expected == baseline, "popularity fill order");
        expected.truncate(keep);
        append(&mut expected, next.iter().chain(popular).copied());
        ensure!(expected == candidate, "successor fill order");
        let seen = prefix.contains(&target);
        let before = baseline.contains(&target);
        let after = candidate.contains(&target);
        ensure!(
            !seen || (before == recent && after == recent),
            "lost repeat"
        );
        self.targets += 1;
        self.repeats += usize::from(seen);
        self.pop_hits += usize::from(popular.contains(&target));
        self.recent_hits += usize::from(recent);
        self.fill_hits += usize::from(before);
        self.next_hits += usize::from(after);
        self.fill_new_hits += usize::from(!seen && before);
        self.next_new_hits += usize::from(!seen && after);
        self.gained += usize::from(after && !before);
        self.lost += usize::from(before && !after);
        self.repeat_losses += usize::from(seen && before && !after);
        Ok(())
    }
}

fn clocks(mut times: Vec<u64>) -> Value {
    let total = times.iter().sum::<u64>();
    times.sort_unstable();
    let latency = [50, 95, 99].map(|p| times[(times.len() * p).div_ceil(100) - 1]);
    json!({"total_ns":total, "block_ns":latency, "sessions_s":SESSIONS as f64*1e9/total as f64})
}

fn discovery(data: &Sessions, index: &NextItems) -> Result<Value> {
    let mut hits = KINDS.map(|_| Hits::default());
    let mut shelf = RecentItems::new(K)?;
    let mut buffers = [(); 2].map(|_| vec![[[0; K]; 3]; BLOCK]);
    let mut times = [Vec::new(), Vec::new()];
    for (block, begin) in (0..SESSIONS).step_by(BLOCK).enumerate() {
        let n = BLOCK.min(SESSIONS - begin);
        for i in [block % 2, 1 - block % 2] {
            times[i].push(generate(
                data,
                (i == 1).then_some(index),
                &mut shelf,
                begin,
                &mut buffers[i][..n],
            ));
        }
        for (j, &(kind, target)) in data.targets[begin..begin + n].iter().enumerate() {
            let prefix = data.prefix(begin + j);
            hits[kind].score(
                prefix,
                index.after(*prefix.last().unwrap()),
                &data.top[kind],
                target,
                &buffers[0][j][kind],
                &buffers[1][j][kind],
            )?;
        }
    }
    let mut scores = [0.; 2];
    let mut per_type = json!({});
    for ((kind, row), weight) in KINDS.into_iter().zip(hits).zip([0.1, 0.3, 0.6]) {
        for (score, n) in scores.iter_mut().zip([row.fill_hits, row.next_hits]) {
            *score += weight * n as f64 / row.targets as f64;
        }
        per_type[kind] = json!(row);
    }
    let [fill, next] = times.map(clocks);
    Ok(json!({"fill":fill, "next":next, "per_type":per_type,
        "weighted_recall20":{"fill":scores[0],"next":scores[1]}}))
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let trial = match args.as_slice() {
        [] => None,
        [flag, n] if flag == "--shared" => {
            let n: usize = n.parse()?;
            ensure!((1..=4).contains(&n), "expected a trial from 1 to 4");
            Some(n)
        }
        _ => anyhow::bail!("expected no options or --shared TRIAL"),
    };
    let start = Instant::now();
    let data = session_data::read(false)?;
    let prepare_s = start.elapsed().as_secs_f64();
    let budget = NextItems::fit_bytes(CATALOG, data.items.len(), K)?;
    let start = Instant::now();
    let index = NextItems::fit(CATALOG, &data.offsets, &data.items, K, 1 << 30)?;
    let build_s = start.elapsed().as_secs_f64();
    let audit = audit(&data, &index)?;
    let mut result = match trial {
        Some(n) => shared::compare(&data, &index, n)?,
        None => discovery(&data, &index)?,
    };
    let setup = json!({"sessions":SESSIONS, "events":EVENTS, "fit_events":data.items.len(),
        "equal_time_boundaries":data.tied, "prepare_s":prepare_s, "build_s":build_s,
        "index_bytes":index.storage_bytes(), "fit_budget_bytes":budget, "audit":audit,
        "blocks":SESSIONS.div_ceil(BLOCK), "peak_bytes":proc_memstat::snapshot().peak_rss});
    let Value::Object(fields) = setup else {
        unreachable!()
    };
    result.as_object_mut().unwrap().extend(fields);
    println!("{result}");
    Ok(())
}
