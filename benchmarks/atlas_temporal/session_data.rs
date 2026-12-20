//! Shared labelled OTTO prefixes. Never include a final event in a fit.
use anyhow::{Result, ensure};
use serde::Deserialize;
use std::io::{self, BufRead};
use tabrivet::ranking::top_k;

pub const SESSIONS: usize = 12_899_779;
pub const EVENTS: usize = 216_716_096;
pub const CATALOG: usize = 2_000_000;
pub const K: usize = 20;
pub const BLOCK: usize = 4096;
pub const KINDS: [&str; 3] = ["clicks", "carts", "orders"];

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

pub struct Sessions {
    pub items: Vec<u32>,
    pub offsets: Vec<usize>,
    pub targets: Vec<(usize, u32)>,
    pub tied: usize,
    pub top: Vec<Vec<u32>>,
}

impl Sessions {
    pub fn prefix(&self, i: usize) -> &[u32] {
        &self.items[self.offsets[i]..self.offsets[i + 1]]
    }
}

pub fn read(reverse: bool) -> Result<Sessions> {
    let mut counts = KINDS.map(|_| vec![0.; CATALOG]);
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
        ensure!(events.iter().all(|e| (e.aid as usize) < CATALOG));
        let last = events.pop().unwrap();
        tied += usize::from(events.last().unwrap().ts == last.ts);
        targets.push((last.kind as usize, last.aid));
        if reverse {
            events.reverse();
        }
        ensure!(events.len() <= EVENTS - SESSIONS - items.len());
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
    Ok(Sessions {
        items,
        offsets,
        targets,
        tied,
        top,
    })
}
