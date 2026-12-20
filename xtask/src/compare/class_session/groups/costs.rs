//! Check every batch before summing a traversal. A batch's answer lifetime
//! ends before the next one starts, so retained heap is a maximum.
use super::super::{counts, layout};
use super::{Call, Case, Events, Input, rows::Batch};
use anyhow::{Context, Result, ensure};
use serde::Serialize;

#[derive(Default, Serialize)]
pub(super) struct Pass {
    pub scored: [usize; 2],
    input_bytes: [u64; 2],
    retained_bytes: [u64; 2],
    allocated_bytes: [u64; 2],
    allocations: [u64; 2],
    reallocations: [u64; 2],
    requests: [u64; 2],
}

impl Pass {
    pub fn qualifies(&self) -> bool {
        [self.retained_bytes, self.allocated_bytes, self.requests]
            .into_iter()
            .all(|[a, b]| b <= a / 2)
    }

    fn add(&mut self, method: usize, c: &Call) -> Result<()> {
        let e = c.events;
        self.scored[method] += c.scored;
        self.retained_bytes[method] = self.retained_bytes[method].max(c.retained_bytes);
        for (total, value) in [
            (&mut self.input_bytes, c.input_bytes),
            (&mut self.allocated_bytes, e.allocated_bytes),
            (&mut self.allocations, e.allocations),
            (&mut self.reallocations, e.reallocations),
            (&mut self.requests, counts::requests(e)?),
        ] {
            total[method] = total[method].checked_add(value).context("pass overflow")?;
        }
        Ok(())
    }
}

impl Batch {
    // Only for the published Rust 1.100.1 arm64 worker. Each bucket holds
    // a borrowed slice iterator (16 B), ID (8 B) and control byte. A table
    // ends with another eight control bytes. Growth replaces the allocation.
    fn grouping(&self, e: &mut Events, sparse: bool, input_bytes: u64) {
        e.allocations += 2;
        e.allocated_bytes += 8 * (self.n + self.distinct) as u64;
        let mut buckets = 4;
        while buckets * 7 / 8 < self.n.min(512) {
            buckets *= 2;
        }
        loop {
            e.allocations += 1;
            e.allocated_bytes += 25 * buckets as u64 + 8;
            if buckets * 7 / 8 >= self.reserve {
                break;
            }
            buckets *= 2;
        }
        if self.n != self.distinct {
            e.allocations += if sparse { 2 } else { 1 };
            e.allocated_bytes += input_bytes;
        }
    }
}

impl Case {
    pub fn costs(
        &self,
        x: &Input,
        batches: &[Batch],
        width: usize,
        active: usize,
        audited: bool,
    ) -> Result<[Pass; 2]> {
        let sparse = self.route == "csr";
        let mut totals = [Pass::default(), Pass::default()];
        for (method, passes) in [&self.all, &self.grouped].into_iter().enumerate() {
            let grouped = method == 1;
            for (calls, total) in passes.iter().zip(&mut totals) {
                ensure!(calls.len() == batches.len(), "missing or extra call");
                for (i, (call, b)) in calls.iter().zip(batches).enumerate() {
                    let m = if grouped { b.distinct } else { b.n };
                    let bytes = if sparse {
                        8 * (m * active + m + 1)
                    } else {
                        4 * m * width
                    };
                    let retained = m * (24 + 16 * x.k) + if m < b.n { 8 * (m + b.n) } else { 0 };
                    let e = call.events;
                    counts::balanced(e)?;
                    ensure!(
                        call.scored == m
                            && call.input_bytes == bytes as u64
                            && call.retained_bytes >= retained as u64
                            && e.allocated_bytes >= call.retained_bytes
                            && e.allocations > m as u64,
                        "unmatched answer or scorer input at batch {i}"
                    );
                    if audited {
                        let mut expected = layout::matrix_mean(x, m);
                        if grouped {
                            b.grouping(&mut expected, sparse, call.input_bytes);
                        }
                        expected.frees = expected.allocations;
                        expected.freed_bytes = expected.allocated_bytes;
                        ensure!(
                            call.retained_bytes == retained as u64 && e == expected,
                            "unexpected heap layout at batch {i} (grouped: {grouped})"
                        );
                    }
                    total.add(method, call)?;
                }
            }
        }
        Ok(totals)
    }
}
