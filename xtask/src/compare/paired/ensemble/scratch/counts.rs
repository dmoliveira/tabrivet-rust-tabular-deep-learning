//! Reconstruct the two published 64-bit Rust layouts independently of
//! stats_alloc. Local builds may differ: only enforce the answer floor.
use super::{Case, Dataset};
use crate::compare::calls::Events;
use anyhow::{Result, ensure};

#[derive(Default, PartialEq)]
struct Count {
    allocations: u64,
    reallocations: u64,
    bytes: u64,
    largest: u64,
}

impl Count {
    // Rust 1.100.1: 32-byte Prediction, 24-byte Vec<ClassScore> and
    // 16-byte ClassScore. Neither a direct answer nor a scalar needs an
    // outer buffer. A full classifier owns one probability vector per row.
    fn output(&mut self, c: &Case, classes: u64, n: u64) {
        let outer = match (c.route.as_str(), c.k) {
            ("row", _) => 0,
            (_, 0) => 32,
            _ => 24,
        };
        let inner = if c.k == 0 { 8 * classes } else { 16 * c.k };
        self.allocations += u64::from(outer > 0) + n * u64::from(inner > 0);
        let bytes = n * (outer + inner);
        self.bytes += bytes;
        self.largest = self.largest.max(bytes);
    }

    fn original(&mut self, d: Dataset, c: &Case, n: u64) {
        let width = match d {
            Dataset::Airfoil => 32,
            Dataset::Spam => 48,
            Dataset::Digits => 96,
        };
        let classes = d.classes() as u64;
        let logits = if classes > 2 { classes } else { 1 };
        if matches!(c.route.as_str(), "row" | "rows") {
            self.allocations += 1;
            self.bytes += 4 * n * d.channels() as u64;
        }
        // Three sets of hidden, residual and logit buffers plus a result
        // array even on the direct route (where the caller pops one row).
        let direct = c.route == "row";
        let outer = 32 * n;
        self.allocations += 10;
        self.bytes += 3 * 4 * (2 * width + n * logits) + outer;
        if classes > 0 {
            let capacity = classes.max(4).next_power_of_two();
            self.allocations += n + 1;
            self.reallocations += u64::from(capacity.ilog2() - 2);
            self.bytes += 8 * (n * classes + capacity);
        }
        let retained = if c.k == 0 {
            8 * n * classes + if direct { 0 } else { outer }
        } else {
            // One ordering, one result scratch, then n exact copies. The
            // in-place collect reuses the prediction array for list headers;
            // shrinking to a multiple of 24 adds a request but no growth.
            self.allocations += 2 + n;
            self.bytes += 8 * classes.max(4) + 16 * (c.k.max(4) + n * c.k);
            self.reallocations += u64::from(!direct && !outer.is_multiple_of(24));
            16 * n * c.k + if direct { 0 } else { outer / 24 * 24 }
        };
        self.largest = self.largest.max(retained);
    }
}

impl Case {
    pub(super) fn check_counts(
        &self,
        d: Dataset,
        rows: usize,
        layout: Option<usize>,
    ) -> Result<()> {
        let Events {
            allocations,
            reallocations,
            frees,
            allocated_bytes: bytes,
            freed_bytes,
        } = self.events;
        ensure!(
            allocations == frees
                && bytes == freed_bytes
                && (allocations == 0) == (bytes == 0)
                && allocations <= bytes
                && (reallocations == 0 || allocations > 0)
                && allocations.checked_add(reallocations).is_some()
                && self.max_answer_bytes <= bytes,
            "unbalanced or impossible heap counters"
        );
        let mut owned = Count::default();
        let mut old = Count::default();
        for start in (0..rows).step_by(self.batch) {
            let n = self.batch.min(rows - start) as u64;
            owned.output(self, d.classes() as u64, n);
            if layout == Some(0) {
                old.original(d, self, n);
            }
        }
        // In addition to the minimum payload across *all* calls, leave
        // room for any surplus capacity in the largest returned answer.
        // Every allocation outside those answers needs at least one byte.
        ensure!(
            bytes >= owned.bytes
                && allocations >= owned.allocations
                && self.max_answer_bytes >= owned.largest
                && (owned.largest != 0 || self.max_answer_bytes == 0)
                && self.max_answer_bytes.is_multiple_of(8)
                && (bytes - owned.bytes)
                    .checked_sub(self.max_answer_bytes - owned.largest)
                    .is_some_and(|spare| spare >= allocations - owned.allocations),
            "heap counters incompatible with the answer"
        );
        if let Some(index) = layout {
            let actual = Count {
                allocations,
                reallocations,
                bytes,
                largest: self.max_answer_bytes,
            };
            ensure!(
                actual == if index == 0 { old } else { owned },
                "unexpected published buffer layout"
            );
        }
        Ok(())
    }
}
