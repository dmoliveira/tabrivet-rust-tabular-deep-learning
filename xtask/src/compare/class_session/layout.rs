//! Reconstruct the published 64-bit Rust 1.100.1 buffer layouts without
//! running the allocator. Different builds need only satisfy the general
//! balance and owned-answer bounds in `counts`.
use super::{Case, Events, Input};
use anyhow::{Result, ensure};

struct Shape {
    channels: u64,
    numeric: u64,
    categorical: u64,
    hidden: u64,
    classes: u64,
    outputs: u64,
    k: u64,
    mean: bool,
    shared: bool,
}

impl Shape {
    fn new(dataset: &str, mode: &str, k: usize) -> Self {
        let (channels, numeric, categorical, hidden, classes) = match dataset {
            "spam" => (114, 114, 0, 48, 2),
            "digits" => (128, 128, 0, 96, 10),
            "msnbc" => (103, 8, 5, 32, 17),
            _ => unreachable!("validated study dataset"),
        };
        Self {
            channels,
            numeric,
            categorical,
            hidden,
            classes,
            outputs: if classes == 2 { 1 } else { classes },
            k: k as u64,
            mean: mode == "mean",
            shared: mode == "scaled",
        }
    }

    fn setup(&self) -> Events {
        let mut e = Events::default();
        let multi = self.shared || self.mean;
        // The shared network borrows its layers inline. Independent
        // networks retain a Vec of kernel references. Only active
        // categorical channel offsets are retained for a mixed row.
        for bytes in [
            if self.shared {
                0
            } else if self.mean {
                24
            } else {
                8
            },
            4 * self.numeric,
            8 * self.categorical,
            8 * self.hidden,
            4 * self.outputs,
            if multi { 8 * self.classes } else { 0 },
            if multi || self.k > 1 {
                8 * self.classes
            } else {
                0
            },
            if self.k > 1 {
                8 * self.classes
            } else {
                8 * u64::from(multi)
            },
            16 * self.k,
        ] {
            e.allocations += u64::from(bytes != 0);
            e.allocated_bytes += bytes;
        }
        e
    }

    fn owned(&self, e: &mut Events, route: &str, n: u64) {
        // Direct Mean pops a one-row batch. Direct Solo returns the
        // scratch vector itself. Direct Scaled builds one exact list.
        if route != "row" || self.mean {
            e.allocations += 1 + n;
            e.allocated_bytes += n * (24 + 16 * self.k);
        } else if self.shared {
            e.allocations += 1;
            e.allocated_bytes += 16 * self.k;
        }
        if self.shared {
            return; // All other shared scratch is inline for these two fits.
        }
        let raw = matches!(route, "row" | "rows");
        if raw {
            e.allocations += 1;
            e.allocated_bytes += 4 * n * self.channels;
        }
        let members = if self.mean { 3 } else { 1 };
        e.allocations += members;
        e.allocated_bytes += members * 4 * n * self.outputs;
        // Raw one-row means use compact stack activations, including the
        // one-row tail of Digits at batch 32. Matrix inputs take the batch path.
        if !(self.mean && raw && n == 1) {
            e.allocations += 2 * members;
            e.allocated_bytes += members * 8 * self.hidden;
        }
        if self.mean || self.k > 1 {
            let weights = self.classes.max(4).next_power_of_two();
            e.allocations += 1;
            e.reallocations += u64::from(weights.ilog2() - 2);
            e.allocated_bytes += 8 * weights;
        }
        if self.mean {
            e.allocations += 1;
            e.allocated_bytes += 8 * (self.classes * n).max(4);
        } else {
            e.allocations += 1 + u64::from(self.k > 1);
            e.allocated_bytes += 16 * self.k.max(4) + if self.k > 1 { 8 * self.classes } else { 0 };
        }
    }
}

pub(super) fn buffer_bytes(dataset: &str, mode: &str, k: usize) -> usize {
    Shape::new(dataset, mode, k).setup().allocated_bytes as usize
}

pub(super) fn matrix_mean(x: &Input, n: usize) -> Events {
    let mut events = Events::default();
    Shape::new(&x.dataset, "mean", x.k).owned(&mut events, "dense", n as u64);
    events
}

pub(super) fn check(x: &Input, c: &Case) -> Result<()> {
    let layout = Shape::new(&x.dataset, &x.mode, x.k);
    let mut owned = Events::default();
    for start in (0..x.rows).step_by(c.batch) {
        layout.owned(&mut owned, &c.route, c.batch.min(x.rows - start) as u64);
    }
    owned.frees = owned.allocations;
    owned.freed_bytes = owned.allocated_bytes;
    ensure!(
        c.setup == layout.setup() && c.owned == [owned; 2] && c.session == [Events::default(); 2],
        "wrong published allocation layout for {} {} {} {}",
        x.dataset,
        x.mode,
        c.route,
        c.batch
    );
    Ok(())
}
