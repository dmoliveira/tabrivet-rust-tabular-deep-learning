use super::{Case, Events, Input};
use anyhow::{Context, Result, ensure};

pub(super) fn requests(e: Events) -> Result<u64> {
    e.allocations
        .checked_add(e.reallocations)
        .context("request count overflow")
}

pub(super) fn balanced(e: Events) -> Result<()> {
    ensure!(
        e.allocations == e.frees
            && e.allocated_bytes == e.freed_bytes
            && (e.allocations == 0) == (e.allocated_bytes == 0)
            && (e.reallocations == 0 || e.allocations > 0)
            && e.allocations <= e.allocated_bytes,
        "impossible allocator pass"
    );
    requests(e)?;
    Ok(())
}

impl Case {
    pub(super) fn checked_costs(&self, x: &Input) -> Result<[[u64; 2]; 2]> {
        let (a, b) = (self.setup, self.drop);
        ensure!(
            b.allocations == 0
                && b.reallocations == 0
                && b.allocated_bytes == 0
                && b.frees > 0
                && b.freed_bytes == self.buffer_bytes
                && a.frees.checked_add(b.frees) == Some(a.allocations)
                && a.freed_bytes.checked_add(b.freed_bytes) == Some(a.allocated_bytes)
                && a.allocations <= a.allocated_bytes
                && b.frees <= b.freed_bytes
                && self.buffer_bytes >= 16 * x.k as u64,
            "setup and release do not balance"
        );
        // Even an implementation without any temporary allocations must
        // store every owned answer, plus one Vec header per batched row.
        let n = x.rows as u64;
        let batch = self.route != "row";
        let floor = n * (16 * x.k as u64 + if batch { 24 } else { 0 });
        let min_requests = n + if batch { self.calls as u64 } else { 0 };
        for (owned, session) in self.owned.into_iter().zip(self.session) {
            balanced(owned)?;
            balanced(session)?;
            ensure!(
                owned.allocations >= min_requests
                    && owned.allocated_bytes >= floor
                    && owned.allocations - min_requests <= owned.allocated_bytes - floor,
                "missing owned lists"
            );
        }
        let left = self.owned[1];
        let right = self.session[1];
        Ok([
            [
                left.allocated_bytes,
                a.allocated_bytes
                    .checked_add(right.allocated_bytes)
                    .context("byte count overflow")?,
            ],
            [
                requests(left)?,
                requests(a)?
                    .checked_add(requests(right)?)
                    .context("request count overflow")?,
            ],
        ])
    }
}
