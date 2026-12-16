# Build isolation for the available-title comparison

16 December 2026 (Sydney). Addendum to the [frozen comparison](story-filter-protocol.md),
before the replacement collection. The first run (`story-filter.LoSfBl`)
overlapped unrelated Rust builds at the last case boundary and exit.
Keep it locally for correctness checks. Exclude **all** its timings.

On this shared machine, run `cargo xtask story-filter --news PATH --guard-builds`.
Keep the original worker, cases, clocks, warm-ups, six alternating pairs
and decision criteria. Take a process snapshot before each pair and after
each side, outside the wall timer and peak supervisor. When a compiler,
build tool or another benchmark is present at the start, defer the pair.
If one appears at either later check, discard **both** sides of the pair,
including any partial pair. Record the rejected observations locally and
retry the same round in the same order. This applies to warm-ups too.
Fail on worker or verification errors. Retain the first clear pair in
every slot, irrespective of performance, and the first complete schedule.

The checks detect named processes at boundaries. They cannot exclude
all background activity or detect a job entirely between two snapshots.
