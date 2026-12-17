# Resume the interrupted Float32 latency warm-up

17 December 2026 (Sydney), before resuming [the original collection](dense-filter-protocol.md).
The outer 5,300-second launcher stopped the collector during its
Float32 latency warm-up on the shared machine. The measurement
supervisor lost its output pipe. The interrupted pair has no final
guard check or complete record, so it cannot be accepted.

Keep both window exports, all seven accepted Float32 throughput pairs
(including its warm-up) and all 17 recorded build overlaps. The
original `f32-builds.jsonl` contains 38 process records and 2,989
one-second deferrals. Its SHA-256 before appending is
`eda3fc1473df199eb0df69af894f4aaaa8ba12dbe041c7c947907aac1477163a`.
There is no Int8 ledger yet.

Continue at the first missing **whole** pair, Float32 latency round
zero. Use the same release `dense_filter` executable
(`643a22ed609817efdd728b4087290af36d1139da6b0e9fe0200c94e5996c12cf`)
and `xtask measure` supervisor
(`116d30ba4d456a1af682f31c0efc3d3644ab448f9a1ff5c51a7069ee219a9cfd`).
Use the original [build guard](story-filter-isolation.md), clocks,
order, digest checks and thresholds. Take the first clear pair in
each remaining slot, including the interrupted warm-up.

Only waits attached to recorded attempts survive the interruption.
Count these and rejected process wall times against the one-hour
limit for the restarted slot. Exclude downtime and unrecorded waiting
from that limit. The public deferral and process counts therefore
cover recorded attempts only. Preserve the original prefix separately,
check it byte for byte and replay both complete ledgers in Rust.
