# M5 · can we score the hierarchy with less memory?

Freeze before the paired replay. The original [seasonal reference](README.md)
holds the 30,490 × 1,941 sales table, then materializes 1,913 training totals
per series at each level. At the bottom level one `int64` array alone needs
445 MiB. Converting it to floating point and differencing creates more
arrays of comparable size. Cycle 001 observed 3,245.22 MiB peak RSS.

Compare `run.py` from `8698905` with a reader that loads 1,024 stores/items
at a time into a single row-major panel and computes scales in blocks of at
most 512 groups. Sum in `int64`, preserving the original row order within
groups. Keep daily values, identifiers, revenue weights, 28-day forecasts,
zero-prefix handling and order of the final weighted reductions fixed.
The archive has 48,009,163 bytes, SHA-256
`0349ba38a2efd30d0f5acc6394c1110e140e1a990c650d7b5ca44c5b25dd12f5`.

Use three consecutive, alternating pairs (old/new, new/old, old/new),
fresh processes, no discarded trials, one compute thread. Recheck the ZIP
inside each process. Peak RSS includes verification. Wall seconds cover
reading and joining, forecasting, scoring and checks after verification.
Run no other benchmark during the pairs. Compare all 12 series counts,
level scores and overall WRMSSE exactly to the first published result.
Independently check leading zeros, repeated groups, partial last blocks and
large integer sums. Accept only with lower peak RSS in every pair, median
below 1,024 MiB and median wall no more than 5% above the original. Report
failures and individual values. This measures the **Python reference
evaluation**, not TabRivet inference or a change in forecast quality.
