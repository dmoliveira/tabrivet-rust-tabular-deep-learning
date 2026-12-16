# Continue at the first missing pair

16 December 2026 (Sydney), before timing the first July–August query
in the [guarded collection](story-filter-isolation.md). `story-filter.pLKOsI`
stopped at the ten-minute wait limit for the first test warm-up.
Neither side started. Both June schedules are complete. Keep all 28
accepted June pairs, including warm-ups. The original attempt logs:

| June stride | SHA-256 |
| ---: | --- |
| 256 | `a9751c941bbedc786e47501b53d889f81e7c07f59c092a6bbcaedd1e0e25fe24` |
| 16 | `f265d873b8af197651c9a9eea42a5cf6538840ee16c180ceade8bd0c1df1394d` |

Continue at July–August stride 256, throughput warm-up, then run
stride 16. Allow a longer wait for a clear start. Use the original
`xtask measure` supervisor (`fd20c21aa0c283411922bd2ce817516df6b042b7d82abfb538f1c27806b8c9c7`)
and `story_filters` worker (`8930f1b6d3813473f87ed14c048c45c8b2266121c2c13442ef741c8891411821`).
Keep the same process checks, pair order, clocks and acceptance rule.
Reconstruct the archive from the first clear pairs in the attempt logs,
the saved inputs and the four direct-product exports. Check it with
the original Rust replay and an independent calculation before publication.
