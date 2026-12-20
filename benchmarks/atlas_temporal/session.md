# OTTO · does popularity help a shopper return to an item?

Exploratory after seeing the [popularity control](README.md). Freeze this
comparison before scoring. Same labelled training archive, per-session
prefixes, global prefix-only type counts, final-event targets and 0.1 / 0.3 /
0.6 weighted Recall@20 ↑. No random choices, tuning, user features or test
submission. Preserve file order for equal timestamps. No common calendar
cutoff: another session's prefix may be later than this session's target.

* **Popularity:** `ranking::top_k` over prefix counts, smaller IDs win ties.
  Require exact agreement with the published independent Python counts.
* **Recent:** take the last 20 distinct items, newest first, regardless of
  action. No fill. Report hits on repeats and previously unseen items
  separately, where “seen” means in this session's prefix.
* **Mix:** `ranking::interleave_lists` with all prefix items in reverse order
  and popularity in slots 5, 10, 15 and 20. Fill short lists from the other
  source, skipping duplicates. Build all three action lists before looking at
  the target type. Validate the entire scored list per session independently
  with direct membership tests. Report all scores even if mixing hurts.

Use 12,899,779 labelled sessions; one Rust CPU thread, one release run, no
warm-up on the shared host. Fit wall covers streamed JSON parsing, waiting
for Python to inflate the ZIP, holding prefixes and targets apart, counting
and top-k. Time each block of 4,096 sessions (including the last short one)
for three-list generation only, excluding verification, metrics and transport.
Report nearest-rank block p50/p95/p99, throughput, process peak RSS including
in-memory histories and audit, and end-to-end wall after SHA-256 verification.
These measurements are distinct from the control's vectorized hit counting.
No scores, IDs, histories or lists are written per request.

```sh
cargo build --locked --release --no-default-features --example atlas_sessions
python3 -B benchmarks/atlas_temporal/session.py ../BenchAtlas target/release/examples/atlas_sessions
```

## What did reserved slots cost?

[All suffixes](session.json) matched the independent popularity totals
and every scored mixed list passed the direct ordering check. The mix
improved on popularity, but **lost to recency**. Of 561,390 orders,
545,902 were for a product already in the session. Mixing found only 86
new products among those orders while dropping 6,525 repeat hits.

| Recall@20 ↑ | Popularity | Recent | Mix |
|---|---:|---:|---:|
| Clicks | 0.009866 | 0.353567 | 0.355580 |
| Carts | 0.021947 | 0.865722 | 0.864937 |
| Orders | 0.008817 | 0.952454 | 0.940984 |
| Weighted | 0.012861 | 0.866545 | 0.859630 |

Generation: 613,871 sessions/s, block p50 / p95 / p99 5.83 / 9.46 /
23.57 ms. Fit 136.92 s, total 169.60 s, Rust peak 1,122.23 MiB.
There were 251,151 timestamp ties at the prefix boundary.

## Follow-up protocol · fill only unused slots

Exploratory, fixed after the above comparison. Same archive, prefixes,
priors, targets, metrics and clocks. Keep the first 20 distinct recent
products. For each of the three actions, append the most popular remaining
IDs until full. Use `RecentItems` on chronological input; time selection,
three fills and copying to a reused output buffer. Check each scored list
against independent direct deduplication and preserve all original recent
hits. Require a strict weighted improvement over unfilled recency to suggest
this for the measured task. No paired speed comparison across these runs.
Repeat the command above with `--fill`.

### Result

The [fill-only replay](fill.json) kept **all 5,145,937 recent hits** and
added **43,443 hits** on products new to the session. Weighted Recall@20
rose from 0.866545 to **0.867053**. The improvement is small. Filling
helped mainly with clicks; an order for a new product was still rare.

| Target | Added hits / new targets | Fill-only Recall@20 ↑ |
|---|---:|---:|
| Click | 43,270 / 7,609,233 | 0.357218 |
| Cart | 93 / 63,925 | 0.865913 |
| Order | 80 / 15,488 | 0.952596 |

The worker produced all three lists at 2,110,994 sessions/s. Block
p50 / p95 / p99 was 1.325 / 3.662 / 14.536 ms, fit 166.23 s, total
186.57 s, Rust peak 1,121.19 MiB including stored histories for verification.
The timings come from separate runs with different allocation strategies.
