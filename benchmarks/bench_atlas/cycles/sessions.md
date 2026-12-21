# OTTO · which products get the last few slots?

In [pass 006](006.md), reserving every fifth slot for a popular product added **17,032 hits** but lowered weighted Recall@20 by **0.6916 percentage points** compared with recency alone. Orders account for 4.35% of targets but carry 60% of the score.

![Mix versus Recent: change in hits and contribution to weighted recall by action](sessions.svg)

**Recent** takes the last 20 distinct products, newest first. **Mix** gives popularity priority at ranks 5, 10, 15 and 20. **Fill** keeps all recent products on the list and uses popularity only for open slots. All three lists skip duplicates.

| Policy | Hits | Click R@20 | Cart R@20 | Order R@20 | Weighted R@20 ↑ |
|---|---:|---:|---:|---:|---:|
| Popularity | 132,544 | 0.009866 | 0.021947 | 0.008817 | 0.012861 |
| Recent | 5,145,937 | 0.353567 | 0.865722 | 0.952454 | 0.866545 |
| Mix | 5,162,969 | 0.355580 | 0.864937 | 0.940984 | 0.859630 |
| Fill | 5,189,380 | 0.357218 | 0.865913 | 0.952596 | 0.867053 |

## Repeat and new products

Fill kept all **5,145,937** recent hits and added **43,443** hits on products new to the session. A repeat is a product that appeared anywhere before the final event. The same product can count as a hit in many sessions.

| Action | Weight | Repeat targets | New targets | Recent hits | Mix repeat hits | Mix new hits | Fill new hits |
|---|---:|---:|---:|---:|---:|---:|---:|
| Clicks | 10% | 4,243,389 | 7,609,233 | 4,190,700 | 4,170,270 | 44,282 | 43,270 |
| Carts | 30% | 421,842 | 63,925 | 420,539 | 420,061 | 97 | 93 |
| Orders | 60% | 545,902 | 15,488 | 534,698 | 528,173 | 86 | 80 |

For each action, divide hits by all its targets and multiply by its weight. The contributions below are the changes in that weighted term, in percentage points. Repeat changes are net counts. The saved totals cannot identify individual sessions that switched from a hit to a miss.

| Mix minus Recent | Repeat hit change | New hits | Net hit change | Weighted change (pp) |
|---|---:|---:|---:|---:|
| Clicks | -20,430 | 44,282 | +23,852 | +0.0201 |
| Carts | -478 | 97 | -381 | -0.0235 |
| Orders | -6,525 | 86 | -6,439 | -0.6882 |
| All | -27,433 | 44,465 | +17,032 | -0.6916 |

The same 12,899,779 sessions supply one target each. The last two events share a timestamp in 251,151 sessions. File order breaks ties. Popularity comes from all session prefixes, which can include events later than another session’s target. All action counts matched pass 006 in **6/6** passes.

## Generation cost by pass

Both Rust workers produce three lists before checking the final action. Each times 3,150 blocks of up to 4,096 sessions, including the final 1,475. Generation excludes reading the archive, building popularity counts and checking hits. Mix allocates lists per block. Fill copies them into a reusable buffer. These are separate shared-host jobs.

| Pass | Policy | Weighted R@20 ↑ | Read + fit s | Generate s | Sessions/s | Block p50 / p95 / p99 ms | Rust peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| [001](001.md) | Mix | 0.859630 | 34.89 | 10.845 | 1,189,439 | 2.998 / 5.602 / 6.587 | 1,122.69 |
| [001](001.md) | Fill | 0.867053 | 40.47 | 3.002 | 4,296,645 | 0.952 / 1.112 / 1.195 | 1,121.75 |
| [002](002.md) | Mix | 0.859630 | 26.35 | 7.661 | 1,683,831 | 2.354 / 3.084 / 3.580 | 1,122.73 |
| [002](002.md) | Fill | 0.867053 | 24.67 | 1.749 | 7,376,429 | 0.554 / 0.588 / 0.614 | 1,121.70 |
| [003](003.md) | Mix | 0.859630 | 28.10 | 8.335 | 1,547,755 | 2.583 / 3.084 / 3.283 | 1,122.50 |
| [003](003.md) | Fill | 0.867053 | 26.27 | 2.291 | 5,630,284 | 0.690 / 0.914 / 1.050 | 1,121.72 |
| [004](004.md) | Mix | 0.859630 | 95.95 | 20.768 | 621,137 | 5.784 / 10.090 / 22.188 | 1,122.30 |
| [004](004.md) | Fill | 0.867053 | 48.13 | 3.188 | 4,046,303 | 0.988 / 1.287 / 1.538 | 1,121.72 |
| [005](005.md) | Mix | 0.859630 | 42.00 | 14.764 | 873,756 | 4.801 / 5.827 / 6.146 | 1,122.75 |
| [005](005.md) | Fill | 0.867053 | 47.38 | 4.154 | 3,105,679 | 1.173 / 1.983 / 3.847 | 1,117.94 |
| [006](006.md) | Mix | 0.859630 | 36.47 | 10.819 | 1,192,365 | 3.420 / 4.002 / 4.213 | 1,122.64 |
| [006](006.md) | Fill | 0.867053 | 33.44 | 2.518 | 5,123,961 | 0.788 / 0.943 / 1.009 | 1,121.72 |

[Protocol and replay](../../atlas_temporal/session.md) · [Full job times](durations.md#inside-the-companion-jobs) · [Separate next-product study](../../atlas_temporal/successors-scores.md) · [Rebuild](README.md#generate-and-verify-a-report)
