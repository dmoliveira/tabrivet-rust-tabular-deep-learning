# When does the recommender search?

In [pass 006](006.md), most requests on both datasets used popularity fallback. The overall median includes those cheap calls. For the cost of searching the index, read the Search column in [latency by pass](#latency-by-pass).

![Share of requests and measured time spent on cosine search](recommendations.svg)

* **All Beauty:** 8.80% of requests accounted for 90.05% of native request time. The NDCG@10 difference against popularity was **+0.014280** on those requests and **+0.001256** overall.
* **RetailRocket:** 45.95% of requests accounted for 99.91% of native request time. The Recall@20 difference against popularity was **+0.393110** on those requests and **+0.180619** overall.

The recommender searches by item similarity when the shopper’s last product was in the pre-test catalogue. Otherwise it returns the same list as the popularity control. The overall gain is therefore the gain on searches times the fraction of requests that searched.

## Who benefits in pass 006?

Each shopper and timestamp forms one request. Score the whole group before updating its history. Average over requests, keeping unreachable products in the denominator. Higher is better. Repeat counts refer to targets previously seen by this shopper.

| Dataset · metric | Group | Requests | Reachable / targets | Repeats | Popularity | Native |
|---|---|---:|---:|---:|---:|---:|
| All Beauty · NDCG@10 | All | 14,212 | 11,334 / 14,212 | 15 | 0.007131 | 0.008387 |
| All Beauty · NDCG@10 | Search | 1,250 | 855 / 1,250 | 15 | 0.003488 | 0.017768 |
| All Beauty · NDCG@10 | Fallback | 12,962 | 10,479 / 12,962 | 0 | 0.007482 | 0.007482 |
| All Beauty · NDCG@10 | Cold users | 13,049 | 10,572 / 13,049 | 6 | 0.007432 | 0.008157 |
| All Beauty · NDCG@10 | Contains unseen | 2,878 | 0 / 2,878 | 0 | 0.000000 | 0.000000 |
| RetailRocket · Recall@20 | All | 246,746 | 232,098 / 246,924 | 52,168 | 0.011821 | 0.192440 |
| RetailRocket · Recall@20 | Search | 113,370 | 109,908 / 113,530 | 49,629 | 0.009648 | 0.402759 |
| RetailRocket · Recall@20 | Fallback | 133,376 | 122,190 / 133,394 | 2,539 | 0.013668 | 0.013668 |
| RetailRocket · Recall@20 | Cold users | 204,511 | 192,743 / 204,630 | 36,084 | 0.012712 | 0.171986 |
| RetailRocket · Recall@20 | Contains unseen | 14,823 | 17 / 14,843 | 2,532 | 0.000000 | 0.000101 |
| RetailRocket · Recall@20 | Transactions | 1,765 | 1,823 / 1,897 | 1,840 | 0.016619 | 0.732153 |

Search and Fallback add up to All. The other groups overlap. Cold users first appear during the test and can later supply a known product. Contains unseen means at least one target was outside the catalogue. Transactions rescore the lists on purchases alone. Only **57 of 1,897** purchased targets were new to the shopper. [Repeat and discovery hits](../../atlas_events/history-scores.md).

All slice counts and scores matched the latest pass in **6/6** passes, including this one. These runs reuse the same holdouts. Matching scores cannot establish identical lists. See the [paired list check](../../atlas_events/#visiting-only-shared-products).

## Latency by pass

Each row covers one chronological replay. Times are **µs per request**, nearest rank, including zero timer ticks. A reported 0.000 means the timer could not resolve the duration. The last two columns sum the measured request intervals in **milliseconds**.

| Pass | Dataset | All p50 / p95 / p99 | Search p50 / p95 / p99 | Search ms | Fallback ms |
|---|---|---:|---:|---:|---:|
| [001](001.md) | All Beauty | 0.000 / 0.583 / 3.125 | 0.709 / 6.125 / 17.500 | 2.059 | 0.204 |
| [002](002.md) | All Beauty | 0.041 / 0.958 / 5.500 | 1.208 / 10.917 / 29.709 | 3.699 | 0.298 |
| [003](003.md) | All Beauty | 0.000 / 1.375 / 8.959 | 1.708 / 21.083 / 51.708 | 7.620 | 0.235 |
| [004](004.md) | All Beauty | 0.000 / 0.583 / 3.333 | 0.708 / 6.875 / 18.791 | 2.178 | 0.194 |
| [005](005.md) | All Beauty | 0.000 / 0.792 / 4.500 | 0.959 / 9.875 / 25.375 | 3.085 | 0.190 |
| [006](006.md) | All Beauty | 0.000 / 0.500 / 2.958 | 0.667 / 6.000 / 16.250 | 1.909 | 0.211 |
| [001](001.md) | RetailRocket | 0.042 / 38.625 / 181.625 | 6.958 / 62.458 / 211.458 | 2,146.419 | 1.949 |
| [002](002.md) | RetailRocket | 0.042 / 89.584 / 371.375 | 15.375 / 160.959 / 448.875 | 5,125.169 | 4.820 |
| [003](003.md) | RetailRocket | 0.042 / 76.500 / 334.250 | 13.416 / 129.542 / 395.166 | 4,168.619 | 3.361 |
| [004](004.md) | RetailRocket | 0.042 / 42.125 / 196.791 | 7.791 / 70.584 / 231.208 | 2,366.130 | 2.081 |
| [005](005.md) | RetailRocket | 0.042 / 41.875 / 194.375 | 7.708 / 68.125 / 227.417 | 2,333.945 | 2.060 |
| [006](006.md) | RetailRocket | 0.042 / 38.583 / 179.417 | 7.083 / 62.000 / 208.250 | 2,136.751 | 1.914 |

Search includes filling any open slots with popular items. Fallback time is the difference between the two sums. The saved summaries cannot recover fallback percentiles. The separate popularity control runs on every request.

## Cost of the replay

Build is the median of five runs, including popularity construction. Worker wall includes the pipe, five builds and both serving methods. Job wall also covers input preparation, independent checks and scoring. Rust and Python peaks are separate process high-water marks.

| Pass | Dataset | Build ms | Worker s | Job s | Rust MiB | Python MiB |
|---|---|---:|---:|---:|---:|---:|
| [001](001.md) | All Beauty | 14.918 | 0.103 | 3.346 | 58.75 | 295.38 |
| [001](001.md) | RetailRocket | 66.117 | 2.578 | 8.705 | 159.97 | 1,038.89 |
| [002](002.md) | All Beauty | 30.160 | 0.200 | 7.322 | 59.25 | 300.20 |
| [002](002.md) | RetailRocket | 209.471 | 6.457 | 19.806 | 159.41 | 1,040.22 |
| [003](003.md) | All Beauty | 31.306 | 0.213 | 5.743 | 64.70 | 297.45 |
| [003](003.md) | RetailRocket | 132.236 | 5.061 | 17.366 | 158.55 | 1,039.84 |
| [004](004.md) | All Beauty | 15.979 | 0.110 | 3.604 | 58.73 | 296.19 |
| [004](004.md) | RetailRocket | 100.564 | 3.058 | 10.717 | 164.38 | 1,038.95 |
| [005](005.md) | All Beauty | 16.114 | 0.112 | 3.909 | 58.70 | 294.75 |
| [005](005.md) | RetailRocket | 66.374 | 2.794 | 10.107 | 158.30 | 1,039.02 |
| [006](006.md) | All Beauty | 14.165 | 0.100 | 3.303 | 58.64 | 295.05 |
| [006](006.md) | RetailRocket | 59.668 | 2.547 | 8.480 | 159.88 | 1,039.12 |

[Event protocol](../../atlas_events/PROTOCOL.md) · [Replay](../../atlas_events/#reproduction) · [Full-pass history](trends.md) · [Rebuild](README.md#generate-and-verify-a-report)
