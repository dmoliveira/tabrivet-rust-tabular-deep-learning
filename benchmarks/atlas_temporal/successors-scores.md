# OTTO · fill open slots with likely next products

The successor list **improved weighted Recall@20** (0.867053 → 0.900179). Both methods kept all 5,145,937 recent-item hits. This replay uses known targets and a session-local cutoff.

Keep the newest 20 distinct products. Fill empty slots from global popularity for the action (control), or first try the most frequent next products after the last item. A new product is one the shopper has not seen in this session. Gains and losses count individual held-out targets.

| Action | Repeat hits / repeats | New targets | New hits: control → next | Gained | Lost | Recall@20 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| clicks | 4,190,700 / 4,243,389 | 7,609,233 | 43,270 → 1,443,011 | 1,427,261 | 27,520 | 0.357218 → 0.475313 |
| carts | 420,539 / 421,842 | 63,925 | 93 → 31,800 | 31,759 | 52 | 0.865913 → 0.931185 |
| orders | 534,698 / 545,902 | 15,488 | 80 → 1,703 | 1,683 | 60 | 0.952596 → 0.955487 |

The index retained 23,948,469 links from 156,251,749 changes in 203,816,317 prefix events. Independent counts matched the full rankings through rank 20 for 525 sources. Both scored lists passed the ordering check in every one of the 12,899,779 sessions.

## Time and memory

Common input and popularity preparation took 44.38 s. The index added 8.25 s and 98.99 MiB of retained buffers. Its fit budget was 937.72 MiB.

| Three lists per session | Sessions/s ↑ | Block p50 / p95 / p99 ms ↓ |
|---|---:|---:|
| Popularity fill | 3,749,885 | 1.053 / 1.344 / 1.675 |
| Successors, then popularity | 1,871,097 | 2.143 / 2.634 / 3.859 |

One process, one thread, alternating order by block of 4,096. The last block is short. Wall after archive verification: 69.78 s. Whole-worker peak: 1,823.44 MiB including both methods, histories and checks. Highest driver + worker sample: 1,867.92 MiB. This single replay measures costs under shared load.

[Protocol](successors.md) · [Aggregate evidence](successors.json) · [Reproduction](README.md)
