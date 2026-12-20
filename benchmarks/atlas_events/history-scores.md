# Across visits · recent products and likely next items

Both datasets use a global time cutoff. All methods rank before seeing the current group. A discovery improvement requires a better primary score **and** more hits on first-time products than both controls. Higher is better. These holdouts were already known.

## All Beauty · discovery improved

Primary: NDCG@10. 14,212 groups, 11,334 of 14,212 targets in the catalogue. 12,962 groups had no known last product.

| Slice | Method | Recall@10 | NDCG@10 | Repeat hits / targets | New hits / targets |
|---|---|---:|---:|---:|---:|
| All | Cosine | 0.019772 | 0.008387 | 15 / 15 | 266 / 14,197 |
| All | Recent | 0.019279 | 0.008066 | 15 / 15 | 259 / 14,197 |
| All | Recent + next | 0.019842 | 0.008410 | 15 / 15 | 267 / 14,197 |

| Recent + next vs | Repeat gains / losses | New gains / losses |
|---|---:|---:|
| Cosine | 0 / 0 | 6 / 5 |
| Recent | 0 / 0 | 12 / 4 |

| Method | Build ms | Index MiB | All p50/95/99 µs | Known p50/95/99 µs | Total s | Zero ticks | Peak MiB |
|---|---:|---:|---|---|---:|---:|---:|
| Cosine | 142.669 | 17.21 | 0.041 / 2.250 / 13.209 | 2.791 / 33.541 / 233.667 | 0.024 | 5,734 | 63.38 |
| Recent | 0.005 | 0.00 | 0.042 / 0.084 / 0.084 | 0.042 / 0.084 / 0.167 | 0.001 | 5 | 1.84 |
| Recent + next | 10.142 | 0.63 | 0.042 / 0.125 / 0.250 | 0.125 / 0.291 / 0.375 | 0.001 | 1 | 15.34 |

60,618 pre-test product changes. Python preparation 6.99 s, verification and scoring 3.30 s. Python peak 303.0 MiB; highest process group sample 303.0 MiB.

## RetailRocket · discovery improved

Primary: Recall@20. 246,746 groups, 232,098 of 246,924 targets in the catalogue. 133,376 groups had no known last product.

| Slice | Method | Recall@20 | NDCG@20 | Repeat hits / targets | New hits / targets |
|---|---|---:|---:|---:|---:|
| All | Cosine | 0.192440 | 0.161736 | 37,365 / 52,168 | 10,171 / 194,756 |
| All | Recent | 0.203741 | 0.174402 | 48,281 / 52,168 | 2,122 / 194,756 |
| All | Recent + next | 0.247292 | 0.192340 | 48,281 / 52,168 | 12,870 / 194,756 |
| Transactions | Cosine | 0.732153 | 0.715802 | 1,328 / 1,840 | 3 / 57 |
| Transactions | Recent | 0.924504 | 0.824090 | 1,742 / 1,840 | 0 / 57 |
| Transactions | Recent + next | 0.929887 | 0.826681 | 1,742 / 1,840 | 11 / 57 |

| Recent + next vs | Repeat gains / losses | New gains / losses |
|---|---:|---:|
| Cosine | 11,019 / 103 | 4,545 / 1,846 |
| Recent | 0 / 0 | 10,815 / 67 |

| Method | Build ms | Index MiB | All p50/95/99 µs | Known p50/95/99 µs | Total s | Zero ticks | Peak MiB |
|---|---:|---:|---|---|---:|---:|---:|
| Cosine | 159.348 | 43.83 | 0.042 / 96.833 / 396.041 | 16.542 / 186.375 / 492.292 | 6.116 | 55,483 | 159.89 |
| Recent | 0.004 | 0.00 | 0.083 / 0.125 / 0.167 | 0.083 / 0.125 / 0.208 | 0.026 | 0 | 3.64 |
| Recent + next | 77.059 | 2.94 | 0.125 / 0.375 / 0.500 | 0.250 / 0.417 / 0.541 | 0.044 | 0 | 48.48 |

850,605 pre-test product changes. Python preparation 9.54 s, verification and scoring 19.47 s. Python peak 1,048.6 MiB; highest process group sample 872.8 MiB.

Recall and NDCG average over groups. Hit counts use distinct targets within each group. New means unseen by this shopper before the request. Ineligible targets still count. Transaction scores reuse the recommendations made before observing the action.

One run per method. Generation starts with the prior history available; zeros count as measured. Cosine includes the original CSR and inverted index, with median build time over five builds. The other methods reuse its popularity list. Recent builds a shelf; Recent + next also groups the training pairs and fits the index once. Index bytes exclude history, popularity and scratch. Peaks cover each Rust process. These clocks describe different work on a shared host.

[Protocol](history.md) · [All slices and costs](history.json) · [Reproduction](README.md)
