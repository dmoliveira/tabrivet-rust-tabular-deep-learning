# Saving every five epochs · paired fit costs

**The longer interval qualified for short runs that can afford extra replay.**
The default saves every epoch. With the longer interval, a hard stop can cost up to four additional full epochs. Both paths save on a graceful pause or at the end of training.

## Every epoch → every fifth epoch

Twelve fresh pairs per split, four per seed. Savings and peak changes are medians of paired differences. Percentages divide savings by the original median. Wins count faster fits with the original first / the longer interval first. Bike and Bank check for slowdowns.

| Main split | Test mean · both | Saved s | Faster | Peak Δ MiB | Rule met? |
|---|---:|---:|---:|---:|---|
| Cancer | ROC-AUC ↑ 0.996032 | 0.382 (70.7%) | 6/6 · 6/6 | -0.172 | Yes |
| Concrete · grouped | RMSE ↓ 5.579265 | 0.877 (68.3%) | 6/6 · 6/6 | -0.109 | Yes |
| Bike Sharing | MAE ↓ 104.650514 | 0.571 (42.9%) | 6/6 · 6/6 | -0.125 | Yes |
| Bank | AP ↑ 0.436577 | 0.334 (17.6%) | 6/6 · 6/6 | -0.164 | Yes |

Median (range). Wall covers the whole fit process. The timed loop includes validation and saves; it excludes startup, input checks and the initial checkpoint. Save time includes rotation, serialization, synchronization and model export. CPU is process user plus system time.

| Split · interval | Fit s | Loop s | Saving s | CPU s | Fit MiB |
|---|---|---|---|---|---|
| Cancer · 1 | 0.541 (0.417–0.944) | 0.485 (0.391–0.717) | 0.460 (0.368–0.677) | 0.073 (0.059–0.101) | 11.516 (11.234–11.750) |
| Cancer · 5 | 0.152 (0.131–0.308) | 0.127 (0.106–0.237) | 0.102 (0.085–0.213) | 0.041 (0.032–0.062) | 11.281 (11.062–11.672) |
| Concrete · grouped · 1 | 1.284 (1.141–1.553) | 1.256 (1.116–1.524) | 1.168 (1.043–1.434) | 0.194 (0.135–0.234) | 11.453 (11.141–11.641) |
| Concrete · grouped · 5 | 0.414 (0.297–0.518) | 0.386 (0.273–0.482) | 0.300 (0.214–0.326) | 0.113 (0.081–0.203) | 11.352 (10.969–11.656) |
| Bike Sharing · 1 | 1.331 (1.155–2.980) | 1.303 (1.128–2.946) | 0.705 (0.662–2.282) | 0.664 (0.478–0.938) | 12.055 (12.000–12.203) |
| Bike Sharing · 5 | 0.779 (0.590–1.116) | 0.751 (0.564–1.084) | 0.144 (0.135–0.243) | 0.614 (0.438–0.942) | 12.008 (11.594–12.109) |
| Bank · 1 | 1.895 (1.409–2.595) | 1.852 (1.358–2.556) | 0.432 (0.351–0.970) | 1.374 (1.046–1.980) | 12.562 (12.375–12.922) |
| Bank · 5 | 1.551 (1.144–1.922) | 1.512 (1.109–1.878) | 0.111 (0.085–0.174) | 1.395 (1.035–1.745) | 12.445 (12.188–12.719) |

Each block committed 392 → 82 recovery checkpoints and 241 → 71 best exports after initialization. All 96 fits matched the archived validation history, final training state apart from the interval field, selected weights, predictions and metrics. This includes 307,872 test rows with repeats.

## Serving after reload

The reader does not use the training interval. Warm p95 in µs per call, median (range) over processes. All 61,440 timed calls and 12,384 probe rows were checked.

| Split · interval | One row | 64 rows | Serving MiB |
|---|---|---|---|
| Cancer · 1 | 0.667 (0.583–0.791) | 43.562 (28.958–86.125) | 2.789 (2.766–2.828) |
| Cancer · 5 | 0.667 (0.584–0.875) | 39.125 (29.083–58.750) | 2.805 (2.766–2.844) |
| Concrete · grouped · 1 | 0.500 (0.459–0.709) | 33.270 (22.750–52.541) | 2.703 (2.688–2.734) |
| Concrete · grouped · 5 | 0.584 (0.459–0.834) | 39.167 (24.083–64.167) | 2.703 (2.672–2.734) |
| Bike Sharing · 1 | 0.584 (0.459–0.791) | 39.354 (23.459–58.209) | 2.688 (2.656–2.703) |
| Bike Sharing · 5 | 0.584 (0.500–0.916) | 29.980 (21.875–90.708) | 2.688 (2.672–2.703) |
| Bank · 1 | 0.729 (0.584–1.209) | 34.855 (29.416–61.417) | 2.828 (2.797–2.844) |
| Bank · 5 | 0.688 (0.583–0.959) | 36.854 (26.625–69.375) | 2.820 (2.797–2.859) |

[Protocol](checkpoints.md) · [Observations](checkpoints.json) · [Replay](README.md#replay)
