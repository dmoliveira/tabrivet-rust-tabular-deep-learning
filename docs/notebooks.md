# Rust notebooks

Choose a question. Read the notebook on GitHub or run the same Rust
statements from the [checkout](install.md). Each lesson trains fresh
models on bundled data and prints the path to its `runs/lab.*/` folder.

```sh
cargo notebooks classification
```

Run `cargo notebooks` for all twelve. Each prints settings, timings and
charts, and saves an SVG you can open in a browser. No notebook server
is required. [See runtime and RAM](#time-and-memory) or
[set up the Rust kernel](#run-cell-by-cell).

## Choose a lesson

**↓ Lower is better** · **↑ Higher is better** · [Metric definitions](metrics.md)

<div class="tr-lessons">
<article>
<div class="tr-eyebrow">01 / Iris · Validation</div>
<h3>Is a second guess worth it?</h3>
<p>Compare top-k accuracy ↑. How often is the true species among the first k guesses?</p>
<div class="tr-reading"><span>Top 1 <b>29 / 30</b></span><span>Top 2 <b>30 / 30</b></span></div>
<code>cargo notebooks classification</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/classification.ipynb">Open classification ↗</a>
</article>
<article>
<div class="tr-eyebrow">02 / Auto MPG · Validation</div>
<h3>Can we beat the mean?</h3>
<p>Plot training correlations. Compare RMSE ↓ on newer cars, then shuffle inputs to see which ones matter.</p>
<div class="tr-reading"><span>Mean baseline <b>11.86 mpg</b></span><span>Network <b>4.17 mpg</b></span></div>
<code>cargo notebooks regression</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/regression.ipynb">Open regression ↗</a>
</article>
<article>
<div class="tr-eyebrow">03 / Daily bike rentals</div>
<h3>Does error change with the season?</h3>
<p>Compare mean Poisson deviance ↓ in two 92-day windows. Zero means the counts match exactly.</p>
<div class="tr-reading"><span>Validation <b>105.49</b></span><span>Test <b>306.69</b></span></div>
<code>cargo notebooks counts</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/counts.ipynb">Open counts ↗</a>
</article>
<article>
<div class="tr-eyebrow">04 / Abalone · Test</div>
<h3>How wide should intervals be?</h3>
<p>Check coverage against a 90% target. At similar coverage, prefer smaller mean width ↓.</p>
<div class="tr-reading"><span>Fixed <b>6.70 rings</b></span><span>Adaptive <b>5.77 rings</b></span></div>
<code>cargo notebooks intervals</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/intervals.ipynb">Open intervals ↗</a>
</article>
<article>
<div class="tr-eyebrow">05 / Restaurants · Test</div>
<h3>What will a new diner like?</h3>
<p>NDCG@10 ↑ rewards highly rated venues near the top. Compare RankNet with venue averages and input order.</p>
<div class="tr-reading"><span>Input order <b>0.8479</b></span><span>RankNet <b>0.8481</b></span></div>
<code>cargo notebooks ranking</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/ranking.ipynb">Open ranking ↗</a>
</article>
<article>
<div class="tr-eyebrow">06 / Bookshelf · Synthetic</div>
<h3>Similar books or favorite books?</h3>
<p>Pick two titles per reader. Search by cosine similarity ↑ and see what identical features do.</p>
<div class="tr-reading"><span>Candidates <b>9 books</b></span><span>Vector size <b>16 values</b></span></div>
<code>cargo notebooks retrieval</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/retrieval.ipynb">Open retrieval ↗</a>
</article>
<article>
<div class="tr-eyebrow">07 / Car Evaluation · Validation</div>
<h3>Does dropout help?</h3>
<p>Mean log loss ↓ penalizes confident mistakes. At width 32, dropout reduced variation across three seeds but raised loss.</p>
<div class="tr-reading"><span>No dropout <b>0.0977</b></span><span>10% dropout <b>0.1134</b></span></div>
<code>cargo notebooks tuning</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/tuning.ipynb">Open tuning ↗</a>
</article>
<article>
<div class="tr-eyebrow">08 / AI4I · Synthetic test data</div>
<h3>When should we raise an alert?</h3>
<p>Minimize total cost ↓ by counting a miss as ten false alarms. The new rule caught more failures but raised ten more false alarms.</p>
<div class="tr-reading"><span>Default <b>6 / 24 caught</b></span><span>Cost rule <b>19 / 24 caught</b></span></div>
<code>cargo notebooks decisions</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/decisions.ipynb">Open decisions ↗</a>
</article>
<article>
<img class="tr-cover" src="assets/retail.webp" width="1200" height="400" loading="lazy" alt="A basket of purchases becomes a sparse matrix and a ranked shortlist.">
<div class="tr-eyebrow">09 / Online Retail · Test</div>
<h3>What will shoppers buy next?</h3>
<p>Build a sparse history and encode product names. Compare NDCG@10 ↑ and see how many shoppers get a match with three slots or ten.</p>
<div class="tr-reading"><span>Repeat purchases <b>0.4295</b></span><span>RankNet <b>0.4558</b></span></div>
<code>cargo notebooks retail</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/retail.ipynb">Open retail ↗</a>
</article>
<article>
<img class="tr-cover" src="assets/clicks.webp" width="1200" height="400" loading="lazy" alt="Five requests lead to three possible news sections.">
<div class="tr-eyebrow">10 / MSNBC · Validation</div>
<h3>Which section comes next?</h3>
<p>Build a transition matrix. Compare its top 3 accuracy ↑ with a network that sees five clicks and four behavior counts.</p>
<div class="tr-reading"><span>Last section <b>82.13%</b></span><span>Network <b>87.26%</b></span></div>
<code>cargo notebooks clicks</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/clicks.ipynb">Open clicks ↗</a>
</article>
<article>
<img class="tr-cover" src="assets/candidates.webp" width="1200" height="400" loading="lazy" alt="A sparse matrix finds three alarm clocks in the catalog.">
<div class="tr-eyebrow">11 / Online Retail · Validation</div>
<h3>How many products should reach the ranker?</h3>
<p>Retrieve by description and rerank in memory. With 68% fewer rows, 1,027 buyers got a match instead of 1,034. Compare time ↓ and NDCG@10 ↑ at ten slots.</p>
<div class="tr-reading"><span>Pool of 50 <b>0.5119</b></span><span>All 128 <b>0.5131</b></span></div>
<code>cargo notebooks candidates</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/candidates.ipynb">Open candidates ↗</a>
</article>
<article>
<img class="tr-cover" src="assets/hybrid.webp" width="1200" height="400" loading="lazy" alt="Two rankings agree on a green teapot.">
<div class="tr-eyebrow">12 / Online Retail · Validation</div>
<h3>Can two searches beat one?</h3>
<p>Combine text and shared buyers. Compare recall@50 ↑ at equal list lengths, train a network to pick ten and time repeat searches.</p>
<div class="tr-reading"><span>Text <b>74.13%</b></span><span>Hybrid · matched <b>75.79%</b></span></div>
<code>cargo notebooks hybrid</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/hybrid.ipynb">Open hybrid ↗</a>
</article>
</div>

These observations come from the bundled native CPU recipes. See the
[split sizes and data sources](recipes.md), [training heatmap](analysis.md#read-the-heatmap), [ranking caveats](ranking.md#rank-restaurants-for-new-diners),
[retail shortlists](retail.md#three-slots-or-ten), [retrieval misses](candidates.md), [section switches](clicks.md#who-benefits-from-three-slots), [alert tradeoffs](decisions.md) and [tuning protocol](tuning.md). Finish choosing settings on validation
before running a lesson’s final test comparison.

## Time and memory

One `cargo notebooks --check` run on an Apple M5 Pro, macOS, Rust 1.100.1.
Each lesson runs in a **fresh process**. Seconds include preparation,
fits, evaluation and file writes, excluding compilation. Peak RAM is
the whole process’s resident high-water mark. Use these numbers to plan a
session; different lessons do different work.

| Lesson | Fits | Seconds ↓ | Peak RAM ↓ |
| --- | ---: | ---: | ---: |
| 🌸 Classification | 2 | 1.21 | 5.30 MiB |
| 🚗 Regression | 1 | 0.82 | 5.58 MiB |
| 🚲 Counts | 1 | 0.27 | 6.00 MiB |
| 🐚 Intervals | 3 | 1.93 | 6.19 MiB |
| 🍽️ Ranking | 1 | 0.12 | 5.62 MiB |
| 📚 Retrieval | 1 | 0.24 | 5.20 MiB |
| 🎛️ Tuning | 12 | 11.17 | 6.89 MiB |
| 🔔 Decisions | 6 | 6.17 | 6.52 MiB |
| 🛒 Retail | 1 | 2.92 | 11.27 MiB |
| 🖱️ Clicks | 1 | 2.43 | 11.17 MiB |
| 🕰️ Candidates | 1 | 2.28 | 13.98 MiB |
| 🫖 Hybrid | 1 | 2.32 | 16.14 MiB |

Open `lesson.json` for the local time and peak in bytes and MiB.
[Reference measurements](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/results/notebooks-index.csv)
cover 24 SVGs across twelve lessons. The retail
lesson expands the compact events into CSVs on disk, about 98 MiB of output.
The candidates lesson prints a command to [benchmark in-memory scoring
against CSV](candidates.md#time-the-ranking-step) with the model you fitted.
For hybrid, [compare the two sources](hybrid.md#time-and-peak-ram)
or [measure index reuse](indexing.md) separately from training.

## Run cell by cell

Use a Jupyter-compatible editor. With Rust 1.98 or newer, install
the [Evcxr kernel](https://github.com/evcxr/evcxr/tree/main/evcxr_jupyter):

```sh
cargo install --locked evcxr_jupyter --version 0.23.0
evcxr_jupyter --install
```

1. Open a local `.ipynb` from `notebooks/` and select **Rust**.
2. Start the kernel in `notebooks/`. The first cell loads TabRivet from
   `..` and may compile dependencies for several minutes.
3. Run in order. To refit or write the same CSV again, rerun the cell
   that creates a fresh output folder.
4. In lesson 12, keep the threaded index in its timing cell. Evcxr can
   load separate copies of the threading runtime for different cells.

Evcxr displays charts inline. Its RAM reading includes earlier work in
the same process. The kernel resolves dependencies independently. Use the
Cargo commands for the locked versions. To edit or rebuild the notebooks,
see [contributing](contributing.md#work-locally).
