# Rust notebooks

Choose a question. Read the notebook on GitHub or run the same Rust
statements from the [checkout](install.md). Each lesson trains fresh
models on bundled data and prints the path to its `runs/lab.*/` folder.

```sh
cargo notebooks classification
```

Run `cargo notebooks` for all eight. No notebook server is required.
For individual cells, [set up the Rust kernel](#run-cell-by-cell).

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
<p>Compare RMSE ↓ on newer cars. Large misses count more. Shuffle inputs to see which ones matter.</p>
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
</div>

These observations come from the bundled native CPU recipes. See the
[split sizes and data sources](recipes.md), [ranking caveats](ranking.md#rank-restaurants-for-new-diners),
[alert tradeoffs](decisions.md) and [tuning protocol](tuning.md). Finish choosing settings on validation
before running a lesson’s final test comparison.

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

The interactive kernel resolves dependencies independently. Use the
Cargo commands for the locked versions. To edit or rebuild the notebooks,
see [contributing](contributing.md#work-locally).
