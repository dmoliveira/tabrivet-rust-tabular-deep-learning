<section class="tr-hero" aria-labelledby="tr-title">
<div>
<span class="tr-label">TabRivet / Field guide</span>
<h1 id="tr-title">Tabular ML<br>in Rust<span>.</span></h1>
<p>Train on mixed CSV data, compare models and ship one file. Resume from the next batch, even mid-epoch.</p>
<div class="tr-actions">
<a class="tr-cta" href="quickstart.html">First classifier <span aria-hidden="true">→</span></a>
<a class="tr-secondary" href="notebooks.html">Rust notebooks</a>
<a class="tr-secondary" href="benchmarks/">Benchmark charts</a>
</div>
</div>
<img src="assets/pipeline.svg" width="330" height="250" alt="Three rows of data flow through a network to three ranked scores.">
</section>

<nav class="tr-facts" aria-label="Explore the playbook">
<a href="notebooks.html"><b>43</b> Rust notebooks</a>
<a href="atlas.html"><b>20</b> Bundled datasets</a>
<a href="recipes.html#try-every-task"><b>26</b> Offline recipes</a>
<a href="languages.html"><b>13</b> Languages</a>
</nav>

## Pick an experiment

<div class="tr-lab" data-lab>
<div class="tr-choices" role="group" aria-label="Choose a task"></div>
<div class="tr-caption"><strong data-title>Iris · Classify a flower</strong><a data-link href="quickstart.html">Walkthrough →</a></div>
<p data-intent aria-live="polite">Estimate species probabilities on 30 validation rows. Lower log loss means better probabilities.</p>
<div class="tr-shell"><span>Terminal</span><a href="install.html">Set up Rust →</a></div>

```sh
cargo tabrivet train examples/iris/multiclass.toml --run runs/iris
cargo tabrivet evaluate runs/iris/best.safetensors examples/iris/validation.csv
```

<div class="tr-observation"><strong>Look for</strong><span data-reading>29 of 30 validation flowers classified correctly.</span></div>
</div>

Run from the [checkout](install.md) with Rust 1.90 or newer. Use a new
output folder for each fit. The results here are examples from the
native CPU build. Run `cargo playbook` for the 24 [default recipes](recipes.md).
Two more rankers use `cargo playbook --shopper-votes` on Online Retail
and `cargo playbook --peer-votes` on Microsoft Web.
Already trained a model? [Check the file and load it in Rust](bundles.md).

<div class="tr-studies">
<a class="tr-study" href="benchmark-progress.html">
<img width="1200" height="400" src="assets/bench-atlas.webp" alt="">
<span><span class="tr-eyebrow">Bench Atlas / Six passes</span><strong>What changed when the predictions stayed the same? →</strong>Follow one dataset through six runs. See which memory savings held up and why a slower batch can still save time per row.</span>
</a>
<a class="tr-study" href="atlas.html">
<img width="1200" height="400" src="assets/atlas.webp" alt="">
<span><span class="tr-eyebrow">Benchmark atlas / 27 fits</span><strong>What counts as one example? →</strong>Choose a dataset. Count messages, phone calls or whole shopping lists, then compare scores, runtime and peak RAM.</span>
</a>
<a class="tr-study" href="shared-ensemble.html">
<img width="1200" height="400" src="assets/shared-ensemble.webp" alt="">
<span><span class="tr-eyebrow">Model size / Iris and Digits</span><strong>Can three guesses fit in one file? →</strong>Try two flowers. Then see why a smaller network got four more digits right but gave worse probabilities.</span>
</a>
<a class="tr-study" href="reviews.html">
<img width="1200" height="400" src="assets/reviews.webp" alt="">
<span><span class="tr-eyebrow">Try it / 46 invented reviews</span><strong>Can a movie review teach us about soup? →</strong>Change one word in a restaurant review. Which model can recognize a word it has never seen?</span>
</a>
<a class="tr-study" href="sentiment.html">
<img width="1200" height="400" src="assets/sentiment.webp" alt="">
<span><span class="tr-eyebrow">Field study / Amazon, IMDb and Yelp</span><strong>When does better accuracy cost more? →</strong>Follow 999 Yelp sentences. See how a few confident mistakes can outweigh hundreds of small gains.</span>
</a>
<a class="tr-study" href="text-pair.html">
<img width="1200" height="400" src="assets/text-pair.webp" alt="">
<span><span class="tr-eyebrow">Rust SDK / Six classifiers</span><strong>Can one message do two jobs? →</strong>Score a review, find a similar sentence and measure how much time a shared pass saves.</span>
</a>
<a class="tr-study" href="headlines.html">
<img width="1200" height="400" src="assets/headlines.webp" alt="">
<span><span class="tr-eyebrow">Try it / 16 invented headlines</span><strong>Who gets the robot story? →</strong>Remove one word and the story moves from entertainment to technology. Compare the probabilities and watch six hidden units change.</span>
</a>
<a class="tr-study" href="news.html">
<img width="1200" height="400" src="assets/news.webp" alt="">
<span><span class="tr-eyebrow">Field study / News Aggregator</span><strong>Where did the health stories go? →</strong>Follow 422,937 headlines through three time windows. Compare a linear model, a neural network and trees on the same words.</span>
</a>
<a class="tr-study" href="story-engines.html">
<img width="1200" height="400" src="assets/story-engines.webp" loading="lazy" alt="">
<span><span class="tr-eyebrow">Field study / Rust search</span><strong>Do three BM25 engines agree? →</strong>Follow one headline from tenth place to ninth. Compare TabRivet, Tantivy and the bm25 crate on quality, time and peak RAM.</span>
</a>
<a class="tr-study" href="story-build.html">
<img width="1200" height="400" src="assets/story-build.webp" loading="lazy" alt="">
<span><span class="tr-eyebrow">Try it / Index memory</span><strong>Will 32,768 titles fit in 3 MiB? →</strong>Change a search method and check the bytes left over. Compare file size, build time and peak RAM.</span>
</a>
<a class="tr-study" href="piecewise.html">
<img width="1200" height="400" src="assets/ramps.webp" alt="">
<span><span class="tr-eyebrow">Try it / Numerical features</span><strong>How far up the ramp is 500 Hz? →</strong>Move from 400 to 500 Hz and watch the inputs change. Check whether wider models improve predictions on three datasets.</span>
</a>
<a class="tr-study" href="airfoil.html">
<img width="1200" height="400" src="assets/airfoil.webp" alt="">
<span><span class="tr-eyebrow">Field study / Airfoil Self-Noise</span><strong>Where does the sound peak? →</strong>Trace a frequency sweep. The network finds the peak at 4,000 Hz. At another wind tunnel setting it overshoots by 14.54 dB.</span>
</a>
<a class="tr-study" href="shoppers.html">
<img width="1200" height="400" src="assets/shoppers.webp" alt="">
<span><span class="tr-eyebrow">Field study / Online Retail</span><strong>Who gets the tenth spot? →</strong>Ask 200 similar shoppers. A tea glass makes the list, but a lunch bag drops out. Compare the gains and losses across three seeds.</span>
</a>
<a class="tr-study" href="spam.html">
<img width="1200" height="400" src="assets/spam.webp" alt="">
<span><span class="tr-eyebrow">Field study / Spambase</span><strong>Which messages should we check first? →</strong>Read 87 messages and find 86 marked as spam. Move the budget slider to see how much reading it takes to find half of all spam.</span>
</a>
<a class="tr-study" href="ensemble-review.html">
<img width="1200" height="400" src="assets/ensemble-review.webp" alt="">
<span><span class="tr-eyebrow">Three classifiers / Spambase</span><strong>Where did 20 review places go? →</strong>Average three spam scores. Try the same 10% budget on one list and on 81 smaller lists. See who gets a place.</span>
</a>
<a class="tr-study" href="bank.html">
<img width="1200" height="400" src="assets/bank.webp" alt="">
<span><span class="tr-eyebrow">Field study / Bank Marketing</span><strong>What changed in the later calls? →</strong>Step through 16,476 calls in order. Compare the subscriptions the model expected with the number recorded in each period.</span>
</a>
<a class="tr-study" href="energy.html">
<img width="1200" height="400" src="assets/energy.webp" alt="">
<span><span class="tr-eyebrow">Field study / Forecasts</span><strong>What will the meter read in an hour? →</strong>Make a forecast, reveal the reading and step forward. See why averaging the last six readings beats the network on one measure and loses on another.</span>
</a>
<a class="tr-study" href="motion.html">
<img width="1200" height="400" src="assets/motion.webp" alt="">
<span><span class="tr-eyebrow">Field study / Phone sensors</span><strong>Sitting or standing? →</strong>Choose a person and inspect six guesses for each window. Find the confident mistakes that change which model wins.</span>
</a>
<a class="tr-study" href="rank-pairs.html">
<img width="1200" height="400" src="assets/rank-pairs.webp" loading="lazy" alt="">
<span><span class="tr-eyebrow">Field study / Restaurants</span><strong>Which pairs does RankNet compare? →</strong>Eight ratings give 28 possible pairs. Step through the 17 that teach the network what one diner prefers.</span>
</a>
<a class="tr-study" href="dining.html">
<img width="1200" height="400" src="assets/dining.webp" loading="lazy" alt="">
<span><span class="tr-eyebrow">Feature study / Restaurants</span><strong>Is closer better? →</strong>Two venues look identical to the model. Add distance or cuisine and check which one comes out ahead across three training runs.</span>
</a>
<a class="tr-study" href="packing.html">
<img width="1200" height="400" src="assets/packing.webp" alt="">
<span><span class="tr-eyebrow">Field study / Training memory</span><strong>Which rows meet in one update? →</strong>Mix more days into a bike rental model. Watch the first batch change, then see how to fit 131,072 visitors into a 4.25 MiB buffer.</span>
</a>
<a class="tr-study" href="suffix.html">
<img width="1200" height="400" src="assets/suffix.webp" alt="">
<span><span class="tr-eyebrow">Field study / Click history</span><strong>How much should one match count? →</strong>Only one reader took the same five steps. Give shorter paths a vote, then see who gains a correct prediction and who loses one.</span>
</a>
<a class="tr-study" href="compact-index.html">
<img width="1200" height="400" src="assets/compact-index.webp" alt="">
<span><span class="tr-eyebrow">Field study / Search memory</span><strong>How does an E become an S? →</strong>Fit 12,136 letters into 2 MiB. Watch two close matches swap places, then check how often rounding changes the answer.</span>
</a>
<a class="tr-study" href="digit-votes.html">
<img width="1200" height="400" src="assets/digit-votes.webp" alt="">
<span><span class="tr-eyebrow">Field study / Handwritten digits</span><strong>Is that a 1 or an 8? →</strong>Give three nearby examples a vote. Change their influence and see which mistakes disappear and which ones you introduce.</span>
</a>
<a class="tr-study" href="letter-neighbors.html">
<img width="1200" height="400" src="assets/letter-neighbors.webp" alt="">
<span><span class="tr-eyebrow">Field study / Letter Recognition</span><strong>Why is a D next to an H? →</strong>Follow one letter through two searches. See when a network brings more D’s together and when it moves the right answer away.</span>
</a>
<a class="tr-study" href="embedding-reuse.html">
<img width="1200" height="400" src="assets/embedding-reuse.webp" alt="">
<span><span class="tr-eyebrow">Matrix lab / Embeddings</span><strong>Can one vector do two jobs? →</strong>Find a similar reader and predict a news section. Shorten the vector and see which result changes.</span>
</a>
<a class="tr-study" href="sparse-inputs.html">
<img width="1200" height="400" src="assets/sparse-inputs.webp" alt="">
<span><span class="tr-eyebrow">Matrix lab / MSNBC</span><strong>Why store 94 zeros? →</strong>Pack one visitor’s inputs into nine pairs. Check how much RAM that saves for a batch of 256, 8,192 or all 37,053 visitors.</span>
</a>
<a class="tr-study" href="diversity.html">
<img width="1200" height="400" src="assets/diversity.webp" alt="">
<span><span class="tr-eyebrow">Field study / Online Retail</span><strong>How many clocks belong on one shelf? →</strong>Move similar items apart. See what changes for one shopper, then check the cost across all 2,920.</span>
</a>
<a class="tr-study" href="scaling.html">
<img width="1200" height="400" src="assets/scaling.webp" alt="">
<span><span class="tr-eyebrow">Field study / Regression</span><strong>How big is a large miss? →</strong>Compare two ways to scale the same labels. See why a steadier cutoff can help one model and hurt another.</span>
</a>
<a class="tr-study" href="robust.html">
<img width="1200" height="400" src="assets/robust.webp" alt="">
<span><span class="tr-eyebrow">Field study / Abalone and Auto MPG</span><strong>What if 8 rings becomes 80? →</strong>Change one training label in twenty. Find out when Huber loss helps and why even a constant prediction can improve.</span>
</a>
<a class="tr-study" href="retail.html">
<img width="1200" height="400" src="assets/retail.webp" alt="">
<span><span class="tr-eyebrow">Field study / Online Retail</span><strong>What will shoppers buy next? →</strong>Build a sparse purchase history, add product text and rank 128 products against three simple rules.</span>
</a>
<a class="tr-study" href="clicks.html">
<img width="1200" height="400" src="assets/clicks.webp" alt="">
<span><span class="tr-eyebrow">Field study / MSNBC</span><strong>Which section comes next? →</strong>Follow five clicks, reveal the sixth and see when a longer history helps predict a change of section.</span>
</a>
<a class="tr-study" href="candidates.html">
<img width="1200" height="400" src="assets/candidates.webp" loading="lazy" alt="">
<span><span class="tr-eyebrow">Matrix lab / Retrieval</span><strong>Which products reach the ranker? →</strong>Search 2,877 products with less RAM. See what a shorter list costs in missed purchases.</span>
</a>
<a class="tr-study" href="related.html">
<img width="1200" height="400" src="assets/related.webp" loading="lazy" alt="">
<span><span class="tr-eyebrow">Matrix lab / Shared buyers</span><strong>Why clocks and kitchen scales? →</strong>Follow product links, change the minimum buyer count and compare purchase history with text search.</span>
</a>
<a class="tr-study" href="hybrid.html">
<img width="1200" height="400" src="assets/hybrid.webp" loading="lazy" alt="">
<span><span class="tr-eyebrow">Matrix lab / Hybrid recommendations</span><strong>Can two searches beat one? →</strong>Vote on a teapot, compare three two-month windows and see what RankNet puts first.</span>
</a>
<a class="tr-study" href="dense-filter.html">
<img width="1200" height="400" src="assets/dense-filter.webp" loading="lazy" alt="">
<span><span class="tr-eyebrow">Matrix lab / Cosine search</span><strong>Who finds the shopping bag? →</strong>Move the last place in a recommendation list. See where the extra hits appear and what they cost in time and memory.</span>
</a>
<a class="tr-study" href="csr-cosine.html">
<img width="1200" height="400" src="assets/csr-cosine.webp" loading="lazy" alt="">
<span><span class="tr-eyebrow">Matrix lab / Sparse storage</span><strong>When is it cheaper to store zeros? →</strong>Explain a score word by word, change how full the catalog is and find where sparse rows stop saving memory.</span>
</a>
<a class="tr-study" href="inverted-cosine.html">
<img width="1200" height="400" src="assets/inverted-cosine.webp" loading="lazy" alt="">
<span><span class="tr-eyebrow">Matrix lab / Inverted search</span><strong>Why does a zero score win place 37? →</strong>Follow each word to its products. Compare the time and memory for two layouts that return identical scores.</span>
</a>
<a class="tr-study" href="live-profiles.html">
<img width="1200" height="400" src="assets/live-profiles.webp" loading="lazy" alt="">
<span><span class="tr-eyebrow">Matrix lab / Live requests</span><strong>Why is the middle list empty? →</strong>Move the date past a shopper’s first purchase. See the suggestions appear, then check how many bytes it takes to serve them.</span>
</a>
<a class="tr-study" href="indexing.html">
<img width="1200" height="400" src="assets/indexing.webp" loading="lazy" alt="">
<span><span class="tr-eyebrow">Matrix lab / Parallel search</span><strong>When do four threads help? →</strong>Reuse a catalog, compare nine rounds and find the tradeoff between speed and peak RAM.</span>
</a>
<a class="tr-study" href="requests.html">
<img width="1200" height="400" src="assets/requests.webp" loading="lazy" alt="">
<span><span class="tr-eyebrow">Matrix lab / Response time</span><strong>Will the batch finish on time? →</strong>Set a deadline, change the number of shoppers and count late calls across eight rounds.</span>
</a>
<a class="tr-study" href="shelves.html">
<img width="1200" height="400" src="assets/shelves.webp" loading="lazy" alt="">
<span><span class="tr-eyebrow">Search / 941,400 calls</span><strong>Find the same 50 products faster →</strong>See how grouping scores saves work. Compare typical time, slow calls and peak RAM in six pairs of runs.</span>
</a>
<a class="tr-study" href="msweb.html">
<img width="1200" height="400" src="assets/msweb.webp" loading="lazy" alt="">
<span><span class="tr-eyebrow">Field study / Microsoft Web</span><strong>Which site area is missing? →</strong>Reveal a hidden visit, swap the direction of a rule and see how much behavioral features help RankNet.</span>
</a>
<a class="tr-study" href="confidence.html">
<img width="1200" height="400" src="assets/confidence.webp" loading="lazy" alt="">
<span><span class="tr-eyebrow">Field study / Letter Recognition</span><strong>How sure is the first guess? →</strong>Turn the dial on one mistake. Then check how often the classifier is right when it says 85%.</span>
</a>
<a class="tr-study" href="embeddings.html#shuffle-related-inputs-together">
<img width="1200" height="400" src="assets/shuffles.webp" loading="lazy" alt="">
<span><span class="tr-eyebrow">Field study / Auto MPG</span><strong>Which measurements matter? →</strong>Exchange weight and horsepower between cars. Compare the error when you move one measurement or both.</span>
</a>
<a class="tr-study" href="peer-votes.html">
<img width="1200" height="400" src="assets/peer-votes.webp" loading="lazy" alt="">
<span><span class="tr-eyebrow">Field study / Web and retail</span><strong>What if everyone gets one vote? →</strong>Split a vote across a basket. Find the 110 visitors who gained a match and the 38 who lost one.</span>
</a>
<a class="tr-study" href="graph-sweep.html">
<img width="1200" height="400" src="assets/graph-sweep.webp" loading="lazy" alt="">
<span><span class="tr-eyebrow">Matrix lab / Product links</span><strong>What fits in 256 KiB? →</strong>Trim a graph of 2,877 products. See why a smaller graph can find more purchases, then let a neural network choose the first ten.</span>
</a>
<a class="tr-study" href="repeats.html">
<img width="1200" height="400" src="assets/repeats.webp" loading="lazy" alt="">
<span><span class="tr-eyebrow">Field study / Repeat purchases</span><strong>Who lost every new match? →</strong>Reward repeat purchases, then reserve every third slot for something the shopper has never bought. See what changes in the first ten.</span>
</a>
</div>

## Follow the workflow

<div class="routes">

[**01 &nbsp; Prepare**<span>Choose the target, split rows and check YAML.</span>](config.md)
[**02 &nbsp; Train**<span>Set a budget, pause and resume an experiment.</span>](training.md)
[**03 &nbsp; Tune**<span>Test dropout and compare the same seeds.</span>](tuning.md)
[**04 &nbsp; Evaluate**<span>Review mistakes, probabilities and top-k accuracy.</span>](classification.md)
[**05 &nbsp; Calibrate**<span>Set a coverage target and check it on fresh data.</span>](calibration.md)
[**06 &nbsp; Deploy**<span>Score a batch or load the model with the Rust API.</span>](predict.md#use-the-rust-api)

</div>

New to tabular models? Start with [key concepts](concepts.md).
Before fitting, [draw a training heatmap](analysis.md) or [compare category
shares in two CSVs](analysis.md#plot-category-shift).

## Read the evidence

Native Rust and XGBoost used the same test rows. Each bar shows the
median of three seeds. **Lower is better** for both error and log loss.

<div class="tr-figures">
<img src="assets/benchmark-bike.svg" alt="Bike Sharing test RMSE: 71.03 vs 83.63 rentals per hour. MAE: 49.03 vs 58.24. TabRivet first.">
<img src="assets/benchmark-iris.svg" alt="Iris test log loss: TabRivet vs XGBoost, 0.1440 vs 0.2154 for binary and 0.1400 vs 0.2634 for multiclass.">
</div>

Both classified 28 of 30 test flowers correctly. Log loss distinguishes
their probabilities even when accuracy ties. [Read the benchmarks](evaluation.md)
or [look up a metric](metrics.md).

[Interactive CPU timings](latency.md) · [Peak RAM](evaluation.md#peak-ram) · [100M-row training replay](scale.md) · [Coverage and gaps](plan.md#coverage-and-gaps)
