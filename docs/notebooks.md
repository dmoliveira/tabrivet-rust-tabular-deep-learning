# Rust notebooks

Choose a question. Read the notebook on GitHub or run the same Rust
statements from the [checkout](install.md). Each lesson uses bundled
data and prints the path to its `runs/lab.*/` folder.

```sh
cargo notebooks classification
```

Run `cargo notebooks` for all 43. Each prints settings, timings and
charts, and saves an SVG you can open in a browser. No notebook server
is required. [See runtime and RAM](#time-and-memory) or
[set up the Rust kernel](#run-cell-by-cell).

## Choose a lesson

**↓ Lower is better** · **↑ Higher is better** · [Metric definitions](metrics.md)

<div class="tr-lessons">
<article>
<div class="tr-eyebrow">01 / Iris · Validation</div>
<h3>Is a second guess worth it?</h3>
<p>Check top-k accuracy ↑. Find the one wrong guess on a confidence chart. Was the model sure?</p>
<div class="tr-reading"><span>Top 1 <b>29 / 30</b></span><span>Top 2 <b>30 / 30</b></span></div>
<code>cargo notebooks classification</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/classification.ipynb">Open classification ↗</a>
</article>
<article>
<img class="tr-cover" src="assets/shuffles.webp" width="1200" height="400" alt="Two cars exchange paired measurements of weight and power.">
<div class="tr-eyebrow">02 / Auto MPG · Validation</div>
<h3>Can we beat the mean?</h3>
<p>Plot training correlations. Compare RMSE ↓ on newer cars, then shuffle weight and horsepower together.</p>
<div class="tr-reading"><span>Mean baseline <b>11.86 mpg</b></span><span>Network <b>4.17 mpg</b></span></div>
<code>cargo notebooks regression</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/regression.ipynb">Open regression ↗</a>
</article>
<article>
<div class="tr-eyebrow">03 / Daily bike rentals</div>
<h3>Does error change with the season?</h3>
<p>Plot the change in calendar inputs. Compare mean Poisson deviance ↓ in two 92-day windows.</p>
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
<img class="tr-cover" src="assets/rank-pairs.webp" width="1200" height="400" loading="lazy" alt="Two neighboring restaurants with a pizza and a bowl of noodles above their doors.">
<div class="tr-eyebrow">05 / Restaurants · Test</div>
<h3>What will a new diner like?</h3>
<p><a href="rank-pairs.html#follow-one-update">Inspect one diner’s pairs</a>, then compare <a href="rank-weighting.html#try-the-same-pairs">two ways to weight them</a> over three seeds. Can either beat ranking by venue ID?</p>
<div class="tr-reading"><span>Input order <b>0.8479</b></span><span>RankNet <b>0.8481</b></span></div>
<code>cargo notebooks ranking</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/ranking.ipynb">Open ranking ↗</a>
</article>
<article>
<div class="tr-eyebrow">06 / Bookshelf · Synthetic</div>
<h3>Similar books or favorite books?</h3>
<p>Check the mix of book formats, recommend two titles per reader and search by cosine similarity ↑.</p>
<div class="tr-reading"><span>Candidates <b>9 rows</b></span><span>Vector size <b>16 values</b></span></div>
<code>cargo notebooks retrieval</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/retrieval.ipynb">Open retrieval ↗</a>
</article>
<article>
<div class="tr-eyebrow">07 / Car Evaluation · Validation</div>
<h3>Does dropout help?</h3>
<p>Compare mean log loss ↓ across seeds. In step 5, <a href="tuning.html#compare-one-network-with-three-shared-members">replay the member grid</a> with two seeds, then three.</p>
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
<p>Shuffle text and co-purchase scores within each shopper’s list. Then compare test NDCG@10 ↑ and hits at three slots or ten.</p>
<div class="tr-reading"><span>Repeat purchases <b>0.4295</b></span><span>RankNet <b>0.4558</b></span></div>
<code>cargo notebooks retail</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/retail.ipynb">Open retail ↗</a>
</article>
<article>
<img class="tr-cover" src="assets/clicks.webp" width="1200" height="400" loading="lazy" alt="Five requests lead to three possible news sections.">
<div class="tr-eyebrow">10 / MSNBC · Validation</div>
<h3>Which section comes next?</h3>
<p>Compare top 3 accuracy ↑ against a transition matrix. Turn nine stored values into one vector for suggestions and similarity search.</p>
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
<article>
<img class="tr-cover" src="assets/msweb.webp" width="1200" height="400" loading="lazy" alt="Support and Search lead to a hidden visit to the knowledge base.">
<div class="tr-eyebrow">13 / Microsoft Web · Validation</div>
<h3>Which visit is missing?</h3>
<p>Hide one area per visitor. Shuffle text scores, then swap one input for peer votes. Which network puts more hits first? Compare NDCG@10 ↑.</p>
<div class="tr-reading"><span>Base net <b>0.5491</b></span><span>Vote net <b>0.5658</b></span></div>
<code>cargo notebooks msweb</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/msweb.ipynb">Open Microsoft Web ↗</a>
</article>
<article>
<img class="tr-cover" src="assets/confidence.webp" width="1200" height="400" loading="lazy" alt="A dial adjusts probabilities for three guesses: N, U and D.">
<div class="tr-eyebrow">14 / Letter Recognition · Test</div>
<h3>How sure is the first guess?</h3>
<p>Fit one temperature on 2,963 separate letters. Compare log loss ↓, check every rank and inspect one mistake.</p>
<div class="tr-reading"><span>Original <b>0.1328</b></span><span>Scaled <b>0.1288</b></span></div>
<code>cargo notebooks confidence</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/confidence.ipynb">Open confidence ↗</a>
</article>
<article>
<img class="tr-cover" src="assets/graph-sweep.webp" width="1200" height="400" loading="lazy" alt="A teapot keeps its link to a cup as the graph loses other links.">
<div class="tr-eyebrow">15 / Online Retail · Validation</div>
<h3>How many links should each product keep?</h3>
<p>Try five graph sizes. Compare the first ten suggestions from 50-link peer votes before and after reranking. NDCG@10 ↑ rewards early hits.</p>
<div class="tr-reading"><span>Raw <b>0.2742</b></span><span>RankNet <b>0.4791</b></span></div>
<code>cargo notebooks links</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/links.ipynb">Open links ↗</a>
</article>
<article>
<img class="tr-cover" src="assets/repeats.webp" width="1200" height="400" loading="lazy" alt="A well-used mug and a new teapot flank an empty basket.">
<div class="tr-eyebrow">16 / Online Retail · Validation</div>
<h3>Buy it again or try something new?</h3>
<p>Give unseen products priority at slots 3, 6 and 9. Count first-time hits@10 ↑ before and after RankNet reorders each source.</p>
<div class="tr-reading"><span>Raw <b>366</b></span><span>RankNet <b>463</b></span></div>
<code>cargo notebooks repeats</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/repeats.ipynb">Open repeats ↗</a>
</article>
<article>
<img class="tr-cover" src="assets/robust.webp" width="1200" height="400" loading="lazy" alt="A car and an abalone shell flank a row of points with one large miss.">
<div class="tr-eyebrow">17 / Abalone · Validation</div>
<h3>What if 8 rings becomes 80?</h3>
<p>Change 5% of the training labels. Compare mean RMSE ↓ across three seeds on the same validation shells.</p>
<div class="tr-reading"><span>MSE <b>4.32 rings</b></span><span>Huber δ 0.25 <b>2.09 rings</b></span></div>
<code>cargo notebooks robust</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/robust.ipynb">Open robust regression ↗</a>
</article>
<article>
<img class="tr-cover" src="assets/diversity.webp" width="1200" height="400" loading="lazy" alt="A shelf of three clocks beside one with a clock, cup and bag.">
<div class="tr-eyebrow">18 / Online Retail · Validation</div>
<h3>How many clocks belong on one shelf?</h3>
<p>Move similar products apart. Compare mean text overlap ↓ across the top ten before and after a penalty of eight ranks.</p>
<div class="tr-reading"><span>RankNet <b>0.1195</b></span><span>Text · 8 <b>0.1012</b></span></div>
<code>cargo notebooks diversity</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/diversity.ipynb">Open diversity ↗</a>
</article>
<article>
<img class="tr-cover" src="assets/letter-neighbors.webp" width="1200" height="400" loading="lazy" alt="A D next to an H, with another D under a magnifying glass.">
<div class="tr-eyebrow">19 / Letter Recognition · Validation</div>
<h3>Does training bring D’s together?</h3>
<p>Find the ten closest training letters for each of 1,891 queries. What fraction match the query’s label? Compare precision@10 ↑ with seed 42.</p>
<div class="tr-reading"><span>Inputs <b>84.25%</b></span><span>Learned <b>93.27%</b></span></div>
<code>cargo notebooks similar</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/similar.ipynb">Open similar letters ↗</a>
</article>
<article>
<img class="tr-cover" src="assets/digit-votes.webp" width="1200" height="400" loading="lazy" alt="A handwritten eight and three training examples.">
<div class="tr-eyebrow">20 / Handwritten digits · Validation</div>
<h3>Is that a 1 or an 8?</h3>
<p>Compare mistakes ↓ before and after three neighbors vote. Compare 769 searches with 48. Which rule gives better probabilities?</p>
<div class="tr-reading"><span>Network <b>11 errors</b></span><span>Both blends <b>9 errors</b></span></div>
<code>cargo notebooks digits</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/digits.ipynb">Open handwritten digits ↗</a>
</article>
<article>
<img class="tr-cover" src="assets/suffix.webp" width="1200" height="400" loading="lazy" alt="A magnifying glass highlights the last two clicks.">
<div class="tr-eyebrow">21 / MSNBC · Validation · Seed 42</div>
<h3>How much should one match count?</h3>
<p>Try shorter click paths. Give history 25% of the vote and the network 75%. Count changes in correct first choices ↑.</p>
<div class="tr-reading"><span>Stay <b>+140</b></span><span>Switch <b>−75</b></span></div>
<code>cargo notebooks suffix</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/suffix.ipynb">Open click history ↗</a>
</article>
<article>
<img class="tr-cover" src="assets/packing.webp" width="1200" height="400" loading="lazy" alt="An accordion of tickets unfolds from a bicycle.">
<div class="tr-eyebrow">22 / Bike Sharing · Validation · Three seeds</div>
<h3>Can a January update learn from summer?</h3>
<p>Read 32, 128 or 547 days before the first update. Compare the months you draw and mean validation deviance ↓.</p>
<div class="tr-reading"><span>32 days <b>105.52</b></span><span>547 days <b>92.11</b></span></div>
<code>cargo notebooks shuffle</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/shuffle.ipynb">Open shuffle blocks ↗</a>
</article>
<article>
<img class="tr-cover" src="assets/energy.webp" width="1200" height="400" loading="lazy" alt="Two peaks connect a kettle to a clock.">
<div class="tr-eyebrow">23 / Appliance energy · Validation</div>
<h3>What will the meter read in an hour?</h3>
<p>Stop six readings before the target. Compare RMSE ↓ for five rules and a neural forecast on 3,024 later readings.</p>
<div class="tr-reading"><span>Last reading <b>114.12 Wh</b></span><span>Network <b>86.32 Wh</b></span></div>
<code>cargo notebooks energy</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/energy.ipynb">Open appliance forecasts ↗</a>
</article>
<article>
<img class="tr-cover" src="assets/motion.webp" width="1200" height="400" loading="lazy" alt="A waist-worn phone records motion on the stairs.">
<div class="tr-eyebrow">24 / Phone activities · Validation</div>
<h3>Is the wearer sitting or standing?</h3>
<p>Summarize nine signals and compare accuracy ↑ on 1,390 windows from four people the classifier has never seen.</p>
<div class="tr-reading"><span>Class prior <b>18.92%</b></span><span>Network <b>81.44%</b></span></div>
<code>cargo notebooks motion</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/motion.ipynb">Open phone activities ↗</a>
</article>
<article>
<img class="tr-cover" src="assets/spam.webp" width="1200" height="400" loading="lazy" alt="A magnifier inspects envelopes on a conveyor.">
<div class="tr-eyebrow">25 / Spambase · Validation</div>
<h3>What if you read one message in ten?</h3>
<p>Keep identical inputs together. Rank 875 messages and see how many of the 333 spam messages reach the first 87 places.</p>
<div class="tr-reading"><span>Precision ↑ <b>98.85%</b></span><span>Recall ↑ <b>25.83%</b></span></div>
<code>cargo notebooks spam</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/spam.ipynb">Open spam review ↗</a>
</article>
<article>
<img class="tr-cover" src="assets/bank.webp" width="1200" height="400" loading="lazy" alt="Calendar pages connect a telephone to a bank.">
<div class="tr-eyebrow">26 / Bank Marketing · Validation</div>
<h3>When do the counts drift apart?</h3>
<p>Score 8,238 later calls. Compare the sum of the subscription probabilities with the number recorded in each period.</p>
<div class="tr-reading"><span>Expected <b>495</b></span><span>Observed <b>912</b></span></div>
<code>cargo notebooks bank</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/bank.ipynb">Open later calls ↗</a>
</article>
<article>
<img class="tr-cover" src="assets/shoppers.webp" width="1200" height="400" loading="lazy" alt="Two baskets share a teapot and orange. One also contains a red mug.">
<div class="tr-eyebrow">27 / Online Retail · Validation</div>
<h3>Can neighbors get a purchase into the top ten?</h3>
<p>Change who votes. Fit two networks, then inspect all 128 ranks for a tea glass and a lunch bag.</p>
<div class="tr-reading"><span>Glass rank ↓ <b>17 → 9</b></span><span>Bag rank ↓ <b>10 → 12</b></span></div>
<code>cargo notebooks shoppers</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/shoppers.ipynb">Open shopper votes ↗</a>
</article>
<article>
<img class="tr-cover" src="assets/airfoil.webp" width="1200" height="400" loading="lazy" alt="Air passes over an airfoil as a microphone records the sound.">
<div class="tr-eyebrow">28 / Airfoil · Validation sweep 15</div>
<h3>Which frequency is loudest?</h3>
<p>Compare two networks at seed 42. Find the measured peak at 4,000 Hz and check both predictions at the low end.</p>
<div class="tr-reading"><span>Raw peak <b>3,150 Hz</b></span><span>Logged peak <b>4,000 Hz</b></span></div>
<code>cargo notebooks airfoil</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/airfoil.ipynb">Open airfoil noise ↗</a>
</article>
<article>
<img class="tr-cover" src="assets/headlines.webp" width="1200" height="400" loading="lazy" alt="A robot plays guitar while a printing press turns the music into news.">
<div class="tr-eyebrow">29 / 16 invented headlines</div>
<h3>Which desk gets the robot story?</h3>
<p>Train two readers. Remove a word and watch the entertainment probability fall. Which desk takes the lead?</p>
<div class="tr-reading"><span>With stage <b>80.88%</b></span><span>Without <b>46.31%</b></span></div>
<code>cargo notebooks headlines</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/headlines.ipynb">Open headlines ↗</a>
</article>
<article>
<img class="tr-cover" src="assets/reviews.webp" width="1200" height="400" loading="lazy" alt="Two bowls of soup with opposite expressions, linked by a film reel.">
<div class="tr-eyebrow">30 / 46 invented reviews</div>
<h3>Can a movie review teach us about soup?</h3>
<p>Train two readers. Add character triples to tell two soups apart. Then remove one word from a dumpling review.</p>
<div class="tr-reading"><span>Delightful <b>94.01%</b></span><span>Disappointing <b>3.14%</b></span></div>
<code>cargo notebooks reviews</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/reviews.ipynb">Open reviews ↗</a>
</article>
<article>
<img class="tr-cover" src="assets/hash-buckets.webp" width="1200" height="400" loading="lazy" alt="A cup and an alarm clock send their tags to the same tray.">
<div class="tr-eyebrow">31 / 25,844 training keys</div>
<h3>When do two products look the same?</h3>
<p>Predict repeat purchases. See why a harmonica and paper bunting tie with 256 buckets. Compare their chances with 1,024.</p>
<div class="tr-reading"><span>Harmonica <b>11.02%</b></span><span>Bunting <b>10.19%</b></span></div>
<code>cargo notebooks buckets</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/buckets.ipynb">Open hash buckets ↗</a>
</article>
<article>
<img class="tr-cover" src="assets/ramps.webp" width="1200" height="400" loading="lazy" alt="A microphone measures the sound of air passing over an airfoil.">
<div class="tr-eyebrow">32 / 307 validation readings</div>
<h3>How far up the ramp is 500 Hz?</h3>
<p>Turn a frequency into several inputs. Fit three models and check the error in decibels across 21 wind-tunnel sweeps.</p>
<div class="tr-reading"><span>First ramp <b>200–630 Hz</b></span><span>At 500 Hz <b>69.77%</b></span></div>
<code>cargo notebooks ramps</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/ramps.ipynb">Open ramps ↗</a>
</article>
<article>
<img class="tr-cover" src="assets/ensemble.webp" width="1200" height="400" loading="lazy" alt="A kingfisher follows the lines from three pens.">
<div class="tr-eyebrow">33 / 3 independent fits</div>
<h3>Three predictions or one?</h3>
<p>Average three sound levels in dB. Why does validation RMSE fall even though the average distance from a reading rises?</p>
<div class="tr-reading"><span>Seed 42 <b>2.4548 dB</b></span><span>Mean <b>2.3752 dB</b></span></div>
<code>cargo notebooks ensemble</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/ensemble.ipynb">Open three predictions ↗</a>
</article>
<article>
<img class="tr-cover" src="assets/rank-map.webp" width="1200" height="400" loading="lazy" alt="A blue cat reaches for the first of two red bookmarks.">
<div class="tr-eyebrow">34 / 2 marked books</div>
<h3>Where is the second bookmark?</h3>
<p>Both lists start with a match. Move the other one, then compare a restaurant ranker’s exported scores with direct evaluation.</p>
<div class="tr-reading"><span>AP@5 · apart <b>0.70</b></span><span>Together <b>1.00</b></span></div>
<code>cargo notebooks bookmarks</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/bookmarks.ipynb">Open bookmarks ↗</a>
</article>
<article>
<img class="tr-cover" src="assets/weighted-evaluation.webp" width="1200" height="400" loading="lazy" alt="Two microphones measure the sound of air flowing past a wing.">
<div class="tr-eyebrow">35 / 2 recordings · 875 messages</div>
<h3>Who gets a vote?</h3>
<p>Count each listener once. Then score the same two spam classifiers by message and by class. Which one wins?</p>
<div class="tr-reading"><span>RMSE ↓ per take <b>3.606 s</b></span><span>Per listener <b>2.646 s</b></span></div>
<code>cargo notebooks listeners</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/listeners.ipynb">Open listeners ↗</a>
</article>
<article>
<img class="tr-cover" src="assets/cross-validation.webp" width="1200" height="400" loading="lazy" alt="A red bus leaves a busy market for a quiet hillside stop.">
<div class="tr-eyebrow">36 / 9 trips · 17 people</div>
<h3>How long until the bus?</h3>
<p>Hold out one stop at a time. Then compare phone activity predictions per window, per fold and per person.</p>
<div class="tr-reading"><span>Sign RMSE ↓ per trip <b>2.517 min</b></span><span>Mean of stops <b>4 min</b></span></div>
<code>cargo notebooks stops</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/stops.ipynb">Open bus stops ↗</a>
</article>
<article>
<img class="tr-cover" src="assets/story-search.webp" width="1200" height="400" loading="lazy" alt="An orange bird follows a thread between two pictures of a lighthouse.">
<div class="tr-eyebrow">37 / 6 headlines · 3 queries</div>
<h3>Repairs or tours?</h3>
<p>Rank the same headlines two ways. Hide the ones you’ve read, then save the indexes and check every answer after reopening.</p>
<div class="tr-reading"><span>BM25 first <b>Repairs</b></span><span>Cosine first <b>Tours</b></span></div>
<code>cargo notebooks harbor</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/harbor.ipynb">Open harbor ↗</a>
</article>
<article>
<img class="tr-cover" src="assets/shared-ensemble.webp" width="1200" height="400" loading="lazy" alt="Three irises grow from the same stem.">
<div class="tr-eyebrow">38 / Iris · Validation</div>
<h3>Can three guesses fit in one file?</h3>
<p>Check the averages for all 30 flowers. Which species did every shared member miss on flower 13?</p>
<div class="tr-reading"><span>Separate <b>20,628 bytes</b></span><span>Shared <b>8,172 bytes</b></span></div>
<code>cargo notebooks petals</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/petals.ipynb">Open petals ↗</a>
</article>
<article>
<img class="tr-cover" src="assets/dense-filter.webp" width="1200" height="400" loading="lazy" alt="A wren pushes a trolley past a shelf of gifts.">
<div class="tr-eyebrow">39 / Online Retail · 128 products</div>
<h3>Where did all five suggestions go?</h3>
<p>Remove previously bought products before or after choosing the best five. Switch to Int8. Which two gifts trade places?</p>
<div class="tr-reading"><span>After <b>0 results</b></span><span>Within <b>5 results</b></span></div>
<code>cargo notebooks trolley</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/trolley.ipynb">Open trolley ↗</a>
</article>
<article>
<img class="tr-cover" src="assets/inverted-cosine.webp" width="1200" height="400" loading="lazy" alt="A wren draws a teal thread through three products.">
<div class="tr-eyebrow">40 / Online Retail · Inverted index</div>
<h3>Why recommend a doormat with a score of zero?</h3>
<p>Follow shopper 9’s words to the products they describe. Which word finds two cake stands and no new products?</p>
<div class="tr-reading"><span>Visits <b>101</b></span><span>Eligible matches <b>36</b></span></div>
<code>cargo notebooks spool</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/spool.ipynb">Open spool ↗</a>
</article>
<article>
<img class="tr-cover" src="assets/time-folds.webp" width="1200" height="400" loading="lazy" alt="Steam from a kettle crosses three views of the same home.">
<div class="tr-eyebrow">41 / Energy · First week · Seed 42</div>
<h3>Can you use the 15:40 reading?</h3>
<p>Make a forecast at 15:30. Compare all available history with four weeks. Which has the lower RMSE ↓?</p>
<div class="tr-reading"><span>Expanding <b>100.34 Wh</b></span><span>Rolling <b>99.88 Wh</b></span></div>
<code>cargo notebooks kettle</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/kettle.ipynb">Open kettle ↗</a>
</article>
<article>
<img class="tr-cover" src="assets/snap.webp" width="1200" height="400" loading="lazy" alt="A butterfly from a felt heart appears on two matching picture cards.">
<div class="tr-eyebrow">42 / Online Retail · 128 products</div>
<h3>Can fewer matches reach more buyers?</h3>
<p>Compare cosine and BM25. Count buyers with a first-time purchase in their top ten. Which graph finds the most purchases?</p>
<div class="tr-reading"><span>Cosine <b>422 buyers</b></span><span>BM25 <b>434 buyers</b></span></div>
<code>cargo notebooks snap</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/snap.ipynb">Open snap ↗</a>
</article>
<article>
<img class="tr-cover" src="assets/prism.webp" width="1200" height="400" loading="lazy" alt="Three beams meet in a prism and light up a handwritten eight.">
<div class="tr-eyebrow">43 / Digits · Test · Seed 42</div>
<h3>Can the first two guesses both gain probability?</h3>
<p>The classifier gets more confident in a wrong guess. Why does log loss ↓ fall on three mistakes but rise overall?</p>
<div class="tr-reading"><span>Raw <b>0.13504</b></span><span>Scaled <b>0.13813</b></span></div>
<code>cargo notebooks prism</code>
<a href="https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/prism.ipynb">Open prism ↗</a>
</article>
</div>

In [lesson 43](shared-temperature.md#can-the-first-two-guesses-both-gain-probability),
start with row 679. The top two guesses are 4 and 5. Open `digit.svg`.
Which of the other eight gives up the most probability? In step 6,
set `example` to `6`, then `10`. Compare the two rows in `penalties.csv`
with the contributions of all correct and wrong guesses in `parts.svg`.

In [lesson 42](buyer-bm25.md#follow-shopper-2738), change `slots` from
4 to 5 in step 3. Does shopper 2738 get a match on an item they had
never bought before? Rerun steps 3–6. Compare `ranks.csv` for this
shopper with `buyers.csv` for all 1,521 returning buyers. Then find
`k = 10` in `depths.csv` and compare first-time hits with buyers reached.

In [lesson 41](time-folds.md#move-the-clock), change `gap` to `5` in
step 2. In step 6, compare `offset = 0` with `offset = 6`. When can
you first use the answer to the earlier forecast? Look for it in
`forecasts.csv`. Check whether the lower weekly RMSE also means lower MAE.

In [lesson 40](inverted-cosine.md#follow-one-word), inspect `visits.csv`
after step 4. In step 5, change `rank` from `37` to `15`. Which words
explain the Float32 result? Do they explain the Int8 result too? Look in
`scores.csv` for the last rank at which the two lists differ.

In [lesson 39](dense-filter.md#try-the-search-in-rust), change `places`
from 5 to 4 in step 4. Does the cake stand still fit? Compare
[the words behind the scores](csr-cosine.md#which-words-put-the-bag-ahead).
Request 50 in step 5, then open `shortlists.csv` after step 6.
Find the first row where `shared` changes to `false` for each index.

In [lesson 38](shared-ensemble.md#try-two-flowers), change `row` from
`1` to `13` in step 5. Compare `flower.svg` with the loss on all
30 flowers in `loss.svg`. Which model would you keep if you had room
for just **8,000 bytes**?

In [lesson 37](story-search.md#try-three-queries), change the query in
step 5 to `Harbor lighthouse`. Which two titles remain when you hide
rows 0 and 2? Compare the order in the two charts. Each has its own
score scale. [Run the three Rust BM25 engines on the same six titles](story-engines.md#try-six-headlines)
or [account for all 800 bytes in the BM25 index](story-build.md#check-your-own-catalog).

In [lesson 36](cross-validation.md#nine-trips-two-stops), change `hill`
to `1.` in step 2. Which scores become equal? In step 6, compare
the two largest folds with the pooled loss.

In [lesson 35](weighted-evaluation.md#count-the-listeners), change
`audience` to `2.` in step 2. Do the predictions tie? Try `1.` next.
In step 5, explain why the two seeds swap places on accuracy.

In [lesson 34](rank-map.md#move-the-second-bookmark), try `second = 3`
in step 2. In step 3 return `vec![0_u32, 4]`, then `Vec::<u32>::new()`.
Which scores reflect the book that never reached the reader?

These observations come from the bundled native CPU recipes. See the
[split sizes and data sources](recipes.md), [training heatmap](analysis.md#read-the-heatmap), [ranking caveats](ranking.md#rank-restaurants-for-new-diners),
[retail shortlists](retail.md#three-slots-or-ten), [retrieval misses](candidates.md), [section switches](clicks.md#who-benefits-from-three-slots), [alert tradeoffs](decisions.md) and [tuning protocol](tuning.md). Finish choosing settings on validation
before running a lesson’s final test comparison.

To compare incoming features before scoring, try the [Bike Sharing
calendar chart](analysis.md#plot-category-shift) in lesson 3 and
[change the rare group](analysis.md#what-does-pooling-hide) in lesson 6.
To [read a reliability diagram](classification.md#plot-reliability),
start with 30 flowers in lesson 1. In lesson 14, see how **the same 3,010
letters** move between confidence bands without changing class.

In lesson 5, change `last_score` to `1.0` in step 3. Which of the
17 comparisons now has the most weight? Compare `shares.svg` with
`weighting.svg` and [check whether the improvement repeated](rank-weighting.md#did-the-improvement-repeat).

In lesson 10, change `batch` in step 6 to `8192`. How much space do
the inputs need? In step 7, switch `visitor` to `2`. Compare
`channels.csv` with the [animated feature grid](sparse-inputs.md#follow-one-visitor).
In step 8, try `reader = 6`. [Shorten the vector](embedding-reuse.md#keep-the-original-vector).
Which changes more: cosine similarity or the chance of weather?

In lesson 15 change `choice` to `20` and rerun step 7. [Compare the
three different winning limits](graph-sweep.md#let-ranknet-choose-ten).
In lesson 16, change `every` to `2`, then `5` and rerun steps 6–8.
[Which display rule](repeats.md#let-ranknet-fill-the-shelf) finds at
least 450 first purchases with NDCG@10 of 0.47 or higher?

In lesson 17, change `compare` in step 6 to `0.5` and rerun just that
cell. Which seed benefits least? Start again with `dataset = "mpg"` to
[compare the shells with the cars](robust.md). In a fresh folder try
`TargetScaling::Robust` in step 1. Does [a steadier scale](scaling.md)
give better predictions? For a fixed threshold in rings or mpg, set
`fixed_cutoff = true` before fitting. Check both units in `scores.csv`.

In lesson 18, change `penalty` in step 4 to `32` and rerun that cell.
[Which clocks leave the first ten?](diversity.md#move-the-red-clock)
Switch `by_text` to `false` in step 6. The scores now compare buyers
instead of descriptions, without changing a single suggestion.

In lesson 19, change `example` from `9` to `12` in step 6. Set `k = 1`
and rerun that cell. [Which search gets the Y right?](letter-neighbors.md#follow-a-letter)
Try `k = 10`. How many of the other nine letters match?
In step 8, change `voters` to `4`. [Which two letters swap
places](compact-index.md#when-two-letters-swap) when you shrink the index?

In lesson 20, [inspect the ink patterns](digit-votes.md#follow-a-digit)
in step 6. Try `example = 337`, then `34`. Is the network right?
What happens if you change the vote weight in step 2 to `0.25`?

In lesson 21, [follow visitor 91](suffix.md#follow-five-clicks) in step 3.
In step 6, change `depth` from `5` to `1` and rerun the remaining cells.
How often does the history rule guess a switch? Set `weight` to `0`
to check your network scores against the blend.

In lesson 22, set `preview_seed` to `7` and rerun step 2. Which days
could appear in the first update? Change four batches to six. Does
the [first block reach July](packing.md#which-days-can-meet)?

In lesson 23, [follow a spike](energy.md#follow-a-reading). Set `t = 1017`
in step 2, then rerun the comparison below the fit. What happens if
your last known reading is the highest in validation?

In lesson 24, set `stride = 4` in step 1. Do the four numbers change?
In step 5, try `row = 0` and [compare the probabilities with row 173](motion.md#follow-a-window).

In lesson 25, set `review_percent = 20` in step 4 and rerun that cell.
How many more messages do you read to [find half the spam](spam.md#choose-a-review-budget)?

In lesson 26, try `parts = 2` in step 3. [Follow the calls](bank.md#follow-the-calls)
and compare the gaps. Set `percent = 1` in step 4. Does recall improve?

In lesson 27, set `shopper = 1512`, `product = 53` and `k = 8` in step 2.
Why does the [weighted vote](shoppers.md#follow-the-purchase) fall at 10
even though the number of buyers stays the same?

In lesson 28, [follow sweep 15](airfoil.md#follow-a-sweep) in step 5.
Change `sweep` to `12` and rerun that cell. Does the model that found
the peak on sweep 15 do better at 200 Hz here?

In lesson 29, [rewrite a headline](headlines.md#rewrite-the-headline)
in step 5. Try `"Robot joins band on stage"` and then `"Robot joins band"`.
How close are the top two desks after the edit?

In lesson 30, [try a review](reviews.md#try-a-review). In step 5 change
`review` to `"Fast service but awful dumplings"`. What happens to the
positive probability when you remove `Fast`? Try repeating `awful`.

In lesson 31, [follow two products](hash-buckets.md#follow-two-products).
Set `sizes` to `[256, 512, 1024]` in step 3. Which bucket gets each
product at 512? This edits the collision check. Step 4 still fits the
original three models for comparison.

In lesson 32, set `i = 3` in step 4 to change 500 Hz to 400 Hz. Which of
the five ramps moved? Try [the same reading with nine ramps](piecewise.md)
and check the missing flag in step 5.

In lesson 33, [average three predictions](ensemble.md#try-one-reading).
Change `row` from `1` to `17` in step 3. When does the mean miss by
more than seed 42? In step 5, set `batch = 32` and count the file reloads.

## Time and memory

```sh
cargo notebooks --output runs/my-lessons
```

Choose a new folder for the full run. Each lesson gets a subfolder.
Open **`lessons.csv`** for model counts, charts, seconds and peak RAM.
View the same timings in **`time.svg`** and memory in **`ram.svg`**.
If a peak is unavailable, the CSV leaves it blank and the RAM plot is
omitted. For one lesson, use `cargo notebooks msweb` and open `lesson.json`.

### How long should I allow?

{{#include ../design/lesson-costs.md:overview}}

Other work was running on this machine. Use the times to plan a lesson.
The table gives exact counts and the measurements for each chart below.

<div class="tr-figures">
<img src="assets/benchmark-lessons-time.svg" alt="Elapsed seconds per lesson ↓ on a common scale. The table lists each time beside its number of fits and charts.">
<img src="assets/benchmark-lessons-ram.svg" alt="Peak RAM per lesson in MiB ↓, measured in a fresh process for each lesson. All values follow.">
</div>

{{#include ../design/lesson-times.md}}

`cargo notebooks --check` · macOS · Rust 1.100.1. Each lesson ran in a
**fresh process**. Seconds include preparation, fitting, evaluation and
file writes, excluding compilation and checks. Peak RAM covers the process
up to that point. Both text editors export their states after measurement.
The fit count includes three logistic models in lessons 29 and 30.
Lesson 21 also saves a separate count table. Lesson 37 builds two
search indexes and counts zero fits. Lesson 38 reuses one of its
three separate fits as the baseline and trains one shared network.
Lesson 39 compares dense and sparse retrieval without fitting a network.
Lesson 40 follows posting lists and checks all the Float32 results
against a row scan. Lesson 41 trains two networks for the same
evaluation week. Lesson 42 builds two product graphs from purchase
counts without training a network. Lesson 43 counts one shared network;
its separate temperature fit adds no network weights. The chart count
excludes the two summary plots.
For the cost of
reranking alone, see [six penalties on one and four threads](diversity.md#time-and-peak-ram).

Regression, Retail and Microsoft Web include [ten paired shuffles](embeddings.md#try-a-different-shuffle)
on validation data. In lesson 13, change `signal` to `"cosine"` in step 10.
Compare the directions of the bars: [text helped when shuffled](msweb.md#when-a-shuffle-helps)
in nine rounds. In step 11, set `top = 1` to compare [peer votes](peer-votes.md)
with confidence and both networks. Rerun only the chart cell.

Files on disk are separate. Retail writes about **98 MiB** of output.
Candidates prints a command to [benchmark in-memory scoring against CSV](candidates.md#time-the-ranking-step).
For Hybrid, [measure index reuse](indexing.md) separately from training
or [time step 10’s incoming shoppers](requests.md).
For Microsoft Web, [compare scoring and ranking](msweb.md#time-and-peak-ram).
For the temperature fit alone, see [time and peak RAM](confidence.md#time-and-peak-ram).

### Do we need to keep every prediction?

In **Confidence**, we compare all 26 class ranks for 3,010 letters before
and after scaling. Keeping both lists would store **156,520** class and
probability pairs. Instead, step 6 checks up to **256 letters** at a
time, at most **13,312** pairs. Step 7 scans to the requested row and
scores just that letter. Change `example` from `12` to `1` and rerun that cell.

**Peak RAM fell in all 12 pairs.** Median usage dropped from **14.92
to 12.47 MiB** in the first session and from **14.47 to 12.20 MiB**
in the second. Time was less predictable. The batched lesson, which
also draws two extra plots, ran faster in five pairs and slower in seven.

<div class="tr-figures">
<img src="assets/benchmark-lesson-batches-ram.svg" alt="Median peak RAM, lower is better. Keeping 3,010 vs 256 rows: 14.92 vs 12.47 MiB in session 1, 14.47 vs 12.20 MiB in session 2.">
<img src="assets/benchmark-lesson-batches-time.svg" alt="Median lesson time, lower is better. Keeping 3,010 vs 256 rows: 2.45 vs 2.77 seconds in session 1, 3.40 vs 3.23 in session 2.">
</div>

<details>
<summary>How much of the time was training? · 24 runs</summary>

{{#include ../design/lesson-batches.md}}

**Full** keeps both lists for all rows. **Batched** checks one block
at a time. Each column shows medians of six runs. **Paired change**
uses the difference within each round; **Lower in** counts rounds
where batching used less time or memory. Each fit chose the same model
and produced identical scores. [Repeat the measurements](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#checking-ranks-in-batches).

</details>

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
