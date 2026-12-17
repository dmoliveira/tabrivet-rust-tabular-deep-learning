// Progressive enhancement: the first recipe and chapter links also work offline
// without JavaScript. The commands are plain text for mdBook's copy button.
(() => {
  if (location.pathname.endsWith("/print.html")) return;
  for (const root of document.querySelectorAll("[data-pool]")) {
    const { examples } = JSON.parse(root.querySelector("template").content.firstChild.data);
    const shopper = root.querySelector("select");
    const buttons = root.querySelector(".tr-cutoffs");
    const grid = root.querySelector(".tr-tiles");
    const title = root.querySelector("strong");
    const result = root.querySelector("[aria-live]");
    for (const e of examples) shopper.add(new Option(`Shopper ${e.shopper}`, e.shopper));
    for (let i = 0; i < 128; i++) grid.append(document.createElement("span"));
    let limit = 10;
    function draw() {
      const { bought, name, ranked, retrieved } = examples[shopper.selectedIndex];
      const pool = limit === 128 ? null : retrieved.slice(0, limit);
      const shown = ranked[limit];
      const match = retrieved.indexOf(bought) + 1;
      const rank = shown.indexOf(bought) + 1;
      title.textContent = `Bought item ${bought} · ${name.toLowerCase()}`;
      for (const button of buttons.children) button.setAttribute("aria-pressed", String(+button.value === limit));
      Array.from(grid.children).forEach((tile, id) => {
        const position = shown.indexOf(id) + 1;
        const included = !pool || pool.includes(id);
        tile.classList.toggle("included", included);
        tile.classList.toggle("bought", id === bought);
        tile.textContent = position || "";
        tile.title = `Item ${id} · ${position ? `rank ${position}` : included ? "scored" : "excluded"}`;
      });
      const retrieval = !pool ? "All 128 products reached RankNet." :
        `${pool.length} products reached RankNet. ` + (match ? `The purchase was text match ${match}.` : "The purchase had no positive text match.");
      const outcome = rank ? `Hit at rank ${rank}.` : pool && !pool.includes(bought)
        ? "Miss: retrieval left it out." : "Miss: RankNet put it outside the top ten.";
      result.textContent = `${retrieval} ${outcome}`;
    }
    for (const k of [10, 50, 128]) {
      const button = document.createElement("button");
      button.type = "button";
      button.value = k;
      button.textContent = k === 128 ? "All 128" : `Up to ${k}`;
      button.addEventListener("click", () => { limit = k; draw(); });
      buttons.append(button);
    }
    shopper.addEventListener("change", draw);
    draw();
    root.hidden = false;
  }
  for (const figure of document.querySelectorAll("[data-percentiles]")) {
    const [header, row] = figure.querySelector("template").content.firstChild.data
      .trim().split(/\r?\n/).filter(Boolean).map(line => line.split(","));
    const run = Object.fromEntries(header.map((field, i) => [field, row[i]]));
    const buttons = figure.querySelector(".tr-cutoffs");
    const tiles = figure.querySelector(".tr-tiles");
    const result = figure.querySelector("[aria-live]");
    const n = Number(run.calls);
    for (let i = 0; i < 100; i++) tiles.append(document.createElement("span"));
    for (const p of [50, 95, 99, 100]) {
      const key = p === 100 ? "max" : `p${p}`;
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = p === 100 ? "Max" : key;
      button.addEventListener("click", () => {
        for (const other of buttons.children) {
          other.setAttribute("aria-pressed", String(other === button));
        }
        const rank = Math.ceil(n * p / 100);
        const us = Number(run[`${key}_us`]).toFixed(3);
        Array.from(tiles.children).forEach((tile, i) => {
          tile.className = i === p - 1 ? "cutoff" : i < p ? "included" : "";
        });
        result.textContent = `${button.textContent} · ${us} µs at position ${rank.toLocaleString("en-US")}. ` +
          (p === 100 ? "This is the slowest call." : `At most ${(n - rank).toLocaleString("en-US")} calls took longer.`);
      });
      buttons.append(button);
    }
    const legend = document.createElement("small");
    legend.textContent = `Fastest → slowest · ${n / 100} calls per tile`;
    tiles.before(legend);
    buttons.children[2].click();
  }
  for (const figure of document.querySelectorAll("[data-windows]")) {
    const dates = figure.querySelector(".tr-cutoffs");
    const note = figure.querySelector("[aria-live]");
    const months = [...figure.querySelectorAll("li")];
    months.forEach((period, cutoff) => {
      const { date, day, stage, end } = period.dataset;
      if (!date) return;
      const label = period.firstChild.textContent;
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = date;
      button.setAttribute("aria-pressed", String(period.dataset.role === "Labels"));
      button.addEventListener("click", () => {
        for (const other of dates.children) {
          other.setAttribute("aria-pressed", String(other === button));
        }
        months.forEach((month, i) => {
          const role = i < cutoff ? "History" : i === cutoff ? "Labels" : "Future";
          month.dataset.role = role;
          month.querySelector("span").textContent = role;
        });
        note.textContent = `${stage} · Day ${day}. Use purchases through ${end} to predict ${label}.`;
      });
      dates.append(button);
    });
  }

  const lab = document.querySelector("[data-lab]");
  if (!lab) return;
  const choices = lab.querySelector(".tr-choices");
  const code = lab.querySelector("pre code");
  const title = lab.querySelector("[data-title]");
  const intent = lab.querySelector("[data-intent]");
  const reading = lab.querySelector("[data-reading]");
  const link = lab.querySelector("[data-link]");
  const observations = {
    iris: reading.textContent,
    heatmap: "Open cars.svg. Heavier cars tended to get fewer miles per gallon (Pearson r = −0.89 across 280 training cars).",
    incoming: "All nine candidates used familiar formats. Audio gained 19.17 percentage points. Try pooling formats in the walkthrough.",
    calendar: "Open calendar.svg. Month shares changed by 83.18% total variation, weekday shares by just 0.96%. Neither had unseen values.",
    economy: "RMSE fell from 11.86 mpg for the training mean to 4.17 mpg on 58 newer cars. Lower is better.",
    robust: "On the altered table, Huber δ 0.25 cut mean validation RMSE from 4.32 to 2.09 rings. Lower is better. Squared error won on the original table.",
    scaling: "On the altered shells, robust scaling lowered validation RMSE from 2.086 to 2.017 rings at δ 0.25. With squared error the same change raised RMSE.",
    days: "Mean deviance: 105.49. The average absolute miss (MAE) was 654 rentals per day. Lower is better for both.",
    upper: "Coverage is the fraction of targets at or below the estimate. Aim for about 90%.",
    rings: "A cutoff of about 3.35 rings from 620 calibration rows.",
    notes: "A cutoff from 189 labeled calibration rows. Check for empty sets on new data.",
    search: "24 rows in ranked.csv: three options for each of eight constructed queries.",
    dining: "NDCG@10 was 0.8557 across 23 eligible diners. Higher is better: the best-rated venues appear earlier.",
    preferences: "Diner U1010 rated eight venues. RankNet skips 11 ties and learns from 17 comparisons. The first pair is [71, 74].",
    venues: "Distance separated all 69 validation pairs with identical inputs. Mean NDCG@10 ↑ rose from 0.8658 to 0.8713, but only one seed improved.",
    books: "Wild Flowers first for Ada and City Sketches first for Kai.",
    retail: "Validation NDCG@10: 0.5131 for RankNet vs 0.4819 for repeats, across 1,161 shoppers with purchases. Higher is better.",
    shoppers: "Seed 42 · validation NDCG@10 ↑ 0.5131 → 0.5173. The tea glass moved from rank 17 to 9. The lunch bag fell from 10 to 12.",
    retrieve: "28,475 candidates for 2,920 shoppers. On validation, 991 of 1,161 buyers had at least one purchase in their list.",
    candidates: "Scoring up to 50 products cut network rows by 68%. Validation NDCG@10 fell from 0.5131 to 0.5119. Higher is better.",
    layouts: "The three methods should match on every ID and score. Compare search time, wall time and peak RAM. Lower is better for each.",
    related: "With ten links per product, the two graphs returned the same 103,015 candidates. The 50-slot lists found 63.81% of each buyer’s purchases on average.",
    sweep: "For 2,877 products, ten links used 252,760 bytes. With votes, validation recall@50 rose from 33.25% at 50 links to 34.95% at ten.",
    repeats: "On 2,877 products, the bonus raised recall@50 from 34.99% to 44.18%. Reserving every third slot lifted first-time hits@10 from 28 to 297, with 42.39% recall.",
    shelves: "On 128 products, RankNet lifted first-time hits@10 from 366 to 463 with three reserved slots. With votes alone, first-time hits fell from 549 to 252.",
    diversity: "A text penalty of 8 moved the red clock from second to fifth. Mean text overlap fell from 0.1195 to 0.1012, but validation NDCG@10 slipped from 0.5131 to 0.5071.",
    cache: "With a 64.5 KiB index and four threads, six reranks by shared buyers took 2.93 ms after setup. Median peak RAM was 8.76 MiB.",
    pools: "With overlap, sharing cut scoring from 374,887 to 152,530 rows. Median ranking time fell from 55.84 to 25.78 ms. Peak RAM stayed near 10.8 MiB.",
    hybrid: "At the same list length for each shopper, validation recall rose from 74.13% for text to 75.79% for the hybrid. With up to 50 slots, the hybrid reached 76.77%.",
    indexing: "All three methods should return the same 129,538 scores. Check which uses the least peak RAM and which finishes a repeat search fastest.",
    deadlines: "Four threads finished 99,428 of 100,416 four-shopper calls on time. Change the deadline to 75 µs and check how many calls were late.",
    adaptive: "For one shopper, p50 fell from 14.83 to 7.83 µs. With four shoppers, peak RAM rose in all six pairs. Change the measure to see the tradeoff.",
    msnbc: "Top 3 accuracy on 37,053 validation visitors: 87.26% for TabRivet vs 85.32% for a rule using the last two sections. Higher is better.",
    suffix: "Visitor 91 has just one exact training match. Raise strength from 1 to 100. The first choice changes from misc (83.92%) to local (58.74%).",
    shuffle: "Only the 18-batch block reaches July. It also gave the lowest mean validation deviance, 92.11, though four batches won on two of the three seeds.",
    energy: "On 3,024 validation readings, RMSE fell from 114.12 Wh for the last reading to 86.32 Wh for the network. Lower is better.",
    airfoil: "Validation sweep 15 · seed 42. The measured peak is at 4,000 Hz. Raw inputs put it at 3,150 Hz and logged inputs at 4,000 Hz. Now try sweep 12.",
    ramps: "At 500 Hz, the first of five ramps is 69.77% full. Validation RMSE ↓ was 2.25 dB for Scalar vs 2.85 dB for Ramp 5 at seed 42.",
    ensemble: "The microphone measured 117.195 dB. The mean prediction missed by 0.315 dB and seed 42 by 0.391 dB. Now try row 17.",
    petals: "On 30 validation flowers, three separate models got 29 right using 20,628 bytes. Three members sharing one network got 28 right using 8,172 bytes. Try flower 13.",
    buckets: "With 256 buckets, both keys land in 159. With 1,024, the network gives the harmonica a higher chance of being bought again.",
    headlines: "Robot joins band on stage → entertainment at 80.88%. Switch off stage: technology edges ahead at 47.43%. Try the same edit with logistic regression.",
    news: "June · seed 42. Logistic regression found 4,578 of 5,848 health headlines. Of the 5,501 it sent to the health desk, 923 belonged elsewhere.",
    reviews: "Words alone give both soups 50.37% positive. With character triples, delightful gets 94.01% and disappointing 3.14%. What if you remove the adjective?",
    sentiment: "Yelp · Logistic · seed 42. Adding triples finds 25 more correct labels, but the number of mistakes with at least 90% confidence rises from 9 to 61.",
    motion: "The network got 1,132 of 1,390 validation windows right. Confusing sitting and standing accounted for 128 of its 258 mistakes.",
    spam: "The top 87 scores find 86 spam messages. That’s 98.85% precision but only 25.83% recall. What if you can read 175?",
    bank: "The model got 88.93% right without guessing yes once. It expected 495 subscriptions across 8,238 validation calls. There were 912.",
    atlas: "Of 3,351 shoppers, 1,521 bought a catalog product. On those lists, random order scores 0.07458 and the network scores 0.45583.",
    sparse: "At 8,192 rows per batch on one thread, peak RAM fell from 10.33 to 7.24 MiB. Every probability and embedding matched.",
    vectors: "On one thread with CSR inputs, embedding plus prediction fell from 21.91 to 14.40 ms. Peak RAM was 8.07 vs 8.03 MiB.",
    typeTray: "For validation row 9, three of the first five matches were D’s using the inputs. All five were D’s using the learned vectors.",
    digitVotes: "On validation row 205 the vote corrects an 8 to a 1. Compare 48 lookups with 769: both get 760 digits right, but the probabilities differ.",
    compact: "The labeled Letters index shrinks from 4.55 to 1.22 MiB. Inspect validation row 1169: one different neighbor turns E into S.",
    msweb: "With ten slots, RankNet found 77.05% of hidden areas vs 74.81% for conditional visit rates. Compare the same 3,398 validation visitors in comparison.json.",
    peers: "Validation NDCG@10 rose from 0.54914 to 0.56576 with peer votes. Higher is better: the hidden area appeared earlier on average.",
    links: "Ten links per area used 15% of full graph storage and found 2,622 hidden visits, three fewer than the full rule. Check who gained or lost a hit.",
    features: "128 products × 233 terms. Shopper 0’s strongest terms are alarm, bakelike and clock.",
    wine: "35 rows of 16 numbers, in the original CSV order.",
    letters: "Three pairs of class IDs and probabilities per row, out of 26 possible classes.",
    confidence: "The fitted temperature was 1.3825. The model still put N ahead of U on test letter 12, but gave U 3.96% instead of 1.27%.",
    scaledMean: "On Digits, mean test log loss ↓ fell 4.93% across three seeds. Seed 42 got worse. Try the fitted temperature on its first mistake.",
    fuel: "Shuffling weight increased validation RMSE by 3.22 mpg on average.",
    pair: "RMSE rose by 5.30 mpg when both measurements came from the same donor car. Compare all ten shuffles in the walkthrough.",
    similar: "Tides and Flight both match the query. Ties preserve catalog order.",
    grid: "Four settings × three seeds. Width 32 without dropout had the lowest mean log loss.",
    alerts: "On the decision split, the selected rule missed 10 failures and raised 10 false alarms. Check the test split in the walkthrough.",
    paused: "Seven updates put the cursor 16 rows into the second epoch.",
  };
  // Mirror each desktop row in the native picker for narrow screens.
  const picker = document.createElement("select");
  picker.className = "tr-picker";
  picker.setAttribute("aria-label", "Choose an experiment");
  const buttons = [];
  picker.addEventListener("change", () => buttons[picker.selectedIndex].click());
  choices.after(picker);
  addGroup("Models", [
    ["Classify", title.textContent, intent.textContent, "quickstart.html", "iris/multiclass.toml", "iris"],
    ["Predict", "Auto MPG · Estimate fuel economy",
      "Predict miles per gallon from measurements and origin. RMSE gives larger mistakes more weight.",
      "recipes.html#predict-a-number", "mpg/regression.yaml", "economy"],
    ["Average", "Airfoil · Three predictions or one?",
      "Train the same network three times. Does averaging the predictions get you closer to what the microphone measured?",
      "ensemble.html#try-one-reading", "ensemble", "ensemble", "notebooks"],
    ["Petals", "Iris · Can three guesses fit in one file?",
      "Compare each member’s guess with the mean. Can averaging fix a mistake when all three choose the same wrong species?",
      "shared-ensemble.html#try-two-flowers", "petals", "petals", "notebooks"],
    ["Huber", "Abalone · What if 8 rings becomes 80?",
      "Multiply every twentieth training label by ten. Compare four losses on the same 453 validation shells across three seeds.",
      "robust.html#compare-the-same-validation-rows", "robust", "robust", "notebooks"],
    ["Scale", "Abalone · How big is a large miss?",
      "Keep the loss fixed. Switch from the standard deviation to the middle half of the training labels. Check all three seeds.",
      "scaling.html#keep-the-loss-fixed", "robust --scaling --archive", "scaling", "xtask"],
    ["Counts", "Bike Sharing · Estimate daily rentals",
      "Fit a Poisson model using the calendar and weather. Check mean deviance on 92 validation days.",
      "recipes.html#predict-a-count", "bikes/poisson.yaml", "days"],
    ["Tune", "Car Evaluation · Does dropout help?",
      "Compare validation log loss for two widths and two dropout rates using the same three seeds.",
      "tuning.html", "cars/classifier.yaml", "grid", "tune"],
    ["Resume", "Iris · Recover a paused fit",
      "Pause in the middle of an epoch. Restore the optimizer, weights and next input position.",
      "training.html#pausing-work", "iris/multiclass.toml", "paused", "resume"],
    ["Mix rows", "Bike Sharing · Can the first update include July?",
      "Start in January and mix 1, 4 or 18 batches. Compare the calendar, memory budget and validation errors for three seeds.",
      "packing.html#which-days-can-meet", "shuffle", "shuffle", "notebooks"],
    ["Energy", "Appliances · Forecast one reading an hour ahead",
      "Stop at the last known meter reading. Predict the sixth reading ahead, then check when a spike makes a simple rule hard to beat.",
      "energy.html#follow-a-reading", "energy", "energy", "notebooks"],
    ["Airfoil", "Airfoil Self-Noise · Trace a frequency sweep",
      "Change only the inputs. Which network puts the peak at the measured frequency? Check its error at the low end, too.",
      "airfoil.html#follow-a-sweep", "airfoil", "airfoil", "notebooks"],
    ["Motion", "Phone activities · Is the wearer standing?",
      "Summarize 2.56 seconds from nine phone sensors. Compare six probabilities, then look for patterns in the mistakes by person.",
      "motion.html#follow-a-window", "motion", "motion", "notebooks"],
    ["Headlines", "A robot joins the band · Choose a desk",
      "Switch words on and off in a made-up headline. Which word changes the leading topic? Inspect six hidden units as you edit.",
      "headlines.html#rewrite-the-headline", "headlines", "headlines", "notebooks"],
    ["News", "News Aggregator · Follow the health desk",
      "Train on earlier months. When the model sends a headline to the wrong desk, is that a miss or a false positive?",
      "news.html#follow-one-desk", "topics --archive", "news", "xtask"],
    ["Reviews", "Two bowls of soup · Edit a review",
      "A movie delights. Does the model recognize delightful soup? Turn words on and off to see which pieces match.",
      "reviews.html#try-a-review", "reviews", "reviews", "notebooks"],
    ["Sentiment", "Yelp · Count confident mistakes",
      "Train on movies and products, then try another site. How can higher accuracy come with worse log loss?",
      "sentiment.html#where-the-loss-comes-from", "sentiment --archive", "sentiment", "xtask"],
    ["Spam", "Spambase · Review one message in ten",
      "Sort 875 validation messages by score. Compare how much spam reaches the queue with how much stays outside it.",
      "spam.html#choose-a-review-budget", "spam", "spam", "notebooks"],
    ["Calls", "Bank Marketing · Predict before the phone rings",
      "Compare the expected and recorded subscription counts across three consecutive groups of calls.",
      "bank.html#follow-the-calls", "bank", "bank", "notebooks"],
  ]);
  addGroup("Features", [
    ["Ramps", "Airfoil · Give frequency five slopes",
      "Move from 400 to 500 Hz. Which inputs change? Compare the errors with one, five and nine frequency channels.",
      "piecewise.html#try-500-hz", "ramps", "ramps", "notebooks"],
    ["Buckets", "Online Retail · When two keys collide",
      "Hash shopper 203’s two purchases. Do the predictions change if each key gets its own bucket?",
      "hash-buckets.html#follow-two-products", "buckets", "buckets", "notebooks"],
    ["Similar letters", "Letters · Find a D among 12,136 letters",
      "Find neighbors by shape measurements, then by the features a classifier learned. Does the same search win for a Y?",
      "letter-neighbors.html#follow-a-letter", "similar", "typeTray", "notebooks"],
    ["Int8", "Letters · Fit the index into 2 MiB",
      "Pack each coordinate into one byte. Compare the closest matches, prediction time and peak RAM on the same validation rows.",
      "compact-index.html#when-two-letters-swap", "compact-index --archive", "compact", "xtask"],
    ["Analyze", "Auto MPG · Draw a heatmap",
      "Compare the training and validation inputs. Plot relationships between measurements and fuel economy using only the training cars.",
      "analysis.html", "mpg/regression.yaml", "heatmap", "describe",
      "--correlate horsepower,weight,year,mpg --heatmap cars.svg"],
    ["Compare", "Bookshelf · Check a new batch",
      "Compare the mix of book formats before and after rare values are grouped. The new candidates need no labels.",
      "analysis.html#check-classes-and-categories", "shelf/recommend.yaml", "incoming", "describe",
      "--compare examples/shelf/candidates.csv"],
    ["Shift", "Bike Sharing · Plot a change of season",
      "Compare 547 training days with 92 validation days. Which changes more: month or weekday?",
      "analysis.html#plot-category-shift", "bikes/poisson.yaml", "calendar", "describe",
      "--category-shift calendar.svg"],
    ["Matrices", "Online Retail · Build a shopper profile",
      "Multiply one sparse purchase history by dense TF-IDF product vectors. Find similar products without training a model.",
      "features.html", "features", "features", "example"],
    ["Embed", "Wine · Turn rows into vectors",
      "Train on 13 chemical measurements. Export a 16-dimensional embedding per validation row.",
      "embeddings.html", "wine/classifier.yaml", "wine", "embed", "-o runs/wine/vectors.csv"],
    ["Explain", "Auto MPG · Shuffle one feature",
      "Shuffle each measurement ten times. See how much the validation error rises and how much it varies.",
      "embeddings.html#shuffle-one-feature-at-a-time", "mpg/regression.yaml", "fuel", "importance",
      "--permutations 10 --seed 42"],
    ["Pair", "Auto MPG · Move two inputs together",
      "Keep weight and horsepower paired. Compare their joint effect with each measurement alone on the same 58 cars.",
      "embeddings.html#shuffle-related-inputs-together", "mpg/regression.yaml", "pair", "importance",
      "--permutations 10 --seed 42 --shuffle-group weight --shuffle-group horsepower --shuffle-group weight,horsepower"],
  ]);
  addGroup("Uncertainty", [
    ["Digits", "Handwriting · Ask three neighbors",
      "Combine network probabilities with three training labels. What if you only search below 95% confidence?",
      "digit-votes.html#follow-a-digit", "digits", "digitVotes", "notebooks"],
    ["Quantiles", "Auto MPG · Estimate a percentile",
      "Fit the 90th percentile. Check how many validation cars fall at or below the estimate.",
      "recipes.html#estimate-a-percentile", "mpg/quantile.yaml", "upper"],
    ["Intervals", "Abalone · Predict a range of ring counts",
      "Choose a radius for 90% coverage on a separate split. Follow the walkthrough to check it on test rows.",
      "calibration.html", "abalone/regression.yaml", "rings", "calibrate", "--coverage 90 -o runs/rings/radius.json"],
    ["Class sets", "Banknote · Allow more than one answer",
      "Use a separate split to set the class cutoff. The walkthrough shows how to handle an empty set.",
      "calibration.html#predict-a-set-of-classes", "banknote/classifier.yaml", "notes", "calibrate", "--coverage 90 -o runs/notes/set.json"],
    ["Shortlist", "Letters · Suggest three labels",
      "Choose from 26 printed letters. Write the three most likely class IDs and their original probabilities.",
      "classification.html#shortlist-three-letters", "letters/classifier.yaml", "letters", "predict",
      "--top-k 3 -o runs/letters/shortlist.csv"],
    ["Confidence", "Letters · Adjust the probabilities",
      "Read the measured results offline. Compare held-out log loss and calibration error before and after scaling across three seeds.",
      "confidence.html#try-a-temperature", "confidence --archive", "confidence", "xtask"],
    ["Calibrate", "Digits · Adjust a shared model",
      "Replay fixed predictions. Compare one temperature on the mean with scikit-learn and check prediction time and peak RAM.",
      "shared-temperature.html#try-the-same-guess-twice", "shared-temperature --archive", "scaledMean", "xtask"],
    ["Alerts", "AI4I · Detect rare failures",
      "Choose an alert threshold on 1,250 separate synthetic observations. Count one miss as ten false alarms.",
      "decisions.html", "maintenance/classifier.yaml", "alerts", "threshold",
      "--false-negative-cost 10 -o runs/alerts/threshold.json"],
  ]);
  addGroup("Ranking", [
    ["Pairs", "Restaurants · Inspect an update",
      "Choose one training query before fitting. See which rows RankNet compares and how many pairs it uses per epoch.",
      "rank-pairs.html#follow-one-update", "restaurants/ranking.yaml", "preferences", "check", "--preview-query 1 --epoch 1"],
    ["Distance", "Restaurants · Break an input tie",
      "Compare 12 validation fits offline. See why telling two venues apart does not guarantee the better one ranks first.",
      "dining.html#try-a-pair", "dining --archive", "venues", "xtask"],
    ["Rank", "Restaurants · Rank rated venues",
      "Evaluate preferences for new diners, keeping each person’s ratings in a single split.",
      "ranking.html#rank-restaurants-for-new-diners", "restaurants/ranking.yaml", "dining"],
    ["Search", "Car Evaluation · Order search results",
      "Learn from cars in the same query. Save the top three options per query in ranked.csv.",
      "ranking.html", "cars/ranking.yaml", "search", "rank", "--item option --top-k 3 -o runs/search/ranked.csv"],
    ["Recommend", "Bookshelf · Pick two titles per reader",
      "Learn preferences from past visits. Score nine new candidates and write six recommendations.",
      "ranking.html#recommend-books", "shelf/recommend.yaml", "books", "recommend",
      "--group reader --item title --top-k 2 -o runs/books/books.csv"],
    ["Neighbors", "Bookshelf · Find similar items",
      "Compare one query with a catalog by embedding cosine similarity. Check the two closest titles.",
      "embeddings.html#find-similar-rows", "shelf/recommend.yaml", "similar", "neighbors",
      "--query examples/shelf/query.csv --item title --top-k 2"],
    ["Clicks", "MSNBC · Predict the sixth section",
      "Suggest three sections from five page requests. Check the results for readers who switched sections and those who stayed.",
      "clicks.html", "msnbc", "msnbc", "playbook"],
    ["History", "MSNBC · How much should one match count?",
      "Learn the endings of click paths. Try a shorter history and mix its probabilities with a network. Who gains a correct first choice?",
      "suffix.html#follow-five-clicks", "suffix", "suffix", "notebooks"],
    ["Discover", "Microsoft Web · Recover a hidden area",
      "Hide one visit, exclude the areas still visible and rank all the remaining choices. Check hit rate and how early the match appeared.",
      "msweb.html", "msweb", "msweb", "playbook"],
    ["Votes", "Microsoft Web · Split one vote",
      "Let each reference visitor split a vote among the other areas they saw. Replace one RankNet input and compare who gets a match.",
      "peer-votes.html#who-gained-a-hit", "msweb", "peers", "playbook", "--peer-votes"],
    ["Link limit", "Microsoft Web · How small can the graph be?",
      "Compare seven graph sizes. Change the number of links per area and see how many recommendations still fit in ten slots.",
      "peer-votes.html#how-many-links-do-you-need", "peer-links --archive", "links", "xtask"],
  ]);
  addGroup("Online Retail", [
    ["Atlas", "Online Retail · Which lists count?",
      "Check the 428,928 test candidates against their query counts, then compare NDCG@10 ↑, runtime and peak RAM.",
      "atlas.html#explore-one-fit", "atlas --archive --only retail", "atlas", "xtask"],
    ["Retail", "Online Retail · Rank the next basket",
      "Combine earlier purchases and product descriptions. Compare RankNet with three rules on the same 128 products.",
      "retail.html", "retail", "retail", "playbook"],
    ["Shoppers", "Online Retail · Ask similar shoppers",
      "Give RankNet one new input. What share of the nearest shoppers’ weight supports each product? Follow two purchases across rank ten.",
      "shoppers.html#follow-the-purchase", "shoppers", "shoppers", "notebooks"],
    ["Retrieve", "Online Retail · Find similar products",
      "Search 128 products with sparse matrices. Keep the ten closest positive text matches per shopper.",
      "candidates.html#compare-speed-and-ram", "candidates", "retrieve", "example"],
    ["Shared buyers", "Online Retail · Connect products by their buyers",
      "Find products that appeal to the same shoppers. Compare dense and sparse graphs at two limits on links per product.",
      "related.html", "related", "related", "xtask"],
    ["Trim links", "Online Retail · Fit a graph in 256 KiB",
      "Try five link limits. Find the graph that retrieves the most purchases within budget, then see which puts purchases first.",
      "graph-sweep.html#try-a-storage-budget", "graph-sweep --archive", "sweep", "xtask"],
    ["Repeat buys", "Online Retail · Make room for new products",
      "Reward past purchases. Count the first-time matches that disappear, then reserve every third slot for an unseen product.",
      "repeats.html#compare-the-same-shoppers", "repeats --archive", "repeats", "xtask"],
    ["Fill ten slots", "Online Retail · Choose a display rule",
      "Train one RankNet. Give new products priority in selected slots and compare first purchases with ranking quality.",
      "repeats.html#let-ranknet-fill-the-shelf", "repeats", "shelves", "notebooks"],
    ["Variety", "Online Retail · Move the red clock",
      "Keep the best suggestion. Spread similar items apart using product text or past buyers, then count the matches you lose.",
      "diversity.html#move-the-red-clock", "diversity", "diversity", "notebooks"],
    ["Hybrid", "Online Retail · Combine two searches",
      "Give products a vote for their rank in each list. Compare three time windows, then train one network to choose the first ten.",
      "hybrid.html", "hybrid", "hybrid", "notebooks"],
    ["Rerank", "Online Retail · Choose a pool size",
      "Train a single neural ranker. Send it 10, 50 or all 128 products and check how many buyers get a match in ten slots.",
      "candidates.html", "candidates", "candidates", "notebooks"],
  ]);
  addGroup("Serving", [
    ["Sparse rows", "MSNBC · Keep nine values instead of 103",
      "Pack one visitor’s inputs, then compare prediction time and peak RAM for all 37,053 visitors. Change the batch size and try four threads.",
      "sparse-inputs.html#follow-one-visitor", "sparse-inputs --archive", "sparse", "xtask"],
    ["Vectors", "MSNBC · Use one embedding twice",
      "Find a similar visitor and predict a news section. Try changing the vector’s length, then check the cost of computing the original twice.",
      "embedding-reuse.html#keep-the-original-vector", "embedding-reuse --archive", "vectors", "xtask"],
    ["Share scores", "Online Retail · Score shared products once",
      "Compare three ranking passes with one. Check time and RAM when the candidate lists overlap, match exactly or have no products in common.",
      "candidates.html#rerank-several-pools-together", "pool-reuse --archive", "pools", "xtask"],
    ["Cache pairs", "Online Retail · Reuse item similarities",
      "Compare index setup, six diversity reranks and whole-process peak RAM. All three methods return the same products in the same order.",
      "diversity.html#time-and-peak-ram", "diversity --archive", "cache", "xtask"],
    ["Reuse", "Online Retail · Reuse a hybrid index",
      "Build the buyer graph and text index once. Time four full searches with separate matrices and with one or four index threads.",
      "indexing.html", "index", "indexing", "xtask"],
    ["Deadline", "Online Retail · Will the batch finish on time?",
      "Read the recorded timings for 2,877 products. Count requests that finished within 100 microseconds for 1, 4 and 16 shoppers.",
      "requests.html#try-a-deadline", "requests --archive 2877 --deadline-us 100", "deadlines", "xtask"],
    ["Adaptive", "Online Retail · Find the same 50 products faster",
      "Compare two search implementations on 941,400 calls. Pick a round and check typical time, slow calls, throughput and peak memory.",
      "shelves.html#compare-a-pair", "request-speed --archive", "adaptive", "xtask"],
    ["Benchmark", "Online Retail · Time the same search three ways",
      "Run dense, streamed and sparse retrieval in fresh processes on the bundled catalog. Compare the medians at two list sizes.",
      "candidates.html#compare-speed-and-ram", "candidates", "layouts", "xtask"],
  ]);

  function addGroup(topic, recipes) {
    const row = document.createElement("div");
    row.setAttribute("role", "group");
    row.setAttribute("aria-label", topic);
    const heading = document.createElement("span");
    heading.textContent = topic;
    heading.setAttribute("aria-hidden", "true");
    row.append(heading);
    const options = document.createElement("optgroup");
    options.label = topic;
    for (const recipe of recipes) addRecipe(recipe, row, options);
    choices.append(row);
    picker.append(options);
  }
  function addRecipe([label, name, description, href, file, run, verb = "evaluate", args = ""], row, options) {
    const index = buttons.length;
    options.append(new Option(`${label} · ${name.split(" · ")[0]}`, run));
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = label;
    button.setAttribute("aria-pressed", String(index === 0));
    button.addEventListener("click", () => {
      picker.selectedIndex = index;
      for (const other of buttons) other.setAttribute("aria-pressed", String(other === button));
      title.textContent = name;
      link.href = href;
      intent.textContent = description;
      reading.textContent = observations[run];
      const command = "cargo tabrivet";
      if (verb === "describe" || verb === "check") {
        code.textContent = `${command} ${verb} examples/${file} ${args}\n`;
        return;
      }
      if (verb === "notebooks" || verb === "xtask") {
        code.textContent = `cargo ${verb} ${file}\n`;
        return;
      }
      if (verb === "playbook" || verb === "example") {
        code.textContent = verb === "playbook" ? `cargo playbook --only ${file}${args ? ` ${args}` : ""}\n`
          : `cargo run --locked --release --no-default-features --example ${file}\n`;
        return;
      }
      if (verb === "tune") {
        code.textContent = `${command} tune examples/${file} --grid examples/cars/grid.yaml --run runs/${run}\n`;
        return;
      }
      const train = `${command} train examples/${file} --run runs/${run}`;
      if (verb === "resume") {
        code.textContent = `${train} --max-steps 7\n${command} resume runs/${run}\n`;
        return;
      }
      const csv = { recommend: "candidates", calibrate: "calibration", neighbors: "catalog", threshold: "decision" }[verb] || "validation";
      const input = `examples/${file.split("/")[0]}/${csv}.csv`;
      code.textContent = `${train}\n` +
        `${command} ${verb} runs/${run}/best.safetensors ${input}${args ? ` ${args}` : ""}\n`;
    });
    buttons.push(button);
    row.append(button);
  }
})();
