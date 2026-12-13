// Progressive enhancement: the first recipe and chapter links also work offline
// without JavaScript. The commands are plain text for mdBook's copy button.
(() => {
  const lab = document.querySelector("[data-lab]");
  if (!lab || location.pathname.endsWith("/print.html")) return;
  const choices = lab.querySelector(".tr-choices");
  const code = lab.querySelector("pre code");
  const title = lab.querySelector("[data-title]");
  const intent = lab.querySelector("[data-intent]");
  const link = lab.querySelector("[data-link]");
  const recipes = [
    ["Classify", title.textContent, intent.textContent, "quickstart.html", "iris/multiclass.toml", "iris"],
    ["Predict", "Auto MPG · Estimate fuel economy",
      "Predict miles per gallon from measurements and origin. Read RMSE in miles per gallon.",
      "recipes.html#predict-a-number", "mpg/regression.yaml", "economy"],
    ["Quantiles", "Auto MPG · Estimate a percentile",
      "Fit the 90th percentile. Check how many validation cars fall at or below the estimate.",
      "recipes.html#estimate-a-percentile", "mpg/quantile.yaml", "upper"],
    ["Rank", "Car Evaluation · Order search results",
      "Learn from cars in the same query. Save the top three options per query in ranked.csv.",
      "ranking.html", "cars/ranking.yaml", "search", "rank", "--item option --top-k 3 -o runs/search/ranked.csv"],
    ["Recommend", "Bookshelf · Pick two titles per reader",
      "Learn preferences from past visits. Score nine new candidates and write six recommendations.",
      "ranking.html#recommend-books", "shelf/recommend.yaml", "books", "recommend",
      "--group reader --item title --top-k 2 -o runs/books/books.csv"],
    ["Embed", "Wine · Turn rows into vectors",
      "Train on 13 chemical measurements. Export a 16-dimensional embedding per validation row.",
      "embeddings.html", "wine/classifier.yaml", "wine", "embed", "-o runs/wine/vectors.csv"],
  ];
  for (const [label, name, description, href, file, run, verb = "evaluate", args = ""] of recipes) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = label;
    button.setAttribute("aria-pressed", String(!choices.childElementCount));
    button.addEventListener("click", () => {
      for (const other of choices.children) other.setAttribute("aria-pressed", String(other === button));
      title.textContent = name;
      link.href = href;
      intent.textContent = description;
      const csv = verb === "recommend" ? "candidates" : "validation";
      const input = `examples/${file.split("/")[0]}/${csv}.csv`;
      const command = "cargo run --locked --release --";
      code.textContent = `${command} train examples/${file} --run runs/${run}\n` +
        `${command} ${verb} runs/${run}/best.safetensors ${input}${args ? ` ${args}` : ""}\n`;
    });
    choices.append(button);
  }
})();
