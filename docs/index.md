<section class="tr-hero" aria-labelledby="tr-title">
<div>
<span class="tr-label">TabRivet / Field guide</span>
<h1 id="tr-title">Tabular ML<br>in Rust<span>.</span></h1>
<p>Train on mixed CSV data, compare models and ship one file. Resume from the next batch, even mid-epoch.</p>
<div class="tr-actions">
<a class="tr-cta" href="quickstart.html">First classifier <span aria-hidden="true">→</span></a>
<a class="tr-secondary" href="notebooks.html">Rust notebooks</a>
</div>
</div>
<img src="assets/pipeline.svg" width="330" height="250" alt="Three rows of data flow through a network to three ranked scores.">
</section>

<nav class="tr-facts" aria-label="Explore the playbook">
<a href="notebooks.html"><b>08</b> Rust notebooks</a>
<a href="recipes.html"><b>11</b> Datasets</a>
<a href="recipes.html#try-every-task"><b>15</b> Offline recipes</a>
<a href="languages.html"><b>13</b> Languages</a>
</nav>

## Pick an experiment

<div class="tr-lab" data-lab>
<div class="tr-choices" role="group" aria-label="Choose a task"></div>
<div class="tr-caption"><strong data-title>Iris · Classify a flower</strong><a data-link href="quickstart.html">Walkthrough →</a></div>
<p data-intent aria-live="polite">Estimate three species probabilities from four measurements. Check log loss on 30 validation rows.</p>
<div class="tr-shell"><span>Terminal</span><a href="install.html">Set up Rust →</a></div>

```sh
cargo tabrivet train examples/iris/multiclass.toml --run runs/iris
cargo tabrivet evaluate runs/iris/best.safetensors examples/iris/validation.csv
```

<div class="tr-observation"><strong>Look for</strong><span data-reading>29 of 30 validation flowers classified correctly.</span></div>
</div>

Run from the [checkout](install.md) with Rust 1.90 or newer. Use a new
output folder for each fit. The results here are examples from the
native CPU build. Run `cargo playbook` to try every [dataset recipe](recipes.md).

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

## Read the evidence

- **Quality.** [Compare model families](evaluation.md) on chronological splits.
- **Speed.** Change the task and batch size in the [CPU benchmarks](latency.md).
- **Recovery.** [Replay 100 million rows](scale.md) and compare model digests.
- **Limits.** Check [coverage and gaps](plan.md#coverage-and-gaps) before planning a project.
