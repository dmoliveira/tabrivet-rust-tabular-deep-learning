<section class="tr-hero" aria-labelledby="tr-title">
<div>
<span class="tr-label">TabRivet &nbsp; / &nbsp; Rust playbook</span>
<h1 id="tr-title">From CSV to a<br> trained model<span>.</span></h1>
<p>Train a tabular neural network in Rust. Pause mid-epoch, resume, then load one file in your app.</p>
<a class="tr-cta" href="quickstart.html">First classifier <span aria-hidden="true">→</span></a>
<a class="tr-secondary" href="predict.html#use-the-rust-api">Rust API</a>
</div>
<img src="assets/pipeline.svg" width="330" height="250" alt="Three rows of data flow through a network to three ranked scores.">
</section>

<div class="tr-facts">
<span>Native CPU</span><span>YAML &amp; TOML</span><span>11 offline recipes</span><a href="languages.html">11 languages</a>
</div>

## What do you want to do?

<div class="tr-lab" data-lab>
<div class="tr-choices" role="group" aria-label="Choose a task"></div>
<div class="tr-caption"><strong data-title>Iris · Classify a flower</strong><a data-link href="quickstart.html">Walkthrough →</a></div>
<p data-intent aria-live="polite">Estimate three species probabilities from four measurements. Check log loss on 30 validation rows.</p>

```sh
cargo run --locked --release -- train examples/iris/multiclass.toml --run runs/iris
cargo run --locked --release -- evaluate runs/iris/best.safetensors examples/iris/validation.csv
```

</div>

Run from the [source checkout](install.md) with Rust 1.90 or later.
Choose a fresh run directory for each experiment. To try all eleven recipes:

```sh
cargo run --locked --release --example playbook
```

## Follow the workflow

<div class="routes">

[**01 &nbsp; Prepare**<span>Choose the target, split the rows and check your YAML.</span>](config.md)
[**02 &nbsp; Train**<span>Set a budget, pause safely and select an epoch.</span>](training.md)
[**03 &nbsp; Calibrate**<span>Set a coverage target and check it on fresh data.</span>](calibration.md)
[**04 &nbsp; Deploy**<span>Export predictions or load the model in Rust.</span>](predict.md)

</div>

New to tabular models? Start with [key concepts](concepts.md). For larger
jobs, [measure time and memory](scale.md). To compare model families, read
the [quality results](evaluation.md) and [interactive CPU benchmarks](latency.md).
