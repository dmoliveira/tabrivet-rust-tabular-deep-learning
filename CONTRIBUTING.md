# Contributing to TabRivet

Start with the [manual](docs/index.md), [module map](docs/architecture.md)
and [development plan](docs/plan.md). This repository contains the source
for the public alpha. The project license still needs a decision.

## Make a change

1. Run `cargo fetch --locked`, `cargo xtask check` and `cargo xtask guide` from the checkout.
   The last command runs the shared `cargo tabrivet` examples in `design/start.txt`
   against the bundled CSVs and checks their output in a fresh run directory.
2. Reproduce the issue on a small, shareable dataset. Start with a failing
   test or an example of the intended user experience.
3. Keep one concern per commit. Use a short subject such as
   `fix: reject a changed validation split on resume`.
4. Run `cargo fmt --all` and `cargo xtask check`. Update the relevant chapter and run
   `cargo xtask docs`. For changes to the Lean specifications, also run `cargo xtask proof`.
5. Describe the environment, tests you ran and remaining limitations. Include
   timings and memory for performance claims. Use a fixed seed and identical
   data and device settings when comparing implementations.
6. For model comparisons, pair TabRivet with XGBoost decision trees. Include
   quality, p50, p95, p99, throughput and memory from the [comparison
   protocol](benchmarks/README.md).

## Useful starting points

- Improve an error message and add a CLI regression case in `tests/cli.rs`.
- Reproduce a documented example on another supported architecture.
- Add a metric with a hand-calculated fixture, a streamed reduction and
  a definition of the behavior on missing or constant values.

Keep private datasets, generated runs, model files and credentials out of
Git. Report sensitive issues following [SECURITY.md](SECURITY.md). For setup
and optional hardware checks, see [Contribute and test](docs/contributing.md).
