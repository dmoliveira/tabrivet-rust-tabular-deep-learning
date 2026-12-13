# Contribute and test

Start with one small change that improves a user workflow. Include a
reproduction, expected behavior and a regression test. Keep commits focused
on a single change. A reader should be able to review or revert a change
without touching unrelated parts of the library.

## Work locally

```sh
make bootstrap
make check
make demo
make playbook
make docs
```

Use `make fmt` to format Rust. `make check` runs formatting checks, Clippy,
unit tests, properties and process-level CLI tests. After fetching dependencies,
`make test` works offline. For optional LibTorch run `make bootstrap-torch`
and `make test-torch`. Use `make test-mps` or `make test-cuda` on
matching hardware. Do not count skipped device tests as passes.
Use `make test-inference` for the CPU build without LibTorch.
`cargo test --locked -p xtask compare::` checks the comparison calculations.

| Test | Failure it should catch |
| --- | --- |
| CSV and schema fixtures | Target leakage, malformed inputs, unexpected column order, NaN or infinity |
| Generated batch cases | Duplicate or omitted rows, wrong shuffled order after seek, dropped tails |
| PyTorch reference | AdamW update or moment drift |
| Artifact mutation | Unexpected shapes, damaged bytes, truncated files or a partial write |
| Separate CLI processes | Divergent state after 7 + 13 updates, forced termination, corrupt log tails, incompatible data or competing writers |
| Fine-tuning | Accidentally replacing fitted statistics or inheriting training history |
| Classifier reports | Label order, missing classes, tied scores and differences between sorted files and in-memory results |
| Ranking and recommendations | Split queries, lost rows at group boundaries, unstable ties or changing books after reload |
| Rust trainer | Incorrect residual gradients, shard scaling or AdamW moments |
| Independent inference fixture | A different transform, layer order, score or checksum check across builds |
| Scale and timing runs | Memory that grows with row count or expensive replay |

For a new model or metric, compare a simple reference and include a numerical
tolerance with a reason. Use regression or classification holdouts only after
model selection. Keep large benchmark data, user data and checkpoints out of
pull requests.

For a model or inference comparison, always include XGBoost decision trees
on identical inputs. Start with `cargo xtask compare --xgboost PATH` for
single rows. See the [full comparison](latency.md#run-a-local-comparison).
Report p50, p95, p99, throughput, memory and quality together. For
performance changes, compare with a saved earlier worker as described
in `benchmarks/README.md`. Include slowdowns and run-to-run variation.

## What Lean checks

For the optional proof check, install [Lean](https://lean-lang.org/install/)
with the version from `proofs/lean-toolchain` or run `make bootstrap-proof`
on Apple Silicon or x86-64 Linux. The latter downloads a verified toolchain
into `.deps/lean`. Allow about 4 GB of free space during installation.
Run `cargo xtask proof` or `make proof`. No mathlib download is needed.
`proofs/Batch.lean` states five theorems about natural-number indices.

1. A positive batch advances within a nonempty remainder.
2. A short tail contributes exactly the remaining number of rows.
3. The next range and its remainder partition the unconsumed interval.
4. Taking two consecutive budgets selects the same boundary as their sum.
5. Resetting the local offset at a block boundary preserves the global count.

The test executes the Lean specification and compares 2,256 cases with the
production Rust cursor, including starting positions above 2³².
`proofs/Workers.lean` proves ordered boundaries, balance, full coverage and
non-overlap for worker ranges. Another test compares 3,717 ranges with Rust,
including empty shards and a 65,536-row batch. `proofs/Pairs.lean` proves
that a valid pair offset selects one higher and one lower grade in the
sorted query, and that distinct offsets cannot select the same pair.
Rust checks 675 examples, including the first and last pairs in a
65,536-row query. `proofs/Calibration.lean` proves that the corrected
split-conformal rank rounds up minimally and either gives an in-bounds
index or rejects an impossible finite cutoff. Rust checks 10,395 inputs
through `u64::MAX`. `proofs/Curve.lean` proves the binary ROC tie credit
and that the accumulated numerator fits in `u128` for up to `u64::MAX`
rows. Rust compares 512 groups, including counts above 2³². These proofs
cover a mathematical model. Rust integer bounds, CSV parsing, operating
system I/O, native tensor kernels and optimizer behavior have separate tests.
Do not describe the whole program as formally verified.

## Dependency and release checks

- Keep the application lockfile. Install cargo-audit locally with
  `cargo install --locked --root .deps cargo-audit`, then run `make audit`
  to check [RustSec](https://rustsec.org/). Audit the native runtime and its
  notices separately. Review third-party workflow changes at pinned commits.
- Before adding binary downloads, record the official source, architecture
  and SHA-256. Test a fresh installation without a Python environment.
- Publish supported-platform badges only after a real passing run. Include
  known failures, benchmark scripts, CPU or GPU model, memory, batch size
  and all seeds. Keep release artifacts and experimental files distinct.
- [Report security issues privately](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/security/advisories/new).
  Avoid posting user data, credentials or raw training logs.

## Build the manual

`cargo xtask docs` (or `make docs`) builds HTML in `book/` and checks
local assets, page links and fragments. The Rust command fetches a pinned
[mdBook](https://rust-lang.github.io/mdBook/) executable and verifies its
digest on supported systems. To use a local version, set `MDBOOK` to the
binary path. Open `book/index.html` or serve the folder with a local static
server. When adding a chapter, list it in `docs/SUMMARY.md` and give it
a distinct title and plain-text description in `design/metadata.tsv`.
Use one tab between fields.

The Pages workflow runs manually. It requires an explicitly published
repository and Pages configured for GitHub Actions. The build receives
`PAGES_BASE_URL` from GitHub. It then generates a sitemap, canonical
links and social preview tags. Local builds omit deployment URLs.
