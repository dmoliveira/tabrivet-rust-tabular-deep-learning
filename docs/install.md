# Install the native Rust CLI

Install [Rust](https://rustup.rs/) 1.90 or later, Cargo and the standard
linker for your platform. The default CPU trainer and predictor use Rust.
Use `cargo xtask --help` for the Rust tools that build the manual, prepare
data and run recovery checks.

Clone the source into a directory named `tabrivet` to follow the paths
used in the examples.

```sh
git clone https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning.git tabrivet
cd tabrivet
cargo tabrivet doctor --device cpu
```

Look for `"engine": "rust"` and `"gradient_check": "passed"`. The first
build downloads dependencies. Later commands can use `cargo --offline`.
In this checkout `cargo tabrivet` builds and runs the locked release CLI.
For any example starting with `tabrivet`, use `cargo tabrivet` instead or
install the command in Cargo’s binary directory:

```sh
cargo install --locked --path .
tabrivet --help
```

On Windows, use the MSVC Rust toolchain with the Visual Studio linker. Continue with
the [first classifier](quickstart.md) or [all examples](recipes.md).

## Optional LibTorch on Apple Silicon and x86-64 Linux

Use this backend for Apple MPS, compatible CUDA installations or to rerun
the historical comparisons. It pairs [tch 0.27.0](https://crates.io/crates/tch/0.27.0)
with [LibTorch 2.15.0](https://docs.pytorch.org/cppdocs/installing.html).
Allow several GB and install a C++20 toolchain. On macOS use Xcode Command Line Tools.

```sh
cargo xtask install-torch
cargo build --release --locked --features torch
target/release/tabrivet doctor
```

The bootstrap downloads the standalone LibTorch archive from PyTorch and
checks its SHA-256 before extraction into `.deps/libtorch`. Cargo fetches
the versions in `Cargo.lock`. If you already have the matching archive, set
`LIBTORCH_ARCHIVE` to its absolute path before running bootstrap. Keep
`.deps/libtorch` next to the checkout. The executable needs the shared
libraries at runtime. Both backends share `target/release/tabrivet`.
Run `cargo build --release --locked` to return to the Rust backend.

Run `cargo xtask test-torch` to lint and test the optional backend.
Training and resume set LibTorch's thread count for the whole process.
The test runner runs one case at a time so another fit cannot change
that setting mid-test. Each case keeps its own compute thread budget.
To repeat the weighted offset check on its own:

```sh
cargo test --locked --features torch --test offsets -- --test-threads=1
```

## Standalone CPU prediction

If you only serve models, remove training dependencies:

```sh
cargo build --locked --no-default-features --profile inference
target/inference/tabrivet inspect runs/flowers/best.safetensors
target/inference/tabrivet evaluate runs/flowers/best.safetensors examples/iris/validation.csv
```

The separate output directory keeps your training CLI intact. Use the same
model, feature names and CSV format in all builds. The standalone CLI
offers `init`, `check`, `describe`, `baseline`, `group-folds`, `inspect`, `predict`, `evaluate`,
[`classify-neighbors`](classification.md#ask-three-neighbors-for-a-second-opinion),
`calibrate`, [`temperature`](classification.md#adjust-the-probabilities), `threshold`,
`importance`, `transform`, `embed`, `neighbors`,
[`neighbors-batch` and `related`](embeddings.md#search-a-csv-of-queries),
`benchmark`, `rank`, `recommend`, `fit-history` and `predict-history`.
For [saved text models](bundles.md#check-the-class-order), use `text inspect`,
`text predict`, `text evaluate`, `text embed` and `text explain`.
For a catalog without labels, use [`text search`](story-search.md).
To reuse it, run [`text index`, `text inspect-index` and `text query`](story-search.md#save-the-index-for-later).
It accepts CPU and resolves `auto` to CPU.

For a Rust application, set
`tabrivet = { path = "../tabrivet", default-features = false }` in your
dependencies. The standalone [prediction API](predict.md#use-the-rust-api)
can share one immutable predictor between threads. Run `cargo test --locked --no-default-features`
to test this build. See [CPU latency and memory](latency.md) before
choosing a build for larger batches.

## Windows x64

The default build above is enough for CPU training. The earlier LibTorch
CLI and standalone predictor passed [Windows Server 2025
tests](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/actions/runs/49088728421/job/151000140232) with Rust 1.100.1. The standalone build
also passed a cross-target `cargo check` for `x86_64-pc-windows-msvc` on Rust 1.90.
For the optional LibTorch CLI, use PowerShell, a Rust
MSVC toolchain and the Visual Studio C++ build tools. The Rust installer verifies
the Windows CPU archive. Cargo sets `LIBTORCH` from `.cargo/config.toml`.
Add the runtime DLLs to the current shell's PATH. Keep the build in release mode to
avoid [debug and release ABI mismatches](https://github.com/LaurentMazare/tch-rs#windows-specific-notes).

```powershell
cargo xtask install-torch
$env:Path = "$PWD\.deps\libtorch\lib;$env:Path"
cargo --config scripts/windows.toml build --release --locked --features torch
cargo --config scripts/windows.toml test --release --locked --features torch -- --test-threads=1
.\target\release\tabrivet.exe doctor --device cpu
```

After installation, `cargo xtask test-torch` runs these Windows tests and
the CPU check. It runs one test case at a time because training sets the
LibTorch thread count for the whole process. Individual tests can still
exercise several compute threads.

The Windows installer prepares a local copy of the locked `torch-sys`
0.27.0 crate in `.deps/` and checks the two C++ source hashes. MSVC
interprets lines starting with `module` as C++20 module declarations.
The installer qualifies the global return type as `::module` in five
declarations and their definitions. The Cargo registry stays unchanged.
Use `--config scripts/windows.toml` to select this copy for full builds.
The standalone predictor needs neither the installer nor the override.

## Select a device

Training defaults to CPU and one compute thread. `doctor` defaults to
`auto` and tests gradients on the selected backend.
Use `--device` on train, resume, evaluate or predict to override the choice.
The JSON output reports the selected training backend.

| Backend | Behavior | Verification |
| --- | --- | --- |
| `cpu` | Baseline. Useful on small tables and low-memory machines. | [Linux x86-64, Apple Silicon and Windows x64](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/actions/workflows/ci.yml) |
| `mps` | PyTorch Metal backend for supported Apple Silicon systems | Gradient and training recovery tests on one Mac |
| `cuda` | First visible NVIDIA GPU | Requires a CUDA-enabled LibTorch build. Hardware tests pending. |
| `auto` | Rust uses CPU. LibTorch prefers CUDA, then MPS, then CPU. | Explicit unsupported device requests fail. |

For CUDA or an existing installation, set `LIBTORCH` to the absolute directory
containing `include/`, `lib/` and the correct build version. Use the matching
[PyTorch distribution](https://pytorch.org/get-started/locally/) and rebuild
in a clean target directory. Run `cargo build --locked --release --features torch`
instead of downloading the CPU archive. Check the selected device before a
large job. Availability alone does not certify every operation.

## Troubleshooting

- If linking fails, check `LIBTORCH`, the CPU architecture and the runtime
  version. Avoid bypassing the binding's version check.
- If libraries cannot be found after moving the checkout, rebuild there or
  supply the appropriate shared-library path. On Windows add the DLL directory
  to PATH in each new shell.
- For a smaller batch or fewer hidden units, edit the training config.
  `cargo clean` removes Cargo output and preserves runs and downloaded data.
