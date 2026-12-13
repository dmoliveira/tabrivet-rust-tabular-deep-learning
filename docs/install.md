# Install the native Rust CLI

This alpha builds from source. For training, use a Rust toolchain with
Cargo, a C++20 compiler and a linker. For a smaller deployment, build the
[standalone CPU predictor](#standalone-cpu-prediction). The declared Rust
minimum is 1.90. We tested 1.90.0 and 1.100.1 on macOS.
The build pairs [tch 0.27.0](https://crates.io/crates/tch/0.27.0) with
[LibTorch 2.15.0](https://docs.pytorch.org/cppdocs/installing.html). The
native runtime is much larger than the CLI. Allow several GB for a source
build, including Cargo's cache.

Clone the source into a directory named `tabrivet` to follow the paths
used in the examples.

```sh
git clone https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning.git tabrivet
cd tabrivet
```

## Apple Silicon and x86-64 Linux

Use Xcode Command Line Tools on macOS. On Linux use a modern glibc distribution
with a C++ toolchain. Make, curl, unzip and either shasum or sha256sum must
be available. Run the following from the repository root.

```sh
make bootstrap
make release
target/release/tabrivet doctor
```

The bootstrap downloads the standalone LibTorch archive from PyTorch and
checks its SHA-256 before extraction into `.deps/libtorch`. Cargo fetches
the versions in `Cargo.lock`. If you already have the matching archive, set
`LIBTORCH_ARCHIVE` to its absolute path before running bootstrap. Keep
`.deps/libtorch` next to the checkout. The executable needs the shared
libraries at runtime.

For a shell shortcut in this terminal, add the release directory to PATH.

```sh
export PATH="$PWD/target/release:$PATH"
tabrivet doctor --device cpu
```

## Standalone CPU prediction

If you have a trained model, you can build a prediction CLI with Cargo and
the normal Rust platform linker. This build skips LibTorch and its download.

```sh
make inference
target/inference/tabrivet inspect runs/flowers/best.safetensors
target/inference/tabrivet evaluate runs/flowers/best.safetensors examples/iris/validation.csv
```

The equivalent Cargo command is
`cargo build --locked --no-default-features --profile inference`. The
separate output directory keeps your training CLI intact. Use the same
model, feature names and CSV format in both builds. The standalone CLI
offers `init`, `check`, `inspect`, `predict` and `evaluate`. It accepts CPU
and resolves `auto` to CPU. Training, gradient checks and accelerator
support require the default `torch` feature.

For a Rust application, set
`tabrivet = { path = "../tabrivet", default-features = false }` in your
dependencies. The standalone [prediction API](predict.md#use-the-rust-api)
can share one immutable predictor between threads. Run `make test-inference`
to test this build. See [CPU latency and memory](latency.md) before
choosing a build for larger batches.

## Windows x64

The full CLI and standalone predictor passed [Windows Server 2025
tests](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/actions/runs/49088728421/job/151000140232) with Rust 1.100.1. The standalone build
also passed a cross-target `cargo check` for `x86_64-pc-windows-msvc` on Rust 1.90.
For the full CLI, use PowerShell, a Rust
MSVC toolchain and the Visual Studio C++ build tools. The installer verifies
the Windows CPU archive, sets `LIBTORCH` and adds the runtime DLLs to the
current shell's PATH. Keep the distribution and build in release mode to
avoid [debug and release ABI mismatches](https://github.com/LaurentMazare/tch-rs#windows-specific-notes).

```powershell
.\scripts\libtorch.ps1
cargo --config scripts/windows.toml build --release --locked
cargo --config scripts/windows.toml test --release --locked
.\target\release\tabrivet.exe doctor --device cpu
```

The Windows installer prepares a local copy of the locked `torch-sys`
0.27.0 crate in `.deps/` and checks the two C++ source hashes. MSVC
interprets lines starting with `module` as C++20 module declarations.
The installer qualifies the global return type as `::module` in five
declarations and their definitions. The Cargo registry stays unchanged.
Use `--config scripts/windows.toml` to select this copy for full builds.
The standalone predictor needs neither the script nor the override.

## Select a device

Training defaults to CPU and one compute thread. `doctor` defaults to
`auto` and tests matrix multiplication and gradients on its chosen backend.
Use `--device` on train, resume, evaluate or predict to override the choice.
The JSON output reports the selected training backend.

| Backend | Behavior | Verification |
| --- | --- | --- |
| `cpu` | Baseline. Useful on small tables and low-memory machines. | [Linux x86-64, Apple Silicon and Windows x64](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/actions/workflows/ci.yml) |
| `mps` | PyTorch Metal backend for supported Apple Silicon systems | Gradient and training recovery tests on one Mac |
| `cuda` | First visible NVIDIA GPU | Requires a CUDA-enabled LibTorch build. Hardware tests pending. |
| `auto` | Prefer CUDA, then MPS, then CPU | Explicit unsupported device requests fail. |

For CUDA or an existing installation, set `LIBTORCH` to the absolute directory
containing `include/`, `lib/` and the correct build version. Use the matching
[PyTorch distribution](https://pytorch.org/get-started/locally/) and rebuild
in a clean target directory. Run `cargo fetch --locked` and `make release`
instead of downloading the CPU archive. Check the selected device before a
large job. Availability alone does not certify every operation.

## Troubleshooting

- If linking fails, check `LIBTORCH`, the CPU architecture and the runtime
  version. Avoid bypassing the binding's version check.
- If libraries cannot be found after moving the checkout, rebuild there or
  supply the appropriate shared-library path. On Windows run the installer
  in the shell where you run the executable.
- For a smaller batch or fewer hidden units, edit the training config.
  `make clean` removes Cargo output and preserves runs and downloaded data.
