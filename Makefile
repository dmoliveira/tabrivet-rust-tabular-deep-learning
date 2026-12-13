.DEFAULT_GOAL := help
.PHONY: help bootstrap build release test fmt lint check clean

help: ## Show available targets
	@cargo xtask targets

bootstrap: ## Fetch locked Rust dependencies
	cargo fetch --locked

.PHONY: bootstrap-torch torch test-torch
bootstrap-torch: bootstrap ## Install the optional pinned LibTorch runtime
	cargo xtask install-torch

torch: ## Build the optional LibTorch CLI for accelerators and historical benchmarks
	cargo build --release --locked --features torch

test-torch: ## Lint and test the optional LibTorch backend
	cargo xtask test-torch

build: ## Build the development CLI
	cargo build --locked

release: ## Build the optimized native CLI
	cargo build --release --locked

.PHONY: inference test-inference
inference: ## Build a standalone CPU prediction CLI without LibTorch
	cargo build --profile inference --locked --no-default-features

test-inference: ## Lint and test the standalone CPU build without LibTorch
	cargo clippy --locked --no-default-features --all-targets -- -D warnings
	cargo test --locked --no-default-features

test: ## Run offline unit, property and CLI tests
	cargo test --locked --offline --workspace

fmt: ## Format the Rust source
	cargo fmt --all

lint: ## Check formatting and reject Clippy warnings
	cargo fmt --all -- --check
	cargo clippy --locked --workspace --all-targets -- -D warnings

check: ## Run the local release checks
	cargo xtask check

clean: ## Remove build outputs while preserving models and data
	cargo clean

.PHONY: bootstrap-proof proof test-mps test-cuda

bootstrap-proof: ## Install the optional verified Lean toolchain in .deps/lean
	cargo xtask install-lean

proof: ## Check batch cursors, worker partitions, ranking and calibration indices with Lean
	cargo xtask proof

test-mps: ## Test interrupted training on an Apple GPU
	cargo test --locked --offline --features torch --test cli mps_restart -- --ignored

test-cuda: ## Test interrupted training on an NVIDIA GPU
	cargo test --locked --offline --features torch --test cli cuda_restart -- --ignored

.PHONY: demo playbook bike replay compare compare-quick compare-quality test-bench response verify-bench

playbook: ## Fit all offline examples, score validation and export predictions
	cargo run --locked --release --example playbook

demo: ## Train on the included Iris data and score the held-out rows
	cargo xtask demo

bike: ## Download and verify UCI Bike Sharing, then prepare the regression example
	cargo xtask bike

XGBOOST ?=
PAIRS ?=
PREVIOUS_RESPONSE ?=
COMPARE_INPUTS = $(if $(XGBOOST),--xgboost "$(XGBOOST)") $(if $(PAIRS),--reuse "$(PAIRS)") $(if $(PREVIOUS_RESPONSE),--previous "$(PREVIOUS_RESPONSE)")

compare-quality: ## Fit and score validation models, optionally with XGBOOST=...
	cargo xtask compare --quality-only $(if $(XGBOOST),--xgboost "$(XGBOOST)")

response: ## Build the native response workers
	cargo build --locked --release --example response
	cargo build --locked --profile inference --no-default-features --example response

test-bench: ## Check benchmark statistics and prediction tolerances
	cargo test --locked -p xtask compare::

verify-bench: ## Verify native and historical comparison records in Rust
	cargo xtask verify

compare-quick: ## Time single rows; provide XGBOOST=... for live tree timings
	cargo xtask compare $(COMPARE_INPUTS)

compare: ## Time three batch sizes; provide XGBOOST=... for live tree timings
	cargo xtask compare --trials 3 --batches 1x20000 32x5000 512x2000 $(COMPARE_INPUTS)

.PHONY: compare-memory
compare-memory: ## Limit Bike prediction to 64 MiB using a delegated Linux CGROUP=...
	cargo xtask compare --task regression --batches 512x2000 --cgroup "$(CGROUP)" $(COMPARE_INPUTS)

ROWS ?= 1000000
THREADS ?= 1
WIDTH ?= 32
replay: ## Compare continuous and resumed CPU training on ROWS generated examples
	cargo xtask replay --rows "$(ROWS)" --threads "$(THREADS)" --width "$(WIDTH)"

.PHONY: docs audit

docs: ## Build the searchable local manual in book/
	cargo xtask docs

audit: ## Check Cargo.lock against RustSec using cargo-audit
	cargo xtask audit
