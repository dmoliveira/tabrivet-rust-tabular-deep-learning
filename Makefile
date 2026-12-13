.DEFAULT_GOAL := help
.PHONY: help bootstrap build release test fmt lint check clean

help: ## Show available targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-z-]+:.*## / {printf "  %-14s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

bootstrap: ## Fetch locked Rust dependencies
	cargo fetch --locked

.PHONY: bootstrap-torch torch test-torch
bootstrap-torch: bootstrap ## Install the optional pinned LibTorch runtime
	sh scripts/libtorch.sh

torch: ## Build the optional LibTorch CLI for accelerators and historical benchmarks
	cargo build --release --locked --features torch

test-torch: ## Lint and test the optional LibTorch backend
	cargo clippy --locked --all-targets --features torch -- -D warnings
	cargo test --locked --offline --features torch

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
	cargo test --locked --offline

fmt: ## Format the Rust source
	cargo fmt --all

lint: ## Check formatting and reject Clippy warnings
	cargo fmt --all -- --check
	cargo clippy --locked --all-targets -- -D warnings

check: lint test ## Run the local release checks

clean: ## Remove build outputs while preserving models and data
	cargo clean

.PHONY: bootstrap-proof proof test-mps test-cuda

bootstrap-proof: ## Install the optional verified Lean toolchain in .deps/lean
	sh scripts/lean.sh

proof: ## Compare the Rust batch cursor and worker partitions with Lean proofs
	PATH="$(CURDIR)/.deps/lean/bin:$$PATH" cargo test --locked --offline --lib lean_ -- --ignored

test-mps: ## Test interrupted training on an Apple GPU
	cargo test --locked --offline --features torch --test cli mps_restart -- --ignored

test-cuda: ## Test interrupted training on an NVIDIA GPU
	cargo test --locked --offline --features torch --test cli cuda_restart -- --ignored

.PHONY: demo playbook bike replay compare compare-quick compare-quality test-bench response verify-bench

playbook: ## Fit all offline examples, score validation and export predictions
	cargo run --locked --release --example playbook

demo: build ## Train on the included Iris data and score the held-out rows
	@mkdir -p runs
	@set -e; dest=$$(mktemp -d runs/iris.XXXXXXXX); \
	target/debug/tabrivet train examples/iris/multiclass.toml --quiet --run "$$dest/model"; \
	target/debug/tabrivet evaluate "$$dest/model/best.safetensors" examples/iris/test.csv; \
	target/debug/tabrivet predict "$$dest/model/best.safetensors" examples/iris/test.csv --output "$$dest/predictions.csv"

bike: release ## Download and verify UCI Bike Sharing, then prepare the regression example
	sh scripts/bike.sh

compare-quality: bike ## Reproduce only the validation scores (uv)
	uv run --python 3.12 benchmarks/iris_reference.py
	uv run --python 3.12 benchmarks/bike_reference.py

response: torch
	cargo build --locked --release --features torch --example response
	cargo build --locked --profile inference --no-default-features --example response

test-bench: ## Test benchmark statistics and prediction checks (uv)
	uv run --python 3.12 benchmarks/test_latency.py

verify-bench: ## Verify native and historical comparison records in Rust
	cargo run --locked --no-default-features --example verify

PAIRS ?=
PREVIOUS_RESPONSE ?=
COMPARE_INPUTS = $(if $(PAIRS),--reuse "$(PAIRS)") $(if $(PREVIOUS_RESPONSE),--previous "$(PREVIOUS_RESPONSE)")

compare-quick: $(if $(PAIRS),,bike) response test-bench ## Compare single-row CPU latency with XGBoost, optionally reuse PAIRS=...
	uv run --python 3.12 benchmarks/paired_latency.py --standalone $(COMPARE_INPUTS)

compare: $(if $(PAIRS),,bike) response test-bench ## Compare LibTorch, standalone Rust and XGBoost, optionally reuse PAIRS=...
	uv run --python 3.12 benchmarks/paired_latency.py --standalone --trials 3 --batches 1x20000 32x5000 512x2000 $(COMPARE_INPUTS)

.PHONY: compare-memory
compare-memory: ## Test paired inference in 64 MiB on Linux with PAIRS=... (uv, Docker)
	@test -n "$(PAIRS)" || { echo 'Set PAIRS to the pairs/ folder from make compare.' >&2; exit 2; }
ifeq ($(strip $(LINUX_WORKERS)),)
	@cargo build --locked --profile inference --no-default-features --example response
endif
	@uv run --python 3.12 benchmarks/limited_inference.py "$(PAIRS)" $(if $(LINUX_WORKERS),--prebuilt "$(LINUX_WORKERS)")

ROWS ?= 1000000
THREADS ?= 1
WIDTH ?= 32
replay: release ## Compare continuous and resumed CPU training on ROWS generated examples
	cargo build --locked --release --example scale
	sh benchmarks/replay.sh "$(ROWS)" "$(THREADS)" "$(WIDTH)"

.PHONY: docs audit

docs: ## Build the searchable local manual in book/
	sh scripts/manual.sh

audit: ## Check Cargo.lock against RustSec using cargo-audit
	PATH="$(CURDIR)/.deps/bin:$$PATH" cargo audit
