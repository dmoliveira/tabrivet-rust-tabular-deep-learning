.DEFAULT_GOAL := help
.PHONY: help bootstrap build release test fmt lint check clean

help: ## Show available targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-z-]+:.*## / {printf "  %-14s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

bootstrap: ## Install pinned LibTorch locally and fetch locked Rust dependencies
	sh scripts/libtorch.sh
	cargo fetch --locked

build: ## Build the development CLI
	cargo build --locked

release: ## Build the optimized native CLI
	cargo build --release --locked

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

proof: ## Check Lean proofs and compare the Rust batch cursor with Lean
	PATH="$(CURDIR)/.deps/lean/bin:$$PATH" cargo test --locked --offline --lib lean_cursor_spec_matches_rust -- --ignored

test-mps: ## Test interrupted training on an Apple GPU
	cargo test --locked --offline --test cli mps_restart -- --ignored

test-cuda: ## Test interrupted training on an NVIDIA GPU
	cargo test --locked --offline --test cli cuda_restart -- --ignored

.PHONY: demo bike replay compare

demo: build ## Train on the included Iris data and score the held-out rows
	@mkdir -p runs
	@set -e; dest=$$(mktemp -d runs/iris.XXXXXXXX); \
	target/debug/tabrivet train examples/iris/multiclass.toml --quiet --run "$$dest/model"; \
	target/debug/tabrivet evaluate "$$dest/model/best.safetensors" examples/iris/test.csv; \
	target/debug/tabrivet predict "$$dest/model/best.safetensors" examples/iris/test.csv --output "$$dest/predictions.csv"

bike: release ## Download and verify UCI Bike Sharing, then prepare the regression example
	sh scripts/bike.sh

compare: bike ## Compare validation scores against XGBoost trees on Iris and Bike Sharing (uv)
	uv run --python 3.12 benchmarks/iris_reference.py
	uv run --python 3.12 benchmarks/bike_reference.py

ROWS ?= 1000000
replay: release ## Compare continuous and resumed CPU training on ROWS generated examples
	cargo build --locked --release --example scale
	sh benchmarks/replay.sh "$(ROWS)"

.PHONY: docs audit

docs: ## Build the searchable local manual in book/
	sh scripts/manual.sh

audit: ## Check Cargo.lock against RustSec using cargo-audit
	PATH="$(CURDIR)/.deps/bin:$$PATH" cargo audit
