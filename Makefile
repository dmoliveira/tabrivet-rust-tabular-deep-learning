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

.PHONY: proof test-mps test-cuda

proof: ## Check Lean proofs and compare the Rust batch cursor with Lean
	cargo test --locked --offline --lib lean_cursor_spec_matches_rust -- --ignored

test-mps: ## Test interrupted training on an Apple GPU
	cargo test --locked --offline --test cli mps_restart -- --ignored

test-cuda: ## Test interrupted training on an NVIDIA GPU
	cargo test --locked --offline --test cli cuda_restart -- --ignored
