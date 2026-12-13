# Security and trust boundaries

This alpha is for local experiments with trusted files. There is no supported
production release yet. [Report a vulnerability privately on GitHub](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/security/advisories/new).
Keep customer records, secrets, model weights and sensitive details out
of public issues and pull requests.

## Run the CLI

- Use a private, local directory. Training configs can read local paths and
  a run records absolute paths, data fingerprints and fitted statistics.
  Keep input files immutable during training and restrict who can edit runs.
- Verify the source of configs and model files. The content digest detects
  corruption. An author who controls the file can replace that digest.
  See [model loading](docs/predict.md#loading-safely).
- Keep applications that accept arbitrary uploads separate from this
  process. The CLI has no authentication or network isolation. Resource
  estimates do not replace operating-system limits.
- Use pinned native dependencies. Run `cargo xtask audit` for Cargo dependencies.
  Review LibTorch, platform libraries, drivers and optional benchmark tools
  separately. See the [release checks](docs/contributing.md#dependency-and-release-checks).

A useful private report names the build, operating system and affected
command, describes the impact and includes a minimal synthetic example
when safe to share.
