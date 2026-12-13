# Security and trust boundaries

This alpha is for local experiments with trusted files. It has no supported
production release or public vulnerability reporting channel yet. Before
publication, the maintainer should enable private vulnerability reporting
and confirm a contact. Until then, report sensitive findings directly to
the project owner through a known private channel. Keep customer records,
secrets, model weights and sensitive details out of public reports.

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
- Use pinned native dependencies. Run `make audit` for Cargo dependencies.
  Review LibTorch, platform libraries, drivers and optional benchmark tools
  separately. See the [release checks](docs/contributing.md#dependency-and-release-checks).

A useful private report names the build, operating system and affected
command, describes the impact and includes a minimal synthetic example
when safe to share.
