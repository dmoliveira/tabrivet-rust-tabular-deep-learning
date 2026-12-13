## Change and motivation

Describe the user workflow and expected behavior.

## Verification

Give the commands, OS, backend and observed result. Identify anything untested.

- [ ] I added a regression test or explained why it is unnecessary.
- [ ] I ran `cargo xtask check` and updated the affected docs.
- [ ] I excluded personal data, credentials, models and generated runs.
- [ ] For performance changes, I included the workload, before and after measurements, and quality checks.
- [ ] For model comparisons, I reported XGBoost (`gbtree`) on the same features, splits, seeds and metrics.
- [ ] For inference changes, I compared p50, p95, p99, throughput and memory at identical batch sizes.
