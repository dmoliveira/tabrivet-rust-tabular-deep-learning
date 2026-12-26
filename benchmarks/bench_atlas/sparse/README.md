# Sparse text · compare readers and training budgets

[Results](scores.md) · [Per-fit measurements](results.json) · [Protocol](protocol.md)

The [protocol](protocol.md) fixes the IMDb and 20 Newsgroups partitions,
three seeds, fit order, and separate decisions for memory and quality. Only
training uses the reader being tested. The serving worker reloads each
selected checkpoint and scores the same encoded rows.

The direct reader reproduced all six original 16-epoch fits and met the
memory and time rule on both corpora. Bench Atlas uses it
to fit these two splits. Training up to 64 epochs reduced the primary test
score on every seed, so the benchmark still fits for 16.

Run `python3 -B benchmarks/bench_atlas/sparse/summary.py` to verify the
saved measurements and report without loading the datasets.

## Repeat the study

Use the [pinned environment](../README.md#rebuild-the-workers) and the
retained, noncompact IMDb (`imdb`) and 20 Newsgroups (`news`) folders from
the [original study](../README.md#run-and-inspect), including their encoded
inputs, subset masks, and original predictions. Set `STUDY` to their
parent directory and use a new private output directory.

```sh
cargo build --locked --release --example atlas_native
"$PY" -B benchmarks/bench_atlas/sparse/replay.py \
  --study "$STUDY" --worker target/release/examples/atlas_native \
  --collect runs/sparse-text-pairs
"$PY" -B benchmarks/bench_atlas/sparse/summary.py \
  --input runs/sparse-text-pairs/results.json
```

The 64-epoch arm uses validation log loss to select the saved model. Its
test results are evidence on these known holdouts, where all six shorter
fits reached the epoch cap with declining validation loss.
