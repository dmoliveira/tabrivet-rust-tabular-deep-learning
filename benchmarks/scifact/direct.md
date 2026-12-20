# SciFact · direct input follow-up

The [frozen benchmark](README.md) used a codebook for all words because
18 documents exceeded the default document limit. Test the opt-in 16 KiB
catalog limit with the **original words** and the same BM25 settings and
queries. Keep the default query limit. No extra vocabulary, truncation or
changes to evaluation. Verify all top 100 IDs and score bits against the
same independent scan, now accumulating in original lexical order.
Changing the addition order can change floating-point ties: report both
scores. Treat time and process peak RSS as descriptive single collections.

```sh
cargo build --release --locked --example scifact_direct
python3 benchmarks/scifact/direct.py target/release/examples/scifact_direct
```

Use `--atlas` to locate Bench Atlas and `--data` to point at a separate
data root. The script writes only aggregate results in `runs/`. See the
[SciFact dataset](https://allenai.org/data/scifact) and the
[BEIR benchmark](https://github.com/beir-cellar/beir) for attribution.
