# Can the ranking scorer reuse a checked query ID?

16 December 2026 (Sydney). Plan before changing `RankingScores::push`
at `c5a3783`. Most candidate rows repeat the same query. A byte-for-byte
match against a **nonempty**, previously accepted, trimmed key already
establishes the ID length, character and ordering rules. Test skipping
just those checks on a match. Still check the grade and score on every
row. Keep the same handling of padded keys and commit a new ID only
after the entire row succeeds. No new cache, allocation, unsafe code,
numeric shortcut or change to CSV parsing.

## Freeze the inputs

Use the test CSVs and Uniform RankNet seed 42 exports already checked
in the [MAP study](results/native-rank-map.json). No fitting, shuffling
or selection. The MAP records bind all six original SHA-256 digests
and the full per-cutoff score vectors. Keep the original ties, grades,
relevance denominators and candidates in order, even zero-gain queries.

| Input | Candidate rows | Queries | With gain | ID bytes | SDK passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Online Retail | 428,928 | 3,351 | 1,521 | 31 | 4 |
| Microsoft Web | 1,004,991 | 3,453 | 3,453 | 6 | 2 |
| Restaurants | 251 | 28 | 26 | 5 | 8,192 |
| Singletons | 65,536 | 65,536 | 32,768 | 31 | 32 |

In table order, run these workloads per input:

1. **Separate CSVs**: `score-ranking` on all original columns with the
   original `--scores` export. Labels: `query,bought`, `visitor,visited`,
   `diner,rating`. One pass. Skip this layout for synthetic singletons.
2. **Combined CSV**: `score-ranking` on the same ID, relevance and
   original decimal score, header `query,grade,score`, LF, one pass.
3. **Rust SDK**: preload that combined file into borrowed IDs, `u8`
   grades and `f64` scores. For each pass time a new `RankingScores`,
   every `push` and `finish`. Consume and verify every report outside
   that timer. Sum the pass times. Include fixture loading, checks,
   repeat work and exit in process wall and RSS. This is a separate
   workload: its memory includes the preloaded rows.

All modes request 1, 3, 5 and 10. Singletons use zero-based row number
as 31 zero-padded decimal digits, grade `row % 2` and score `0`. This
adverse control never repeats an ID. Every eligible result should be a
single hit, with all six averages equal to one at all four cutoffs.
Repetition only lengthens timing. Compact input SHA-256 in table order:

```text
f272f8b1a89342477eb6b94c42575d882feb3ec4e16b957dc85fb507967d6910
7c6f1cf959b8bb2f21acf55c32b8342b374a331613383467a8cd8789132e5c41
971488e1197c8185cd74f8d715b4badcaf70e634be9707c1f4752c2f4170d181
c2298c18b0b1f0aec65939c392e6d8580b3dd6d82d376dadb278fcc1901dcc47
```

## Measurements and decision

Use identical worker source, Rust 1.100.1 and Cargo lock. For both A
(control) and B (candidate) build `--locked --profile inference
--no-default-features` separately for `--bin tabrivet` and
`--example rank_scores`. Preserve the controls. Record executable and
protocol hashes. Run one process at a time on the same computer, one
caller. For each workload exclude one AB warm-up, then alternate AB
and BA for six fresh pairs. Keep all 154 records from the first
complete valid run, including slow first starts.

Require exact reports in both builds and every process, including
warm-ups. Compare the stored CSV SHA-256 digests and all score fields
with the original MAP output, or the synthetic calculation. Archive
the verified report digest with each observation. Also test empty
initial IDs, Unicode padding, control bytes, 256/257-byte IDs, unsorted
IDs, invalid repeats and transitions followed by retries, signed zero,
adjacent `f64` scores, zero-gain groups and the implicit top ten.

Report operation and wall ms ↓, rows/s ↑ at the median operation time,
and peak RSS through exit in bytes and MiB ↓. Report paired changes
as the median of B minus A within rounds and count strict wins. Show
missing counters as null and withhold the RAM comparison for that
workload. Do not substitute the pre-JSON peak.

**Primary:** Retail separate-CSV wall time. Retain the shortcut for
speed only if the paired median falls and B wins at least four pairs.
Also require that result for Retail SDK operation time, unchanged
scores and complete exit peaks. Investigate any workload with a paired
operation or wall slowdown exceeding **both** 5% of the control median
and 0.5 ms, or a median paired peak increase above 1 MiB. Disclose
these cases, including follow-up measurements, before deciding.
