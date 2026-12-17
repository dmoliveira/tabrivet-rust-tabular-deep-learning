# Can one prediction serve several readers?

17 December 2026 UTC. Plan at `169755873abb69568fadfeba06c311adc7d3b7d8`,
before implementing row grouping. This is a comparison of **retained
batch results**. A consumer needs random access to all lists in the
current batch, but never modifies them. The [class session](class-session-protocol.md)
remains an alternative for consumers that can use one list at a time.

## Same inputs, same answers

Use the three **Mean** fixtures from the [class session protocol](class-session-protocol.md#eight-fixtures),
in order: UCI Spambase, Digits, MSNBC (CC BY 4.0). Use the original
Apple M5 Pro fits and validation files. Require every input, model
content, full and top CSV digest pinned there. Use the same training
profiles, seeds 42, 7, 123 in order, one resident CPU ensemble. No
refitting, model selection or test data. The fitted matrix digest covers
the row-major little-endian float32 values, both zeros encoded as +0.

| Dataset | Rows | Channels | k | Fitted SHA-256 |
| --- | ---: | ---: | ---: | --- |
| Spambase | 875 | 114 | 1 | `b5500d84544d367bad2f0f1f50c38759a2e20b5a9edaa5d1d6802706b09ecff4` |
| Digits | 769 | 128 | 3 | `f51e02de99424cd9a393b9f9bebb620c3fb97ff4c9ca46a039816d82283c6233` |
| MSNBC | 37,053 | 103 | 3 | `826eb3ccdd3238026566b0c2e18c065dac7800a999eacacd72bd56f0d6cd96c5` |

Exploration before the plan: grouping **raw features only** (categorical
strings and parsed float32 numbers), in independent consecutive chunks,
gave the following counts. Check grouping again on the **fitted inputs**.
Include the short last batch. Never merge across calls or use labels to
form keys.

| Dataset | Distinct at 32 | At 512 | Whole file |
| --- | ---: | ---: | ---: |
| Spambase | 830 | 829 | 829 |
| Digits | 769 | 769 | 769 |
| MSNBC | 32,007 | 22,647 | 8,002 |

In MSNBC, 1,954 whole-file histories have more than one observed next
section, covering 29,672 readers. Reusing a prediction must **not**
mean using only the first label. Retain every row, in file order.
Report groups with different labels and affected rows at each cap.

## Two delivery formats

At each cap **32, 512, whole file** in that order, run fitted Dense
then CSR. Prepare inputs outside allocation counters. Verify CSR
column IDs and nonzeros against Dense. A matrix stays with the caller.

1. **All**: call the resident ensemble’s `top_classes_transformed` or
   `top_classes_sparse` once per batch. Keep the returned vectors until
   the consumer finishes the batch.
2. **Grouped**: include finding the unique rows, constructing both index
   arrays, selecting the representative matrix, scoring it through the
   same API, restoring original order by reference and dropping the
   results. Keep indices of first occurrences **and** the inverse
   alongside the unique lists. If all inputs are different, drop the
   mapping and use All on the original matrix, charging the grouping
   attempt. No grouping cache between calls or passes.

Compare exact float32 bits, including signed zero for dense inputs.
CSR uses canonical pairs, including indices, with zeros omitted. Include
empty sparse rows. Assign compact IDs in first-appearance order.
Require both mappings to reconstruct every matrix row. Check the
indices against an independent first-seen implementation, with
SHA-256 over each batch’s row count, distinct count, representative
indices and inverse indices, each an unsigned little-endian 64-bit
integer, concatenated in call order. Indices start at zero in each batch.

### Independent mapping checks

Before implementing grouping, a Python replay of the fitted training
profiles, class probabilities and held-out inputs reproduced all the
counts above. The raw, Dense and CSR maps agree, including identity maps.
These files contain no negative zeros or empty CSR rows; test those
separately. Require these mapping digests for **both** formats:

```text
a92f8aeb7a3dbf02687d98796218e421e3c0e1781c9a9c2eee64f65638523c4b  spam/32
902ab3c0b6137b7cf70aa600dff2298af8ccb9e41960d9d0009bc9d8741de6eb  spam/512
f97709f0bcc8f95f0d60e33f97f34106560bba04b927eeaf9d80c1fc6c3d3d6a  spam/875
c4e1e3affffee0c7e51f2058a205a754ebb367ded4e1d4dbba69b36ed7334d55  digits/32
ed220c328655246084b25fc0c0b34a4da6a84e545c278321719301f62695e166  digits/512
9216e25205a01cf507d8b620f9e2cb9e6d693d3f57a90350556df2980a054f04  digits/769
a65a5da4c8bd5dfd9fdc749a64eafcf2b5c75df41d66baef3895399d54f5b1b1  msnbc/32
c451c832cec094f8db6764bdfc55dbb9381e4145c7648f228d891f37b730201e  msnbc/512
4110be62380084c8c3b52c3635de52dbd13f6a3f4f98fede9aecc6788deaa280  msnbc/37053
```

## What to count

Build a single 64-bit `--locked --release --no-default-features` worker
with Rust 1.100.1 and `stats_alloc` 0.1.10. Pin its sources and digest.
Use `RAYON_NUM_THREADS=1`. Run one fresh process per dataset. Run the
[allocator controls](native/allocations.rs). Allow an untimed
verification-only rehearsal. Retain the first complete valid collection,
and document failures before any retry.

For each of **18 comparisons**, run All then Grouped. For each method
check one first and one warmed traversal of the complete file. Check
every class ID, original row, list length and float64 probability bit
against the pinned rank order from all class probabilities. Include
reading the answers and releasing each batch. Exclude input preparation,
reference construction, mapping checks, hashing and formatting. Require
the consumer to allocate nothing and every call to balance acquisitions
and releases. Report the following separately:

- Ensemble input rows scored ↓ (count once, not once per network),
  delivered lists and logical input bytes presented to the scorer per
  pass. The caller still holds the original matrix. Count one initial
  offset per CSR batch, including batches with no duplicates.
- Cumulative allocated bytes ↓ (including positive reallocation growth),
  allocation and resize requests ↓, and largest retained answer heap
  bytes ↓ (released by dropping the batch, including indices). Exclude
  the caller's input, stack, model weights and allocator overhead from
  the retained answer measurement.
- Process peak RSS ↓ where available, otherwise null. It covers setup
  and **both** methods, not the difference between them.

**Primary: MSNBC Mean, whole-file CSR, three sections.** Require exact
answers and mappings everywhere. For a storage recommendation require
at least **50% less** retained answer heap, **50% fewer** cumulative
allocated bytes and **50% fewer** heap requests for this comparison,
using the warmed pass. Report each comparison separately, especially
the no-repeat Digits control. Use the same rule to identify any other
workloads with large savings. Keep grouping opt-in. No speed conclusion
from these measurements.
