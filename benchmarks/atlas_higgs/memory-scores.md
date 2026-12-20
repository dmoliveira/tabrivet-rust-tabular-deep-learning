# HIGGS · memory and scratch space

Both bounded jobs finished below the 4,608 MiB group limit with the standard allocator. The [original pass](../bench_atlas/cycles/001.md#run-log) hit the disk reserve preparing dense CSVs and the memory limit in the pilot. Its successful pilot retry used special macOS allocator settings. This is a feasibility check on a shared CPU, one run per job.

| Workload | Group sample MiB ↓ | Minimum free MiB | Whole job s |
|---|---:|---:|---:|
| Decoder comparison | 2,665.11 | 5,521.9 | 119.69 |
| Pass 001 · pilot | 3,817.41 | 3,120.2 | 255.78 |
| Bounded · pilot | 3,583.23 | 4,161.1 | 118.71 |
| Pass 001 · dense | 2,551.23 | 2,736.8 | 295.91 |
| Bounded · dense | 1,220.88 | 1,306.7 | 368.45 |

The comparison verified all 11 million rows byte for byte. Pilot staging uses a temporary 1,276,000,000-byte file, rewound for each worker. Dense preparation streamed 3,083,879,418 CSV bytes. Both keep the last 500,000 rows for test. Group samples include the driver and can miss short peaks or count shared pages twice.

Dense preparation took 152.80 → 214.76 s. The highest group sample changed by -52.1%, while whole-job wall time changed by +24.5%. These single observations do not isolate the effect of the new decoder on speed.

## Pilot · one probability call over the full test split

| Worker | ROC-AUC ↑ | Correct ↑ | Log loss ↓ | Fit s | Infer s | Worker peak MiB · pass 001 → bounded |
|---|---:|---:|---:|---:|---:|---:|
| tabrivet | 0.764671 | 348,594 | 0.579183 | 14.524 | 0.117 | 2,406.06 → 2,411.50 |
| xgboost | 0.806331 | 363,464 | 0.535489 | 28.999 | 0.158 | 2,489.44 → 2,536.81 |
| sklearn | 0.808772 | 364,786 | 0.530183 | 7.036 | 0.081 | 2,462.64 → 1,577.84 |

All three quality metrics matched within 1e-12 and the correct counts matched exactly. This does not verify individual pilot prediction bytes. The fit and inference clocks exclude loading, handoff and matrix construction; the worker peaks include them.

## Dense · training and serving in separate processes

All three CSV hashes, the validation curve, epoch 4 checkpoint content and the full prediction digest matched. ROC-AUC 0.841557, accuracy 0.757552, log loss 0.488654. Preparation 214.76 s; fit 146.42 s including CSV scans. Warm p95 0.750 µs per row and 40.000 µs per batch of 64. Trainer and server peaks were 14.05 and 2.78 MiB.

[Protocol](memory.md) · [Measurements](memory.json) · [Reproduction](README.md#reproduce-the-bounded-comparison)
