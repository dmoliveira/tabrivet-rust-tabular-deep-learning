# Training time and worker CPU

How much time elapsed during training, and how many CPU seconds did the workers use? These clocks include startup, input, validation and saving. They exclude shared preparation, exports, serving and companion jobs. A change in the gap between them cannot identify a cause on a shared host.

## All 227 supervised fits

Totals in seconds. Gap is wall minus user and system CPU; helper threads can make it negative. A dash means no CPU measurement. The [comparison](fit-clocks.md) uses consecutive passes with both clocks. The [cost flags](trends.md) still compare against the original study.

| Pass | Revision | Wall | User | System | Gap |
|---|---|---:|---:|---:|---:|
| [001](001.md) | `81a7af8` | 2,295.646 | — | — | — |
| [002](002.md) | `82c5d54` | 2,213.749 | — | — | — |
| [003](003.md) | `c52ed6f` | 2,481.692 | — | — | — |
| [004](004.md) | `3128ce0` | 2,932.853 | 2,568.750 | 56.608 | 307.495 |

[Job durations](durations.md) · [CPU clock definition](README.md#cpu-time-in-supervised-fits)
