# Shared members: collection notes

## Clipping in the frozen recipes

Clarification before collecting any S/I/H fits (17 December 2026, Sydney).
The [protocol](shared-ensemble-protocol.md) calls for an unchanged training
recipe and describes a “clipped AdamW step”. Apply clipping **when the
recipe requests it**, after combining the members’ and workers’ gradients.
Keep the same setting for every arm on that dataset:

| Dataset | `clip_norm` | Dropout |
| --- | ---: | ---: |
| [Airfoil](../examples/airfoil/regression.yaml) | off | 0 |
| [Spam](../examples/spam/classifier.yaml) | 1.0 | 0.10 |
| [Digits](../examples/digits/classifier.yaml) | off | 0 |

This retains the pinned single-network baselines. A three-member fit
takes one optimizer step per positive-weight batch, including for Spam.
