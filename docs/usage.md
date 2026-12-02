# Experiment Guide

## Supported Combinations

| Dataset and model | Client split positions | Tasks |
| --- | --- | --- |
| MNIST / LeNet | 1-3 | Client-wise and class-wise |
| CIFAR-10 / Compact CNN | 1-2 | Client-wise and class-wise |
| CIFAR-10 / ResNet-18 | 1-9 | Client-wise and class-wise |
| CIFAR-100 / ResNet-18 | 1-9 | Client-wise |

Split counting is model-specific; for ResNet-18 it counts the stem plus
residual blocks on the client. The baseline and any derived checkpoint must use
the same split. The framework simulates separate client and server endpoints in
one process; it is not a distributed network deployment.

Client-wise comparisons support the existing seven distributions:
IID, semi-IID, mix-class, extreme non-IID, and Dirichlet 0.5, 0.1, and 0.01.
Both unlearning runners use 10 clients; client-wise removes client 0. Class-wise
removes class 0 across participating clients and is limited to Dirichlet 0.5
and 0.1. For CIFAR SFL training alone, `--clients` can be used with
`--original-only` and compatible distributions.

| Method | Client-wise | Class-wise | Required inputs |
| --- | --- | --- | --- |
| Original | Yes | Yes | Baseline |
| Retrain | Yes | Yes | Saved mode-matched references for client-wise; retrained on retained data for class-wise |
| SURE, Fine-tune, NoT, SalUn, MoDe, FedOSD, FedCARE, FedMemPrune | Yes | Yes | Baseline and its saved partition |
| FedEraser, FedRecovery | Yes | No | Baseline plus genuine Original epoch checkpoints |

Select modes with `--modes client_only server_only joint`. New run directories
and summaries use these same names. Existing checkpoints can still be loaded
from their original paths. The runner checks fixed parameters and buffers in
single-side runs. Use `--save-history` when training an Original for FedEraser
or FedRecovery.

## Configuration

- Training: `--split`, `--rounds`, `--lr`, `--batch-size`, and for CIFAR
  `--schedule`, `--min-lr`, `--lr-decay`.
- Unlearning: `--task`, `--methods`, `--modes`, `--rounds`, `--gamma`,
  `--beta-r`, `--beta-f`, and `--forget-threshold`. Iterative methods run
  the fixed budget of 40 rounds by default. Multiple stages share that
  budget. FedEraser and FedRecovery use up to 40 nonempty history chunks
  when the saved Original history is shorter.
- Inputs: `--dataset`, `--model`, `--seed`, and `--distribution` identify a
  saved baseline. Use separate baseline roots for two architectures or split
  positions under the same dataset/seed/distribution. Use separate unlearning
  output roots for client and class requests and for repeated configurations.

```shell
sfu unlearn --task class --dataset cifar10 --distribution dirichlet_0.1 --methods SURE SalUn --modes joint
```

## Saved Artifacts

```text
baselines/<seed>/<DATASET>/<distribution>/
  config.json
  data_indices.json
  completed.json
  models/Initialization.pt
  models/Original.pt
  models/Retrain.pt                   # optional
  models/Retrain_client_only.pt       # optional
  models/Retrain_server_only.pt       # optional
  history/                           # optional
```

Unlearning writes per-mode summaries and metrics, checkpoints, and an overall
Excel summary. In class-wise runs, select the completed round with the best
retained-class validation accuracy among rounds at or below the target-class
validation threshold (5 percent by default). Client-wise runs rank by overall
validation accuracy, applying the same threshold first only for distributions
with exclusive target classes. If no round passes, `constraint_not_met.pt`
is a diagnostic, not a validation winner. `last.pt` denotes the end of the run.
Only load trusted baseline collections.

The overall summary combines seeds only within the same comparison configuration
and matches Retrain within that configuration. See `comparison_config_id` in the
workbook and `comparison_config.json` beside the saved baseline protocol. Legacy
rows without a configuration ID remain in the detailed sheets but are excluded
from cross-seed statistics and automatic Retrain gaps.

`evaluate` reports accuracy and loss on fixed validation/test sets and the
retained and forgotten training probes. Class-wise evaluation also reports
target-class and retained-class test accuracy. By default, `evaluate` uses the
task stored by `unlearn`; a conflicting explicit `--task` is rejected. Older
checkpoints can use their metadata or original run directory. For a legacy
unlearning checkpoint with no identifiable task, pass `--task client` or
`--task class` explicitly. An untagged Original can be evaluated under either
task and defaults to client-wise evaluation. `--mia` optionally fits the
benchmark classifier on Original, calibrates it on a separate set, and reports
ROC-AUC and related metrics on disjoint evaluation identities. It requires
sufficient class-matched members and nonmembers; an unavailable MIA is not a
zero score or a privacy guarantee.

The unlearning reports include logical communication and estimated FLOPs for
executed rounds, and an estimate for a projected 40-round run. These are not
GPU profiler measurements.

`visualize` uses the same validation examples for each checkpoint. It pools
spatial features at the cut and before the classifier, then fits a shared
embedding per endpoint. Select `--embedding pca` or `--embedding tsne`. With
`--cka`, the first checkpoint is the reference for each per-layer comparison.
Outputs include a PNG, coordinates, sample indices and, when requested, CKA CSV.
