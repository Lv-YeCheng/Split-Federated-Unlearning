# Split Federated Unlearning

A standalone research toolkit for SplitFedV1 training, endpoint-constrained
federated unlearning, benchmark privacy evaluation, and model representation analysis.
The example settings are editable; they are not a fixed paper reproduction protocol.

## Install

Use a fresh Python environment. For GPU training, install a matched PyTorch and
torchvision build for your platform before installing this package.

```shell
python -m pip install -e .
sfu --help
```

From the repository root, `python -m sfu` is equivalent to `sfu`.

## Quick Start

Train CIFAR-10/ResNet-18 at split 4, with 10 clients and the default Dirichlet
0.1 allocation. This produces Original, the common initialization, and three
mode-matched Retrain checkpoints. The real-data training command downloads the
dataset if it is missing. Training and evaluation must use the same data root.

```shell
sfu --config configs/examples/train_cifar10.json
sfu --config configs/examples/unlearn_cifar10.json
```

Alternatively, train only the Original and its initialization, then run
unlearning without requesting Retrain:

```shell
sfu train --dataset cifar10 --split 4 --original-only
sfu unlearn --dataset cifar10 --methods SURE --modes client_only
```

These two examples are alternatives; use a different `--output` or
`--baselines` for a second experiment. To reuse an existing trained model, point
`--baselines` at the root of a compatible SFLEraser baseline collection. A bare
checkpoint is not sufficient: unlearning uses its original initialization and
saved data partition. See [checkpoint layout](docs/usage.md#saved-artifacts).

Evaluate and visualize an existing checkpoint independently. The following
examples use the last Joint SURE checkpoint; use `validation_best.pt` instead
when that file was selected by the configured validation rule.

```shell
sfu evaluate --dataset cifar10 --checkpoint runs/unlearning/client/42/CIFAR10/joint/dirichlet_0.1/models/SURE/last.pt --mia --output runs/evaluation.json
sfu visualize --dataset cifar10 --checkpoint runs/baselines/42/CIFAR10/dirichlet_0.1/models/Original.pt --checkpoint runs/unlearning/client/42/CIFAR10/joint/dirichlet_0.1/models/SURE/last.pt --cka --output runs/representations
```

For an offline CPU check with no dataset download, run:

```shell
python -m unittest discover -s tests
python tests/smoke.py
```

## Repository Guide

| Location | Purpose |
| --- | --- |
| `sfu/training.py`, `sfu/data.py`, `sfu/models.py` | Split training, manifests, checkpoint compatibility |
| `sfu/methods.py` | FU method and update-mode dispatch |
| `sfu/evaluation.py`, `sfu/analysis.py` | Accuracy, offline MIA evaluation, PCA, t-SNE, and CKA |
| `sfu/_engine/` | Private numerical and compatibility implementations migrated from SFLEraser |
| `configs/examples/` | Editable command configurations |

See [supported combinations and metrics](docs/usage.md) and
[method provenance and release checks](docs/provenance.md).

## License

This project is available under the [MIT License](LICENSE).
