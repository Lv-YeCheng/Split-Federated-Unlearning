"""Seven 500-round CIFAR-10 FedAvg diagnostics: normalization, LR and update rate.

Six strict one-class-client experiments and one matched Dirichlet .01 control.
Use --dry-run to inspect the plan, --experiments B C to select a subset.
Model selection uses validation only; official test is evaluated at the end.
The shared model/data helper APIs remain usable by initial_model.py.
"""

from __future__ import annotations

import copy
import argparse
import gc
import hashlib
import json
import os
import random
import time
import sys
import traceback
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .representation_plotting import draw_class_points, add_class_legend
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms


# =============================================================================
# Editable experiment parameters
# =============================================================================


@dataclass
class CIFRA10NewConfig:
    # Data and clients
    data_root: str = "./data"
    output_root: str = "./CIFRA10-NEW"
    total_clients: int = 10
    clients_per_round: Optional[int] = None  # None means all clients
    client_sampling: str = "coverage"  # "coverage" or independent "random"
    validation_size: int = 5000
    train_fraction: float = 1.0
    dirichlet_min_samples: int = 64

    # SFL model. 1 means stem only; 9 means stem plus all 8 BasicBlocks.
    client_model_layers: int = 5
    norm_type: str = "batchnorm"
    group_norm_groups: int = 32
    use_first_maxpool: bool = True

    # All diagnostic groups use the same global-round budget.
    global_rounds: int = 500
    local_epochs: int = 1
    local_batch_size: int = 128
    test_batch_size: int = 128
    initial_lr: float = 0.005
    minimum_lr: float = 0.0002
    lr_decay: float = 0.999
    momentum: float = 0.9
    weight_decay: float = 1e-4
    gradient_clip_norm: Optional[float] = None

    # Extreme Non-IID stabilization. A local epoch still consumes every local
    # sample, but gradients are accumulated before one optimizer update.
    single_local_update_per_epoch: bool = True

    # Re-estimate split-model BatchNorm buffers after FedAvg with unlabeled,
    # augmentation-free training samples. Trainable parameters are unchanged.
    recalibrate_batchnorm_after_fedavg: bool = True
    bn_calibration_samples_per_client: int = 128
    bn_calibration_batch_size: int = 128
    bn_calibration_interval: int = 1

    # Runtime and output
    seed: int = 42
    num_workers: int = 0
    eval_interval: int = 1
    excel_save_interval: int = 1
    use_gpu: bool = True

    # Best-model representation on the held-out validation split.
    representation_samples_per_class: int = 200
    representation_batch_size: int = 128
    representation_pca_components: int = 50
    representation_tsne_perplexity: float = 30.0
    representation_tsne_iterations: int = 1000

CONFIG = CIFRA10NewConfig()


def build_experiment_plan(config: CIFRA10NewConfig):
    """Each contrast changes a stated factor; all groups start from one seed."""
    common = replace(config, total_clients=10, clients_per_round=10,
                     train_fraction=1.0, local_epochs=1, local_batch_size=128,
                     eval_interval=1)
    specs = (
        ('A_BN_Epoch_LR0.005', 'batchnorm', True, 0.005, 'extreme', None),
        ('B_GN_Epoch_LR0.005', 'groupnorm', True, 0.005, 'extreme', None),
        ('C_GN_Epoch_LR0.01', 'groupnorm', True, 0.01, 'extreme', None),
        ('D_GN_Epoch_LR0.05', 'groupnorm', True, 0.05, 'extreme', None),
        ('E_GN_Batch_LR0.005', 'groupnorm', False, 0.005, 'extreme', None),
        ('F_GN_Batch_LR0.01', 'groupnorm', False, 0.01, 'extreme', None),
        ('G_GN_Batch_LR0.005_Dirichlet0.01', 'groupnorm', False, 0.005, 'dirichlet', 0.01),
    )
    return [(name, replace(common, norm_type=norm, initial_lr=lr,
                           single_local_update_per_epoch=single,
                           recalibrate_batchnorm_after_fedavg=(norm == 'batchnorm')),
             distribution, alpha, 'ordinary')
            for name, norm, single, lr, distribution, alpha in specs]


def client_update_counts(loaders, selected_clients, config):
    # One count means a paired client/server optimizer step, not two steps.
    return [config.local_epochs * (1 if config.single_local_update_per_epoch else len(loaders[i]))
            for i in selected_clients]


def initial_parameter_hash(pair):
    digest = hashlib.sha256()
    for side, model in zip(('client', 'server'), pair):
        for name, parameter in model.named_parameters():
            digest.update((side + '.' + name).encode('utf-8'))
            digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


# =============================================================================
# Reproducibility and cleanup
# =============================================================================


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def cleanup_memory(*objects: object) -> None:
    for obj in objects:
        del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def get_device(config: CIFRA10NewConfig) -> torch.device:
    enabled = config.use_gpu and torch.cuda.is_available()
    return torch.device("cuda" if enabled else "cpu")


# =============================================================================
# CIFRA10-NEW data pipeline
# =============================================================================


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def build_transforms() -> Tuple[transforms.Compose, transforms.Compose]:
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    return train_transform, eval_transform


def stratified_train_validation_indices(
    labels: Sequence[int], validation_size: int, seed: int
) -> Tuple[List[int], List[int]]:
    labels_np = np.asarray(labels, dtype=np.int64)
    num_classes = int(labels_np.max()) + 1
    if validation_size <= 0 or validation_size >= len(labels_np):
        raise ValueError("validation_size must be between 1 and train_size - 1")

    rng = np.random.RandomState(seed)
    base = validation_size // num_classes
    remainder = validation_size % num_classes
    train_indices: List[int] = []
    val_indices: List[int] = []

    for class_id in range(num_classes):
        class_indices = np.flatnonzero(labels_np == class_id)
        rng.shuffle(class_indices)
        class_val_size = base + (1 if class_id < remainder else 0)
        val_indices.extend(class_indices[:class_val_size].tolist())
        train_indices.extend(class_indices[class_val_size:].tolist())

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    return train_indices, val_indices


def stratified_training_subset(
    train_indices: Sequence[int],
    labels: Sequence[int],
    fraction: float,
    seed: int,
) -> List[int]:
    """Select a deterministic class-stratified fraction of training data."""
    if not 0.0 < fraction <= 1.0:
        raise ValueError("train_fraction must be in (0, 1]")
    if fraction >= 1.0:
        return list(train_indices)

    labels_np = np.asarray(labels, dtype=np.int64)
    train_indices_np = np.asarray(train_indices, dtype=np.int64)
    rng = np.random.RandomState(seed)
    selected: List[int] = []
    for class_id in range(10):
        class_indices = train_indices_np[
            labels_np[train_indices_np] == class_id
        ].copy()
        rng.shuffle(class_indices)
        keep_count = max(1, int(round(len(class_indices) * fraction)))
        selected.extend(class_indices[:keep_count].tolist())
    rng.shuffle(selected)
    return selected


def partition_iid(
    train_indices: Sequence[int], total_clients: int, seed: int
) -> List[List[int]]:
    rng = np.random.RandomState(seed)
    shuffled = np.asarray(train_indices, dtype=np.int64).copy()
    rng.shuffle(shuffled)
    return [part.tolist() for part in np.array_split(shuffled, total_clients)]


def partition_extreme_one_class(
    train_indices: Sequence[int],
    labels: Sequence[int],
    total_clients: int,
    seed: int,
) -> List[List[int]]:
    """Assign exactly one class to each client.

    With 10 clients this is the user's current one-to-one extreme split. With
    20 clients, two clients hold each class. At least 10 clients are required
    so that every CIFAR-10 class remains globally represented.
    """
    num_classes = 10
    if total_clients < num_classes:
        raise ValueError(
            "Extreme one-class partition requires total_clients >= 10 "
            "to cover all CIFAR-10 classes."
        )

    labels_np = np.asarray(labels, dtype=np.int64)
    train_indices_np = np.asarray(train_indices, dtype=np.int64)
    rng = np.random.RandomState(seed)
    buckets: List[List[int]] = [[] for _ in range(total_clients)]

    for class_id in range(num_classes):
        holders = [client_id for client_id in range(total_clients) if client_id % num_classes == class_id]
        class_indices = train_indices_np[labels_np[train_indices_np] == class_id].copy()
        rng.shuffle(class_indices)
        chunks = np.array_split(class_indices, len(holders))
        for client_id, chunk in zip(holders, chunks):
            buckets[client_id].extend(chunk.tolist())

    for bucket in buckets:
        rng.shuffle(bucket)
    return buckets


def _rebalance_minimum_samples(
    buckets: List[List[int]], minimum_samples: int, rng: np.random.RandomState
) -> None:
    """Avoid empty Dirichlet clients while preserving the sampled skew."""
    if minimum_samples <= 0:
        return
    total_required = minimum_samples * len(buckets)
    if sum(len(bucket) for bucket in buckets) < total_required:
        raise ValueError("dirichlet_min_samples is too large for the dataset")

    while min(len(bucket) for bucket in buckets) < minimum_samples:
        receiver = min(range(len(buckets)), key=lambda idx: len(buckets[idx]))
        donor = max(range(len(buckets)), key=lambda idx: len(buckets[idx]))
        available = len(buckets[donor]) - minimum_samples
        needed = minimum_samples - len(buckets[receiver])
        move_count = min(available, needed)
        if move_count <= 0:
            raise RuntimeError("Unable to rebalance Dirichlet client partitions")
        rng.shuffle(buckets[donor])
        moved = buckets[donor][-move_count:]
        del buckets[donor][-move_count:]
        buckets[receiver].extend(moved)


def partition_dirichlet(
    train_indices: Sequence[int],
    labels: Sequence[int],
    total_clients: int,
    alpha: float,
    minimum_samples: int,
    seed: int,
) -> List[List[int]]:
    """Class-wise Dirichlet label-skew partition used by many FU papers."""
    if alpha <= 0:
        raise ValueError("Dirichlet alpha must be positive")

    labels_np = np.asarray(labels, dtype=np.int64)
    train_indices_np = np.asarray(train_indices, dtype=np.int64)
    rng = np.random.RandomState(seed)
    buckets: List[List[int]] = [[] for _ in range(total_clients)]

    for class_id in range(10):
        class_indices = train_indices_np[labels_np[train_indices_np] == class_id].copy()
        rng.shuffle(class_indices)
        proportions = rng.dirichlet(np.full(total_clients, alpha, dtype=np.float64))
        counts = rng.multinomial(len(class_indices), proportions)
        offset = 0
        for client_id, count in enumerate(counts.tolist()):
            if count:
                buckets[client_id].extend(class_indices[offset : offset + count].tolist())
            offset += count

    _rebalance_minimum_samples(buckets, minimum_samples, rng)
    for bucket in buckets:
        rng.shuffle(bucket)
    return buckets


def validate_partition(
    buckets: Sequence[Sequence[int]], train_indices: Sequence[int]
) -> None:
    flattened = [index for bucket in buckets for index in bucket]
    if len(flattened) != len(train_indices):
        raise RuntimeError("Client partition does not preserve the training-set size")
    if len(set(flattened)) != len(flattened):
        raise RuntimeError("Client partition contains duplicated sample indices")
    if set(flattened) != set(train_indices):
        raise RuntimeError("Client partition does not preserve the exact training samples")


def distribution_table(
    buckets: Sequence[Sequence[int]], labels: Sequence[int]
) -> pd.DataFrame:
    labels_np = np.asarray(labels, dtype=np.int64)
    rows: List[Dict[str, object]] = []
    for client_id, bucket in enumerate(buckets):
        counts = np.bincount(labels_np[np.asarray(bucket, dtype=np.int64)], minlength=10)
        total = int(counts.sum())
        dominant = int(np.argmax(counts)) if total else -1
        row: Dict[str, object] = {
            "Client": client_id,
            "Total": total,
            "Dominant_Class": dominant,
            "Dominant_Ratio": float(counts[dominant] / total) if total else 0.0,
        }
        for class_id in range(10):
            row[f"Class_{class_id}"] = int(counts[class_id])
        rows.append(row)
    return pd.DataFrame(rows)


def build_data(
    config: CIFRA10NewConfig,
    distribution: str,
    alpha: Optional[float],
) -> Tuple[DataLoader, List[DataLoader], DataLoader, DataLoader, pd.DataFrame]:
    train_transform, eval_transform = build_transforms()
    train_aug = datasets.CIFAR10(
        root=config.data_root, train=True, download=True, transform=train_transform
    )
    train_eval = datasets.CIFAR10(
        root=config.data_root, train=True, download=True, transform=eval_transform
    )
    test_dataset = datasets.CIFAR10(
        root=config.data_root, train=False, download=True, transform=eval_transform
    )

    train_indices, val_indices = stratified_train_validation_indices(
        train_aug.targets, config.validation_size, config.seed
    )
    train_indices = stratified_training_subset(
        train_indices,
        train_aug.targets,
        config.train_fraction,
        config.seed + 17,
    )
    if distribution == "iid":
        buckets = partition_iid(train_indices, config.total_clients, config.seed)
    elif distribution == "extreme":
        buckets = partition_extreme_one_class(
            train_indices, train_aug.targets, config.total_clients, config.seed
        )
    elif distribution == "dirichlet":
        if alpha is None:
            raise ValueError("Dirichlet experiment requires alpha")
        buckets = partition_dirichlet(
            train_indices,
            train_aug.targets,
            config.total_clients,
            alpha,
            config.dirichlet_min_samples,
            config.seed,
        )
    else:
        raise ValueError(f"Unknown distribution: {distribution}")

    validate_partition(buckets, train_indices)
    table = distribution_table(buckets, train_aug.targets)

    loaders: List[DataLoader] = []
    calibration_indices: List[int] = []
    for client_id, indices in enumerate(buckets):
        generator = torch.Generator().manual_seed(config.seed + client_id)
        loaders.append(
            DataLoader(
                Subset(train_aug, indices),
                batch_size=config.local_batch_size,
                shuffle=True,
                num_workers=config.num_workers,
                pin_memory=config.use_gpu and torch.cuda.is_available(),
                generator=generator,
                persistent_workers=config.num_workers > 0,
            )
        )
        calibration_count = min(
            len(indices), config.bn_calibration_samples_per_client
        )
        calibration_indices.extend(indices[:calibration_count])

    calibration_generator = torch.Generator().manual_seed(config.seed + 20_000)
    calibration_loader = DataLoader(
        Subset(train_eval, calibration_indices),
        batch_size=config.bn_calibration_batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=config.use_gpu and torch.cuda.is_available(),
        generator=calibration_generator,
        persistent_workers=config.num_workers > 0,
    )

    val_loader = DataLoader(
        Subset(train_eval, val_indices),
        batch_size=config.test_batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=config.use_gpu and torch.cuda.is_available(),
        persistent_workers=config.num_workers > 0,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.test_batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=config.use_gpu and torch.cuda.is_available(),
        persistent_workers=config.num_workers > 0,
    )
    return calibration_loader, loaders, val_loader, test_loader, table


# =============================================================================
# CIFRA10-NEW split ResNet-18
# =============================================================================


def _group_norm_factory(groups: int) -> Callable[[int], nn.Module]:
    def build(channels: int) -> nn.Module:
        selected_groups = min(groups, channels)
        while channels % selected_groups != 0:
            selected_groups -= 1
        return nn.GroupNorm(selected_groups, channels)

    return build


def _norm_factory(config: CIFRA10NewConfig) -> Callable[[int], nn.Module]:
    mode = config.norm_type.strip().lower()
    if mode == "batchnorm":
        return nn.BatchNorm2d
    if mode == "groupnorm":
        return _group_norm_factory(config.group_norm_groups)
    raise ValueError("norm_type must be 'groupnorm' or 'batchnorm'")


def initialize_cifar_resnet(module: nn.Module) -> None:
    for layer in module.modules():
        if isinstance(layer, nn.Conv2d):
            nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")
        elif isinstance(layer, (nn.BatchNorm2d, nn.GroupNorm)):
            if layer.weight is not None:
                nn.init.ones_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        elif isinstance(layer, nn.Linear):
            nn.init.normal_(layer.weight, 0.0, 0.01)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)


class CIFRA10_NEW_Client(nn.Module):
    """CIFAR-10 ResNet-18 front model without the ImageNet max-pool."""

    def __init__(self, backbone: nn.Module, client_model_layers: int):
        super().__init__()
        if not 1 <= client_model_layers <= 9:
            raise ValueError("client_model_layers must be in [1, 9]")
        self.client_model_layers = int(client_model_layers)
        self.conv1 = backbone.conv1
        self.norm1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        all_blocks = list(backbone.layer1) + list(backbone.layer2) + list(backbone.layer3) + list(backbone.layer4)
        self.blocks = nn.ModuleList(all_blocks[: self.client_model_layers - 1])

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        outputs = self.relu(self.norm1(self.conv1(inputs)))
        outputs = self.maxpool(outputs)
        for block in self.blocks:
            outputs = block(outputs)
        return outputs


class CIFRA10_NEW_Server(nn.Module):
    """CIFAR-10 ResNet-18 back model and classifier."""

    def __init__(self, backbone: nn.Module, client_model_layers: int):
        super().__init__()
        if not 1 <= client_model_layers <= 9:
            raise ValueError("client_model_layers must be in [1, 9]")
        self.client_model_layers = int(client_model_layers)
        all_blocks = list(backbone.layer1) + list(backbone.layer2) + list(backbone.layer3) + list(backbone.layer4)
        self.blocks = nn.ModuleList(all_blocks[self.client_model_layers - 1 :])
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = backbone.fc

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        outputs = inputs
        for block in self.blocks:
            outputs = block(outputs)
        outputs = self.avgpool(outputs)
        outputs = torch.flatten(outputs, 1)
        return self.fc(outputs)


def build_split_resnet18(
    config: CIFRA10NewConfig,
) -> Tuple[CIFRA10_NEW_Client, CIFRA10_NEW_Server]:
    norm_layer = _norm_factory(config)
    try:
        backbone = models.resnet18(weights=None, norm_layer=norm_layer)
    except TypeError:
        backbone = models.resnet18(pretrained=False, norm_layer=norm_layer)

    # CIFAR-10 stem: keep 32x32 spatial resolution before residual blocks.
    backbone.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    backbone.maxpool = (nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
                        if config.use_first_maxpool else nn.Identity())
    backbone.fc = nn.Linear(512, 10)
    initialize_cifar_resnet(backbone)

    client_model = CIFRA10_NEW_Client(backbone, config.client_model_layers)
    server_model = CIFRA10_NEW_Server(backbone, config.client_model_layers)
    return client_model, server_model


# =============================================================================
# Compact split CNN for CIFAR-10 architecture comparisons
# =============================================================================


def _cifar_cnn_block(
    input_channels: int,
    output_channels: int,
    norm_layer: Callable[[int], nn.Module],
) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(input_channels, output_channels, kernel_size=3, padding=1, bias=False),
        norm_layer(output_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(output_channels, output_channels, kernel_size=3, padding=1, bias=False),
        norm_layer(output_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2, stride=2),
    )


class CIFAR10_CNN_Client(nn.Module):
    """Front of the compact CNN; the default two-block cut emits 64x8x8."""

    def __init__(self, blocks: Sequence[nn.Module], client_model_layers: int):
        super().__init__()
        self.client_model_layers = int(client_model_layers)
        self.blocks = nn.ModuleList(blocks)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        outputs = inputs
        for block in self.blocks:
            outputs = block(outputs)
        return outputs


class CIFAR10_CNN_Server(nn.Module):
    """Back of the compact CNN and its CIFAR-10 classifier."""

    def __init__(self, blocks: Sequence[nn.Module], client_model_layers: int):
        super().__init__()
        self.client_model_layers = int(client_model_layers)
        self.blocks = nn.ModuleList(blocks)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(128, 10)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        outputs = inputs
        for block in self.blocks:
            outputs = block(outputs)
        outputs = self.avgpool(outputs)
        outputs = torch.flatten(outputs, 1)
        return self.fc(outputs)


def build_split_cnn(
    config: CIFRA10NewConfig,
) -> Tuple[CIFAR10_CNN_Client, CIFAR10_CNN_Server]:
    """Build a 32/64/128-channel CNN split between complete convolution blocks."""
    if not 1 <= config.client_model_layers <= 2:
        raise ValueError("CNN client_model_layers must be in [1, 2]")
    norm_layer = _norm_factory(config)
    blocks = [
        _cifar_cnn_block(3, 32, norm_layer),
        _cifar_cnn_block(32, 64, norm_layer),
        _cifar_cnn_block(64, 128, norm_layer),
    ]
    cut = int(config.client_model_layers)
    client_model = CIFAR10_CNN_Client(blocks[:cut], cut)
    server_model = CIFAR10_CNN_Server(blocks[cut:], cut)
    initialize_cifar_resnet(client_model)
    initialize_cifar_resnet(server_model)
    return client_model, server_model


# =============================================================================
# Memory-bounded SFL training and aggregation
# =============================================================================


def local_sfl_train(
    client_model: nn.Module,
    server_model: nn.Module,
    data_loader: DataLoader,
    config: CIFRA10NewConfig,
    device: torch.device,
    learning_rate: float,
) -> float:
    client_model.to(device).train()
    server_model.to(device).train()
    client_optimizer = torch.optim.SGD(
        client_model.parameters(),
        lr=learning_rate,
        momentum=config.momentum,
        weight_decay=config.weight_decay,
    )
    server_optimizer = torch.optim.SGD(
        server_model.parameters(),
        lr=learning_rate,
        momentum=config.momentum,
        weight_decay=config.weight_decay,
    )
    criterion = nn.CrossEntropyLoss()
    loss_sum = 0.0
    sample_count = 0

    local_sample_count = max(len(data_loader.dataset), 1)
    for _ in range(config.local_epochs):
        if config.single_local_update_per_epoch:
            client_optimizer.zero_grad(set_to_none=True)
            server_optimizer.zero_grad(set_to_none=True)

        epoch_has_samples = False
        for data, targets in data_loader:
            data = data.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            batch_size = targets.size(0)
            epoch_has_samples = True

            if not config.single_local_update_per_epoch:
                client_optimizer.zero_grad(set_to_none=True)
                server_optimizer.zero_grad(set_to_none=True)

            client_activations = client_model(data)
            server_input = client_activations.detach().requires_grad_(True)
            logits = server_model(server_input)
            loss = criterion(logits, targets)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite training loss; inspect the learning rate and gradients')

            # CrossEntropyLoss is a batch mean. Weight it by the batch's share
            # of local samples so accumulated gradients equal one local mean.
            backward_loss = loss
            if config.single_local_update_per_epoch:
                backward_loss = loss * (batch_size / local_sample_count)
            backward_loss.backward()
            grad_to_client = server_input.grad.detach()
            client_activations.backward(grad_to_client)

            if not config.single_local_update_per_epoch:
                if config.gradient_clip_norm is not None:
                    nn.utils.clip_grad_norm_(
                        server_model.parameters(), config.gradient_clip_norm
                    )
                    nn.utils.clip_grad_norm_(
                        client_model.parameters(), config.gradient_clip_norm
                    )
                server_optimizer.step()
                client_optimizer.step()

            loss_sum += float(loss.item()) * batch_size
            sample_count += batch_size

        if config.single_local_update_per_epoch and epoch_has_samples:
            if config.gradient_clip_norm is not None:
                nn.utils.clip_grad_norm_(
                    server_model.parameters(), config.gradient_clip_norm
                )
                nn.utils.clip_grad_norm_(
                    client_model.parameters(), config.gradient_clip_norm
                )
            server_optimizer.step()
            client_optimizer.step()

    del client_optimizer, server_optimizer
    return loss_sum / max(sample_count, 1)


def _batchnorm_modules(*models_to_scan: nn.Module) -> List[nn.modules.batchnorm._BatchNorm]:
    modules: List[nn.modules.batchnorm._BatchNorm] = []
    for model in models_to_scan:
        modules.extend(
            module
            for module in model.modules()
            if isinstance(module, nn.modules.batchnorm._BatchNorm)
        )
    return modules


@torch.no_grad()
def recalibrate_split_batchnorm(
    client_model: nn.Module,
    server_model: nn.Module,
    calibration_loader: DataLoader,
    device: torch.device,
) -> int:
    """Refresh client/server BN buffers through the complete split forward path."""
    batchnorm_modules = _batchnorm_modules(client_model, server_model)
    if not batchnorm_modules:
        return 0

    original_client_training = client_model.training
    original_server_training = server_model.training
    original_momenta = [module.momentum for module in batchnorm_modules]

    client_model.to(device).train()
    server_model.to(device).train()
    for module in batchnorm_modules:
        module.reset_running_stats()
        # Cumulative averaging avoids order-dependent exponential weighting.
        module.momentum = None

    calibrated_samples = 0
    try:
        for data, _ in calibration_loader:
            data = data.to(device, non_blocking=True)
            client_activations = client_model(data)
            server_model(client_activations)
            calibrated_samples += int(data.size(0))
    finally:
        for module, momentum in zip(batchnorm_modules, original_momenta):
            module.momentum = momentum
        client_model.train(original_client_training)
        server_model.train(original_server_training)
        client_model.cpu()
        server_model.cpu()

    return calibrated_samples


class StateAccumulator:
    """Weighted model aggregation without retaining all local models."""

    def __init__(self) -> None:
        self.floating: Dict[str, torch.Tensor] = {}
        self.integer: Dict[str, torch.Tensor] = {}

    def add(self, state_dict: Dict[str, torch.Tensor], weight: float) -> None:
        for name, value in state_dict.items():
            cpu_value = value.detach().cpu()
            if torch.is_floating_point(cpu_value):
                contribution = cpu_value * float(weight)
                if name not in self.floating:
                    self.floating[name] = contribution.clone()
                else:
                    self.floating[name].add_(contribution)
            else:
                if name not in self.integer:
                    self.integer[name] = cpu_value.clone()
                else:
                    self.integer[name] = torch.maximum(self.integer[name], cpu_value)

    def load_into(self, model: nn.Module) -> nn.Module:
        target_state = model.state_dict()
        merged: Dict[str, torch.Tensor] = {}
        for name, target in target_state.items():
            if name in self.floating:
                merged[name] = self.floating[name].to(dtype=target.dtype)
            elif name in self.integer:
                merged[name] = self.integer[name].to(dtype=target.dtype)
            else:
                merged[name] = target
        model.load_state_dict(merged, strict=True)
        return model


class CoverageClientSampler:
    """Support full, coverage-aware, and independent random sampling."""

    def __init__(
        self,
        total_clients: int,
        clients_per_round: int,
        seed: int,
        mode: str = "coverage",
    ):
        self.total_clients = total_clients
        self.clients_per_round = clients_per_round
        self.rng = np.random.RandomState(seed)
        self.queue: List[int] = []
        self.mode = str(mode).strip().lower()
        if self.mode not in {"coverage", "random"}:
            raise ValueError("client_sampling must be 'coverage' or 'random'")

    def sample(self) -> List[int]:
        if self.clients_per_round >= self.total_clients:
            return list(range(self.total_clients))
        if self.mode == "random":
            return sorted(
                self.rng.choice(
                    self.total_clients,
                    size=self.clients_per_round,
                    replace=False,
                ).tolist()
            )
        while len(self.queue) < self.clients_per_round:
            permutation = self.rng.permutation(self.total_clients).tolist()
            self.queue.extend(permutation)
        selected = self.queue[: self.clients_per_round]
        del self.queue[: self.clients_per_round]
        return selected


def multiplicative_learning_rate(round_index: int, config: CIFRA10NewConfig) -> float:
    """Decay every round while retaining a small long-run learning-rate floor."""
    decayed = config.initial_lr * (config.lr_decay ** max(round_index - 1, 0))
    return max(config.minimum_lr, decayed)


@torch.no_grad()
def evaluate(
    client_model: nn.Module,
    server_model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
) -> Tuple[float, float, Dict[int, float]]:
    client_model.to(device).eval()
    server_model.to(device).eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    loss_sum = 0.0
    correct = 0
    total = 0
    class_correct = np.zeros(10, dtype=np.int64)
    class_total = np.zeros(10, dtype=np.int64)

    for data, targets in data_loader:
        data = data.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = server_model(client_model(data))
        loss = criterion(logits, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite evaluation loss')
        loss_sum += float(loss.item())
        predictions = logits.argmax(dim=1)
        correct += int((predictions == targets).sum().item())
        total += int(targets.size(0))
        for class_id in range(10):
            mask = targets == class_id
            class_total[class_id] += int(mask.sum().item())
            class_correct[class_id] += int(((predictions == targets) & mask).sum().item())

    class_accuracy = {
        class_id: 100.0 * class_correct[class_id] / max(class_total[class_id], 1)
        for class_id in range(10)
    }
    return loss_sum / max(total, 1), 100.0 * correct / max(total, 1), class_accuracy


def _find_last_linear_module(model: nn.Module) -> nn.Linear:
    classifier: Optional[nn.Linear] = None
    for module in model.modules():
        if isinstance(module, nn.Linear):
            classifier = module
    if classifier is None:
        raise RuntimeError("Server model has no Linear layer for feature capture")
    return classifier


def extract_validation_representations(
    client_model: nn.Module,
    server_model: nn.Module,
    val_loader: DataLoader,
    config: CIFRA10NewConfig,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract balanced validation features at the split and classifier input."""
    classifier = _find_last_linear_module(server_model)
    captured: Dict[str, torch.Tensor] = {}

    def capture_classifier_input(
        _module: nn.Module, module_inputs: Tuple[torch.Tensor, ...]
    ) -> None:
        captured["server"] = module_inputs[0].detach()

    hook = classifier.register_forward_pre_hook(capture_classifier_input)
    client_features: List[torch.Tensor] = []
    server_features: List[torch.Tensor] = []
    labels: List[torch.Tensor] = []
    class_counts = np.zeros(10, dtype=np.int64)
    per_class = int(config.representation_samples_per_class)

    probe_loader = DataLoader(
        val_loader.dataset,
        batch_size=int(config.representation_batch_size),
        shuffle=False,
        num_workers=0,
        pin_memory=config.use_gpu and torch.cuda.is_available(),
    )
    client_model.to(device).eval()
    server_model.to(device).eval()
    try:
        with torch.inference_mode():
            for inputs, targets in probe_loader:
                inputs = inputs.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                smashed = client_model(inputs)
                split_features = (
                    F.adaptive_avg_pool2d(smashed, (1, 1)).flatten(1)
                    if smashed.ndim == 4
                    else smashed.flatten(1)
                )
                captured.clear()
                _ = server_model(smashed)
                if "server" not in captured:
                    raise RuntimeError("Failed to capture server penultimate features")
                penultimate = captured["server"].flatten(1)

                selected: List[int] = []
                for row_index, class_id in enumerate(targets.detach().cpu().tolist()):
                    if class_counts[class_id] < per_class:
                        selected.append(row_index)
                        class_counts[class_id] += 1
                if selected:
                    selected_tensor = torch.as_tensor(selected, device=device)
                    client_features.append(
                        split_features.index_select(0, selected_tensor).float().cpu()
                    )
                    server_features.append(
                        penultimate.index_select(0, selected_tensor).float().cpu()
                    )
                    labels.append(targets.index_select(0, selected_tensor).cpu())
                if np.all(class_counts >= per_class):
                    break
    finally:
        hook.remove()
        client_model.cpu()
        server_model.cpu()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not client_features or not server_features:
        raise RuntimeError("No validation representations were extracted")
    return (
        torch.cat(client_features).numpy(),
        torch.cat(server_features).numpy(),
        torch.cat(labels).numpy(),
    )


def project_features_2d(
    features: np.ndarray, config: CIFRA10NewConfig
) -> np.ndarray:
    # Representation plots are optional; keep sklearn out of the training path.
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import normalize

    matrix = normalize(np.asarray(features, dtype=np.float32), norm="l2", axis=1)
    components = max(
        2,
        min(
            int(config.representation_pca_components),
            int(matrix.shape[1]),
            int(matrix.shape[0] - 1),
        ),
    )
    if matrix.shape[1] > components:
        matrix = PCA(n_components=components, random_state=config.seed).fit_transform(
            matrix
        )
    perplexity = min(
        float(config.representation_tsne_perplexity),
        max(5.0, float(matrix.shape[0] - 1) / 3.0),
    )
    arguments = dict(
        n_components=2,
        perplexity=perplexity,
        learning_rate="auto",
        init="pca",
        random_state=config.seed,
        method="barnes_hut",
    )
    try:
        return TSNE(
            max_iter=int(config.representation_tsne_iterations), **arguments
        ).fit_transform(matrix)
    except TypeError:
        return TSNE(
            n_iter=int(config.representation_tsne_iterations), **arguments
        ).fit_transform(matrix)


def _draw_class_embedding(
    axis: plt.Axes, embedding: np.ndarray, labels: np.ndarray, title: str
) -> None:
    draw_class_points(axis, embedding, labels, size=10)
    axis.set_title(title)
    axis.set_xticks([])
    axis.set_yticks([])
    axis.grid(False)


def save_best_model_representations(
    client_model: nn.Module,
    server_model: nn.Module,
    val_loader: DataLoader,
    config: CIFRA10NewConfig,
    artifact_dir: Path,
    experiment_name: str,
    device: torch.device,
) -> Dict[str, str]:
    representation_dir = artifact_dir / "representations"
    figure_dir = artifact_dir / "figures"
    representation_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    client_features, server_features, labels = extract_validation_representations(
        client_model, server_model, val_loader, config, device
    )
    npz_path = representation_dir / "best_model_validation_features.npz"
    np.savez_compressed(
        npz_path,
        client_features=client_features,
        server_features=server_features,
        labels=labels,
    )
    client_embedding = project_features_2d(client_features, config)
    server_embedding = project_features_2d(server_features, config)

    paths: Dict[str, str] = {"Representation_Data": str(npz_path.resolve())}
    panels = (
        (client_embedding, "Client Split Representation", "client_features_2d.png"),
        (
            server_embedding,
            "Server Penultimate Representation",
            "server_features_2d.png",
        ),
    )
    for embedding, title, filename in panels:
        figure, axis = plt.subplots(figsize=(8, 6))
        _draw_class_embedding(axis, embedding, labels, title)
        add_class_legend(figure)
        figure.suptitle(f"{experiment_name} - Best Validation Model")
        figure.tight_layout(rect=(0, 0.12, 1, 0.95))
        figure_path = figure_dir / filename
        figure.savefig(figure_path, dpi=220, bbox_inches="tight")
        plt.close(figure)
        paths[title] = str(figure_path.resolve())

    figure, axes = plt.subplots(1, 2, figsize=(15, 6))
    _draw_class_embedding(
        axes[0], client_embedding, labels, "Client Split Representation"
    )
    _draw_class_embedding(
        axes[1], server_embedding, labels, "Server Penultimate Representation"
    )
    add_class_legend(figure)
    figure.suptitle(f"{experiment_name} - Best Model Validation Representations")
    figure.tight_layout(rect=(0, 0.12, 1, 0.94))
    combined_path = figure_dir / "split_representations_2d.png"
    figure.savefig(combined_path, dpi=220, bbox_inches="tight")
    plt.close(figure)
    paths["Combined_2D_Representation"] = str(combined_path.resolve())

    del client_features, server_features, client_embedding, server_embedding, labels
    cleanup_memory()
    return paths


def run_global_round(
    global_client: nn.Module,
    global_server: nn.Module,
    client_loaders: Sequence[DataLoader],
    selected_clients: Sequence[int],
    config: CIFRA10NewConfig,
    device: torch.device,
    learning_rate: float,
) -> Tuple[nn.Module, nn.Module, float]:
    sample_counts = [len(client_loaders[client_id].dataset) for client_id in selected_clients]
    total_samples = max(sum(sample_counts), 1)
    weights = [count / total_samples for count in sample_counts]
    client_accumulator = StateAccumulator()
    server_accumulator = StateAccumulator()
    weighted_loss = 0.0

    global_client.cpu()
    global_server.cpu()
    for client_id, weight in zip(selected_clients, weights):
        local_client = copy.deepcopy(global_client)
        local_server = copy.deepcopy(global_server)
        local_loss = local_sfl_train(
            local_client,
            local_server,
            client_loaders[client_id],
            config,
            device,
            learning_rate,
        )
        local_client.cpu()
        local_server.cpu()
        client_accumulator.add(local_client.state_dict(), weight)
        server_accumulator.add(local_server.state_dict(), weight)
        weighted_loss += local_loss * weight
        del local_client, local_server
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    new_client = client_accumulator.load_into(copy.deepcopy(global_client))
    new_server = server_accumulator.load_into(copy.deepcopy(global_server))
    del client_accumulator, server_accumulator
    return new_client, new_server, weighted_loss


# =============================================================================
# Excel output
# =============================================================================


def experiment_label(distribution: str, alpha: Optional[float]) -> str:
    if distribution == "dirichlet":
        return f"Dirichlet-alpha-{alpha:g}"
    if distribution == "extreme":
        return "Extreme-One-Class-Per-Client"
    return "IID"


def config_table(
    config: CIFRA10NewConfig,
    scenario_name: str,
    distribution: str,
    alpha: Optional[float],
    training_mode: str,
) -> pd.DataFrame:
    values = asdict(config)
    values["client_scenario"] = scenario_name
    values["distribution"] = distribution
    values["dirichlet_alpha"] = alpha
    values["training_mode"] = training_mode
    values["all_clients_participate_by_default"] = config.clients_per_round is None
    values["early_maxpool"] = config.use_first_maxpool
    values["cifar10_data_augmentation"] = True
    values["learning_rate_schedule"] = (
        f"max({config.minimum_lr:g}, "
        f"{config.initial_lr:g}*{config.lr_decay:g}^(round-1))"
    )
    values["actual_unlearning"] = False
    return pd.DataFrame(list(values.items()), columns=["Parameter", "Value"])


def save_excel(
    path: Path,
    config: CIFRA10NewConfig,
    scenario_name: str,
    distribution: str,
    alpha: Optional[float],
    training_mode: str,
    metrics: Sequence[Dict[str, object]],
    client_distribution: pd.DataFrame,
    elapsed_seconds: float,
    best_test_result: Optional[Tuple[float, float, Dict[int, float]]] = None,
    artifact_paths: Optional[Dict[str, str]] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    metric_df = pd.DataFrame(metrics)
    best_row = metric_df.loc[metric_df["Val_Accuracy(%)"].idxmax()]
    test_accuracy: object = "Pending"
    test_loss: object = "Pending"
    if best_test_result is not None:
        test_loss = float(best_test_result[0])
        test_accuracy = float(best_test_result[1])
    summary = pd.DataFrame(
        [
            ("Client Scenario", scenario_name),
            ("Experiment", experiment_label(distribution, alpha)),
            ("Training Mode", training_mode),
            ("Best Epoch", int(best_row["Epoch"])),
            ("Best Validation Accuracy (%)", float(best_row["Val_Accuracy(%)"])),
            ("Best Model Test Loss", test_loss),
            ("Best Model Test Accuracy (%)", test_accuracy),
            ("Elapsed Seconds", float(elapsed_seconds)),
        ],
        columns=["Metric", "Value"],
    )
    if artifact_paths:
        artifact_rows = pd.DataFrame(
            list(artifact_paths.items()), columns=["Metric", "Value"]
        )
        summary = pd.concat([summary, artifact_rows], ignore_index=True)
    configuration = config_table(
        config, scenario_name, distribution, alpha, training_mode
    )

    temporary = path.with_suffix(".tmp.xlsx")
    with pd.ExcelWriter(temporary, engine="openpyxl") as writer:
        metric_df.to_excel(writer, sheet_name="Training_Metrics", index=False)
        client_distribution.to_excel(writer, sheet_name="Client_Distribution", index=False)
        configuration.to_excel(writer, sheet_name="Configuration", index=False)
        summary.to_excel(writer, sheet_name="Summary", index=False)
        if best_test_result is not None:
            test_rows = [
                ("Loss", float(best_test_result[0])),
                ("Accuracy (%)", float(best_test_result[1])),
            ]
            test_rows.extend(
                (f"Class {class_id} Accuracy (%)", float(best_test_result[2][class_id]))
                for class_id in range(10)
            )
            pd.DataFrame(test_rows, columns=["Metric", "Value"]).to_excel(
                writer, sheet_name="Best_Model_Test", index=False
            )
    os.replace(temporary, path)


def metric_row(
    epoch: int,
    learning_rate: float,
    train_loss: float,
    val_result: Tuple[float, float, Dict[int, float]],
    test_result: Optional[Tuple[float, float, Dict[int, float]]] = None,
    stage: str = "Ordinary_Training",
    stage_round: int = 0,
    diagnostics: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    val_loss, val_acc, val_classes = val_result
    row: Dict[str, object] = {
        "Epoch": epoch,
        "Stage": stage,
        "Stage_Round": stage_round,
        "Learning_Rate": learning_rate,
        "Train_Loss": train_loss,
        "Val_Loss": val_loss,
        "Val_Accuracy(%)": val_acc,
    }
    for class_id in range(10):
        row[f"Val_Class_{class_id}(%)"] = val_classes[class_id]
    if test_result is not None:
        test_loss, test_acc, test_classes = test_result
        row["Test_Loss"] = test_loss
        row["Test_Accuracy(%)"] = test_acc
        for class_id in range(10):
            row[f"Test_Class_{class_id}(%)"] = test_classes[class_id]
    if diagnostics:
        row.update(diagnostics)
    return row


# =============================================================================
# Experiment runner
# =============================================================================


def validate_config(config: CIFRA10NewConfig) -> None:
    if config.total_clients <= 0:
        raise ValueError("total_clients must be positive")
    if config.clients_per_round is not None and not 1 <= config.clients_per_round <= config.total_clients:
        raise ValueError("clients_per_round must be in [1, total_clients] or None")
    if str(config.client_sampling).strip().lower() not in {"coverage", "random"}:
        raise ValueError("client_sampling must be 'coverage' or 'random'")
    if not 0.0 < config.train_fraction <= 1.0:
        raise ValueError("train_fraction must be in (0, 1]")
    if not 1 <= config.client_model_layers <= 9:
        raise ValueError("client_model_layers must be in [1, 9]")
    if config.global_rounds <= 0 or config.local_epochs <= 0:
        raise ValueError("global_rounds and local_epochs must be positive")
    if config.initial_lr <= 0.0:
        raise ValueError("initial_lr must be positive")
    if config.minimum_lr <= 0.0 or config.minimum_lr > config.initial_lr:
        raise ValueError("minimum_lr must be in (0, initial_lr]")
    if not 0.0 < config.lr_decay <= 1.0:
        raise ValueError("lr_decay must be in (0, 1]")
    if config.eval_interval <= 0 or config.excel_save_interval <= 0:
        raise ValueError("eval_interval and excel_save_interval must be positive")
    if config.bn_calibration_samples_per_client <= 0:
        raise ValueError("bn_calibration_samples_per_client must be positive")
    if config.bn_calibration_batch_size <= 0:
        raise ValueError("bn_calibration_batch_size must be positive")
    if config.bn_calibration_interval <= 0:
        raise ValueError("bn_calibration_interval must be positive")
    if config.representation_samples_per_class <= 0:
        raise ValueError("representation_samples_per_class must be positive")
    if config.representation_batch_size <= 0:
        raise ValueError("representation_batch_size must be positive")
    if config.representation_pca_components < 2:
        raise ValueError("representation_pca_components must be at least 2")
    if config.representation_tsne_perplexity <= 0:
        raise ValueError("representation_tsne_perplexity must be positive")
    if config.representation_tsne_iterations < 250:
        raise ValueError("representation_tsne_iterations must be at least 250")


def run_training_schedule(
    global_client: nn.Module,
    global_server: nn.Module,
    client_loaders: Sequence[DataLoader],
    calibration_loader: DataLoader,
    val_loader: DataLoader,
    client_distribution: pd.DataFrame,
    sampler: CoverageClientSampler,
    metrics: List[Dict[str, object]],
    config: CIFRA10NewConfig,
    scenario_name: str,
    distribution: str,
    alpha: Optional[float],
    training_mode: str,
    output_path: Path,
    best_checkpoint_path: Path,
    start_time: float,
    device: torch.device,
) -> Tuple[nn.Module, nn.Module, int, float]:
    """Run ordinary data-size-weighted FedAvg training."""

    best_metric = max(metrics, key=lambda row: float(row["Val_Accuracy(%)"]))
    best_epoch = int(best_metric["Epoch"])
    best_val_accuracy = float(best_metric["Val_Accuracy(%)"])

    def record_round(
        epoch: int,
        stage: str,
        stage_round: int,
        learning_rate: float,
        train_loss: float,
        epoch_start: float,
        diagnostics: Optional[Dict[str, object]] = None,
    ) -> None:
        nonlocal best_epoch, best_val_accuracy
        val_result = evaluate(global_client, global_server, val_loader, device)
        global_client.cpu()
        global_server.cpu()
        metrics.append(
            metric_row(
                epoch,
                learning_rate,
                train_loss,
                val_result,
                stage=stage,
                stage_round=stage_round,
                diagnostics=diagnostics,
            )
        )
        if float(val_result[1]) > best_val_accuracy:
            best_epoch = int(epoch)
            best_val_accuracy = float(val_result[1])
            best_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "client_model": global_client.state_dict(),
                    "server_model": global_server.state_dict(),
                    "config": asdict(config),
                    "distribution": distribution,
                    "alpha": alpha,
                    "training_mode": training_mode,
                    "best_epoch": best_epoch,
                    "best_validation_accuracy": best_val_accuracy,
                },
                best_checkpoint_path,
            )
            print(
                f"  Best model updated: epoch={best_epoch}, "
                f"val={best_val_accuracy:.2f}%"
            )
        print(
            f"Epoch {epoch:3d}/{config.global_rounds}: stage={stage} "
            f"lr={learning_rate:.6f} train_loss={train_loss:.4f} "
            f"val={val_result[1]:.2f}% "
            f"time={time.time() - epoch_start:.1f}s"
        )

    def save_progress(epoch: int) -> None:
        if epoch % config.excel_save_interval == 0 or epoch == config.global_rounds:
            save_excel(
                output_path,
                config,
                scenario_name,
                distribution,
                alpha,
                training_mode,
                metrics,
                client_distribution,
                time.time() - start_time,
            )

    if training_mode != "ordinary":
        raise ValueError(f"Unknown training mode: {training_mode}")

    cumulative_updates = 0
    for epoch in range(1, config.global_rounds + 1):
        epoch_start = time.time()
        learning_rate = multiplicative_learning_rate(epoch, config)
        selected_clients = sampler.sample()
        update_counts = client_update_counts(client_loaders, selected_clients, config)
        cumulative_updates += sum(update_counts)
        global_client, global_server, train_loss = run_global_round(
            global_client,
            global_server,
            client_loaders,
            selected_clients,
            config,
            device,
            learning_rate,
        )
        calibrated_samples = 0
        if (
            config.recalibrate_batchnorm_after_fedavg
            and epoch % config.bn_calibration_interval == 0
        ):
            calibrated_samples = recalibrate_split_batchnorm(
                global_client,
                global_server,
                calibration_loader,
                device,
            )
        if epoch % config.eval_interval == 0 or epoch == config.global_rounds:
            record_round(
                epoch,
                "Ordinary_Training",
                epoch,
                learning_rate,
                train_loss,
                epoch_start,
                {
                    "Selected_Clients": str(selected_clients),
                    "BN_Calibration_Samples": calibrated_samples,
                    "Local_Update_Mode": 'epoch' if config.single_local_update_per_epoch else 'batch',
                    "Optimizer_Steps_Per_Client_Min": min(update_counts),
                    "Optimizer_Steps_Per_Client_Max": max(update_counts),
                    "Total_Client_Update_Steps": sum(update_counts),
                    "Cumulative_Client_Update_Steps": cumulative_updates,
                },
            )
        save_progress(epoch)

    return global_client, global_server, best_epoch, best_val_accuracy


def run_one_experiment(
    config: CIFRA10NewConfig,
    scenario_name: str,
    distribution: str,
    alpha: Optional[float],
    training_mode: str,
    run_dir: Path,
    generate_plots: bool = True,
) -> Dict[str, object]:
    set_seed(config.seed)
    device = get_device(config)
    label = experiment_label(distribution, alpha)
    training_slug = f"Ordinary{config.global_rounds}"
    output_path = run_dir / (
        f"CIFRA10-NEW-{scenario_name}-{training_slug}-{label}.xlsx"
    )
    artifact_dir = output_path.with_suffix("").with_name(
        output_path.stem + "_artifacts"
    )
    best_checkpoint_path = artifact_dir / "checkpoints" / "best_model.pt"
    print("\n" + "=" * 100)
    print(f"CIFRA10-NEW: {scenario_name} / {training_slug} / {label}")
    print(
        f"Device: {device}; total clients: {config.total_clients}; "
        f"clients per round: {config.clients_per_round or config.total_clients}; "
        f"sampling: {config.client_sampling}; rounds: {config.global_rounds}"
    )
    print(
        f"Split: client stages={config.client_model_layers}, "
        f"server stages={10 - config.client_model_layers}; norm={config.norm_type}"
    )
    print("=" * 100)

    start_time = time.time()
    (
        calibration_loader,
        client_loaders,
        val_loader,
        test_loader,
        client_distribution,
    ) = build_data(config, distribution, alpha)
    print("\nClient class distribution:")
    print(client_distribution.to_string(index=False))

    global_client, global_server = build_split_resnet18(config)
    parameter_hash = initial_parameter_hash((global_client, global_server))
    partition_description = {
        'train': [list(map(int, dl.dataset.indices)) for dl in client_loaders],
        'validation': list(map(int, val_loader.dataset.indices)),
    }
    partition_hash = hashlib.sha256(json.dumps(partition_description, sort_keys=True).encode('utf-8')).hexdigest()
    artifact_dir.mkdir(parents=True, exist_ok=True)
    (artifact_dir / 'data_indices.json').write_text(json.dumps(partition_description), encoding='utf-8')
    (artifact_dir / 'initialization.json').write_text(json.dumps({
        'seed': config.seed, 'trainable_parameter_sha256': parameter_hash,
        'partition_sha256': partition_hash,
        'note': 'Parameter hash excludes BN-only buffers; matches across BN/GN controls.'
    }, indent=2), encoding='utf-8')
    clients_per_round = config.clients_per_round or config.total_clients
    sampler = CoverageClientSampler(
        config.total_clients,
        clients_per_round,
        config.seed + 1000,
        mode=config.client_sampling,
    )
    metrics: List[Dict[str, object]] = []

    val_result = evaluate(global_client, global_server, val_loader, device)
    global_client.cpu()
    global_server.cpu()
    metrics.append(
        metric_row(
            0,
            0.0,
            float("nan"),
            val_result,
            stage="Initialization",
            stage_round=0,
        )
    )
    best_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "client_model": global_client.state_dict(),
            "server_model": global_server.state_dict(),
            "config": asdict(config),
            "distribution": distribution,
            "alpha": alpha,
            "training_mode": training_mode,
            "best_epoch": 0,
            "best_validation_accuracy": float(val_result[1]),
        },
        best_checkpoint_path,
    )
    print(f"Epoch 0: val={val_result[1]:.2f}%")

    global_client, global_server, best_epoch, best_val_accuracy = run_training_schedule(
        global_client,
        global_server,
        client_loaders,
        calibration_loader,
        val_loader,
        client_distribution,
        sampler,
        metrics,
        config,
        scenario_name,
        distribution,
        alpha,
        training_mode,
        output_path,
        best_checkpoint_path,
        start_time,
        device,
    )

    try:
        checkpoint = torch.load(
            best_checkpoint_path, map_location="cpu", weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(best_checkpoint_path, map_location="cpu")
    global_client.load_state_dict(checkpoint["client_model"], strict=True)
    global_server.load_state_dict(checkpoint["server_model"], strict=True)
    del checkpoint

    best_test_result = evaluate(
        global_client, global_server, test_loader, device
    )
    global_client.cpu()
    global_server.cpu()
    print(
        f"Best model test: epoch={best_epoch}, val={best_val_accuracy:.2f}%, "
        f"test={best_test_result[1]:.2f}%"
    )

    artifact_paths = {
        "Best_Model_Checkpoint": str(best_checkpoint_path.resolve())
    }
    if generate_plots:
        artifact_paths.update(save_best_model_representations(
            global_client,
            global_server,
            val_loader,
            config,
            artifact_dir,
            f"CIFRA10-NEW {label}",
            device,
        ))
    save_excel(
        output_path,
        config,
        scenario_name,
        distribution,
        alpha,
        training_mode,
        metrics,
        client_distribution,
        time.time() - start_time,
        best_test_result=best_test_result,
        artifact_paths=artifact_paths,
    )

    result = {
        "Client_Scenario": scenario_name,
        "Total_Clients": config.total_clients,
        "Clients_Per_Round": clients_per_round,
        "Client_Sampling": config.client_sampling,
        "Training_Mode": training_mode,
        "Status": "COMPLETED",
        "Norm": config.norm_type,
        "Update_Mode": 'epoch' if config.single_local_update_per_epoch else 'batch',
        "Initial_LR": config.initial_lr,
        "Global_Rounds": config.global_rounds,
        "Split": config.client_model_layers,
        "Seed": config.seed,
        "BN_Recalibration": config.recalibrate_batchnorm_after_fedavg,
        "Initial_Parameter_SHA256": parameter_hash,
        "Partition_SHA256": partition_hash,
        "Total_Client_Update_Steps": metrics[-1].get('Cumulative_Client_Update_Steps', 0),
        "Final_Val_Accuracy(%)": float(metrics[-1]['Val_Accuracy(%)']),
        "Final_Train_Loss": float(metrics[-1]['Train_Loss']),
        "Final_Val_Loss": float(metrics[-1]['Val_Loss']),
        "Last_50_Val_Mean(%)": float(np.mean([row['Val_Accuracy(%)'] for row in metrics[1:][-50:]])),
        "Best_Is_Initialization": best_epoch == 0,
        "Elapsed_Seconds": time.time() - start_time,
        "Distribution": label,
        "Best_Epoch": int(best_epoch),
        "Best_Val_Accuracy(%)": float(best_val_accuracy),
        "Best_Model_Test_Accuracy(%)": float(best_test_result[1]),
        "Best_Model": str(best_checkpoint_path.resolve()),
        "Representation_Figure": artifact_paths.get("Combined_2D_Representation", "N/A"),
        "Excel": str(output_path.resolve()),
    }

    del (
        global_client,
        global_server,
        calibration_loader,
        client_loaders,
        val_loader,
        test_loader,
    )
    cleanup_memory()
    return result


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiments', nargs='+', choices=list('ABCDEFG'),
                        help='Default: all seven groups. Example: --experiments B D E')
    parser.add_argument('--rounds', type=int, default=CONFIG.global_rounds)
    parser.add_argument('--seed', type=int, default=CONFIG.seed)
    parser.add_argument('--output', type=Path, default=Path(CONFIG.output_root))
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--skip-plots', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    options = parser.parse_args()
    config = replace(CONFIG, global_rounds=options.rounds, seed=options.seed,
                     output_root=str(options.output), use_gpu=CONFIG.use_gpu and not options.cpu)
    experiment_plan = build_experiment_plan(config)
    if options.experiments:
        if len(set(options.experiments)) != len(options.experiments):
            parser.error('Experiment IDs must be unique')
        experiment_plan = [row for row in experiment_plan if row[0][0] in options.experiments]
    plan_rows = []
    for name, cfg, distribution, alpha, training_mode in experiment_plan:
        validate_config(cfg)
        plan_rows.append({'experiment': name, 'distribution': distribution, 'alpha': alpha,
                          'training_mode': training_mode, 'config': asdict(cfg)})
        print(f'{name}: {cfg.global_rounds} rounds; norm={cfg.norm_type}; lr={cfg.initial_lr}; '
              f'update={"epoch" if cfg.single_local_update_per_epoch else "batch"}; '
              f'distribution={distribution}; alpha={alpha}; seed={cfg.seed}; split={cfg.client_model_layers}', flush=True)
    print('A vs B: normalization; B/C/D: LR; B vs E and C vs F: update frequency; E vs G: distribution.')
    print('Optimizer state resets per client per round. Epoch-update groups have no accumulated momentum.')
    print(f'All groups: early maxpool={config.use_first_maxpool}; split and decay follow CONFIG; validation-only model selection.')
    if options.dry_run:
        return
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    run_dir = options.output / f'run_{timestamp}'
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / 'experiment_plan.json').write_text(
        json.dumps(plan_rows, indent=2), encoding='utf-8')
    print(f'Output: {run_dir.resolve()}', flush=True)
    results = []
    for index, (name, cfg, distribution, alpha, training_mode) in enumerate(experiment_plan, 1):
        print(f'\\nExperiment {index}/{len(experiment_plan)}: {name}', flush=True)
        try:
            result = run_one_experiment(cfg, name, distribution, alpha, training_mode,
                                        run_dir, generate_plots=not options.skip_plots)
        except Exception as exc:
            result = {'Client_Scenario': name, 'Status': 'FAILED', 'Error': str(exc),
                      'Norm': cfg.norm_type, 'Initial_LR': cfg.initial_lr,
                      'Global_Rounds': cfg.global_rounds, 'Seed': cfg.seed,
                      'Distribution': experiment_label(distribution, alpha)}
            (run_dir / (name + '_error.txt')).write_text(traceback.format_exc(), encoding='utf-8')
            print(f'FAILED {name}: {exc}; continuing with the remaining groups', flush=True)
        finally:
            cleanup_memory()
        results.append(result)
        pd.DataFrame(results).to_excel(run_dir / 'CIFRA10-NEW-Batch-Summary.xlsx', index=False)
    print(pd.DataFrame(results).to_string(index=False))
    print(f'Results: {run_dir.resolve()}')
    if any(row['Status'] == 'FAILED' for row in results):
        raise SystemExit('Some experiments failed; see the batch summary and *_error.txt files.')



if __name__ == "__main__":
    main()
