"""CIFAR-100 backend for the reusable initial-model training pipeline.

This module deliberately keeps the CIFAR-100 model and partitions separate
from CIFRA10-NEW.py so existing CIFAR-10 experiments retain their architecture
and allocation semantics.
"""
from typing import Callable, List, Tuple

import numpy as np
import torch
from torch import nn
from torchvision import models, transforms


from . import cifar10_backend as _shared
CIFAR100NewConfig = _shared.CIFRA10NewConfig
StateAccumulator = _shared.StateAccumulator
set_seed = _shared.set_seed
stratified_train_validation_indices = _shared.stratified_train_validation_indices
partition_iid = _shared.partition_iid
validate_partition = _shared.validate_partition
run_global_round = _shared.run_global_round


CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)


def build_transforms() -> Tuple[transforms.Compose, transforms.Compose]:
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
    ])
    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
    ])
    return train_transform, eval_transform


def _group_norm_factory(groups: int) -> Callable[[int], nn.Module]:
    def build(channels: int) -> nn.Module:
        selected = min(groups, channels)
        while channels % selected != 0:
            selected -= 1
        return nn.GroupNorm(selected, channels)
    return build


def _norm_factory(config: CIFAR100NewConfig) -> Callable[[int], nn.Module]:
    mode = config.norm_type.strip().lower()
    if mode == "batchnorm":
        return nn.BatchNorm2d
    if mode == "groupnorm":
        return _group_norm_factory(config.group_norm_groups)
    raise ValueError("norm_type must be 'groupnorm' or 'batchnorm'")


def _initialize(module: nn.Module) -> None:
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


class CIFAR100Client(nn.Module):
    def __init__(self, backbone: nn.Module, client_model_layers: int):
        super().__init__()
        if not 1 <= client_model_layers <= 9:
            raise ValueError("client_model_layers must be in [1, 9]")
        self.client_model_layers = int(client_model_layers)
        self.conv1 = backbone.conv1
        self.norm1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        blocks = (list(backbone.layer1) + list(backbone.layer2)
                  + list(backbone.layer3) + list(backbone.layer4))
        self.blocks = nn.ModuleList(blocks[:self.client_model_layers - 1])

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        outputs = self.relu(self.norm1(self.conv1(inputs)))
        outputs = self.maxpool(outputs)
        for block in self.blocks:
            outputs = block(outputs)
        return outputs


class CIFAR100Server(nn.Module):
    def __init__(self, backbone: nn.Module, client_model_layers: int):
        super().__init__()
        if not 1 <= client_model_layers <= 9:
            raise ValueError("client_model_layers must be in [1, 9]")
        self.client_model_layers = int(client_model_layers)
        blocks = (list(backbone.layer1) + list(backbone.layer2)
                  + list(backbone.layer3) + list(backbone.layer4))
        self.blocks = nn.ModuleList(blocks[self.client_model_layers - 1:])
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = backbone.fc

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        outputs = inputs
        for block in self.blocks:
            outputs = block(outputs)
        outputs = self.avgpool(outputs)
        return self.fc(torch.flatten(outputs, 1))


def build_split_resnet18(config: CIFAR100NewConfig):
    norm_layer = _norm_factory(config)
    try:
        backbone = models.resnet18(weights=None, norm_layer=norm_layer)
    except TypeError:
        backbone = models.resnet18(pretrained=False, norm_layer=norm_layer)
    backbone.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    backbone.maxpool = (nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
                        if config.use_first_maxpool else nn.Identity())
    backbone.fc = nn.Linear(512, 100)
    _initialize(backbone)
    return (CIFAR100Client(backbone, config.client_model_layers),
            CIFAR100Server(backbone, config.client_model_layers))


def _class_indices(train_indices, labels, class_id, rng):
    indices = np.asarray(train_indices, dtype=np.int64)
    labels_np = np.asarray(labels, dtype=np.int64)
    selected = indices[labels_np[indices] == class_id].copy()
    rng.shuffle(selected)
    return selected


def partition_semi_iid(train_indices, labels, total_clients, seed):
    """Keep class 0 at client 0; split classes 1-99 evenly over all clients."""
    if total_clients != 10:
        raise ValueError("The CIFAR-100 semi-IID protocol requires 10 clients")
    rng = np.random.RandomState(seed)
    buckets: List[List[int]] = [[] for _ in range(total_clients)]
    buckets[0].extend(_class_indices(train_indices, labels, 0, rng).tolist())
    for class_id in range(1, 100):
        chunks = np.array_split(_class_indices(train_indices, labels, class_id, rng), total_clients)
        for client_id, chunk in enumerate(chunks):
            buckets[client_id].extend(chunk.tolist())
    for bucket in buckets:
        rng.shuffle(bucket)
    return buckets, {"forget_classes": [0], "allocation": "class0_only_client0; classes1-99_iid"}


def partition_mix_class(train_indices, labels, total_clients, seed):
    """Keep class 0 at client 0; randomly share each other class among clients."""
    if total_clients != 10:
        raise ValueError("The CIFAR-100 mix-class protocol requires 10 clients")
    rng = np.random.RandomState(seed)
    buckets: List[List[int]] = [[] for _ in range(total_clients)]
    holders_by_class = {0: [0]}
    buckets[0].extend(_class_indices(train_indices, labels, 0, rng).tolist())
    for class_id in range(1, 100):
        holder_count = int(rng.randint(2, 7))
        holders = sorted(rng.choice(total_clients, size=holder_count, replace=False).tolist())
        holders_by_class[class_id] = holders
        chunks = np.array_split(_class_indices(train_indices, labels, class_id, rng), holder_count)
        for client_id, chunk in zip(holders, chunks):
            buckets[client_id].extend(chunk.tolist())
    for bucket in buckets:
        rng.shuffle(bucket)
    return buckets, {"forget_classes": [0], "class_holders": holders_by_class,
                     "allocation": "class0_only_client0; classes1-99_randomly_shared"}


def partition_extreme_ten_classes(train_indices, labels, total_clients, seed):
    """Assign ten disjoint CIFAR-100 classes to each of ten clients."""
    if total_clients != 10:
        raise ValueError("The CIFAR-100 extreme Non-IID protocol requires 10 clients")
    rng = np.random.RandomState(seed)
    buckets: List[List[int]] = [[] for _ in range(total_clients)]
    for class_id in range(100):
        buckets[class_id // 10].extend(_class_indices(train_indices, labels, class_id, rng).tolist())
    for bucket in buckets:
        rng.shuffle(bucket)
    return buckets, {"forget_classes": list(range(10)),
                     "client_classes": {i: list(range(i * 10, i * 10 + 10)) for i in range(10)}}


def _rebalance_minimum_samples(buckets, minimum_samples, rng):
    if minimum_samples <= 0:
        return
    if sum(map(len, buckets)) < minimum_samples * len(buckets):
        raise ValueError("dirichlet_min_samples is too large for the dataset")
    while min(map(len, buckets)) < minimum_samples:
        receiver = min(range(len(buckets)), key=lambda i: len(buckets[i]))
        donor = max(range(len(buckets)), key=lambda i: len(buckets[i]))
        move_count = min(len(buckets[donor]) - minimum_samples,
                         minimum_samples - len(buckets[receiver]))
        if move_count <= 0:
            raise RuntimeError("Unable to rebalance Dirichlet client partitions")
        rng.shuffle(buckets[donor])
        buckets[receiver].extend(buckets[donor][-move_count:])
        del buckets[donor][-move_count:]


def partition_dirichlet(train_indices, labels, total_clients, alpha, minimum_samples, seed):
    if alpha <= 0:
        raise ValueError("Dirichlet alpha must be positive")
    rng = np.random.RandomState(seed)
    buckets: List[List[int]] = [[] for _ in range(total_clients)]
    for class_id in range(100):
        class_ids = _class_indices(train_indices, labels, class_id, rng)
        proportions = rng.dirichlet(np.full(total_clients, alpha, dtype=np.float64))
        counts = rng.multinomial(len(class_ids), proportions)
        offset = 0
        for client_id, count in enumerate(counts.tolist()):
            buckets[client_id].extend(class_ids[offset:offset + count].tolist())
            offset += count
    _rebalance_minimum_samples(buckets, minimum_samples, rng)
    for bucket in buckets:
        rng.shuffle(bucket)
    return buckets

