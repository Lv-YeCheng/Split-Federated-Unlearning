# model_initiation.py
# -*- coding: utf-8 -*-
"""
Created on Thu Aug 27 10:09:20 2020

@author: user
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torch.optim as optim
from torchvision import datasets, transforms


MODEL_SPLIT_STAGE_NAMES = {
    'mnist': ('conv1', 'conv2', 'fc1', 'fc2'),
    'cifar10': (
        'stem',
        'layer1.block1',
        'layer1.block2',
        'layer2.block1',
        'layer2.block2',
        'layer3.block1',
        'layer3.block2',
        'layer4.block1',
        'layer4.block2',
        'classifier',
    ),
}

DEFAULT_CLIENT_MODEL_LAYERS = {
    'mnist': 2,
    'cifar10': 2,
}


def resolve_client_model_layers(data_name, client_model_layers=None):
    """Validate and normalize the number of stages assigned to the client."""
    data_name = str(data_name).strip().lower()
    if data_name not in MODEL_SPLIT_STAGE_NAMES:
        return client_model_layers

    if client_model_layers in (None, 'default'):
        client_model_layers = DEFAULT_CLIENT_MODEL_LAYERS[data_name]
    if isinstance(client_model_layers, bool):
        raise ValueError("client_model_layers must be an integer, not a bool")

    try:
        normalized = int(client_model_layers)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"For {data_name}, client_model_layers must be an integer; got {client_model_layers!r}"
        ) from exc

    if isinstance(client_model_layers, float) and not client_model_layers.is_integer():
        raise ValueError(
            f"For {data_name}, client_model_layers must be an integer; got {client_model_layers!r}"
        )

    total_stages = len(MODEL_SPLIT_STAGE_NAMES[data_name])
    if not 1 <= normalized < total_stages:
        raise ValueError(
            f"For {data_name}, client_model_layers must be in [1, {total_stages - 1}]; "
            f"got {normalized}. The client and server must each have at least one stage."
        )
    return normalized


def get_model_split_description(data_name, client_model_layers=None):
    """Describe the current client/server split."""
    data_name = str(data_name).strip().lower()
    if data_name not in MODEL_SPLIT_STAGE_NAMES:
        return f"{data_name}: using a fixed model split"
    split = resolve_client_model_layers(data_name, client_model_layers)
    stages = MODEL_SPLIT_STAGE_NAMES[data_name]
    return (
        f"{data_name}: client has {split}/{len(stages)} stages {list(stages[:split])}; "
        f"server has {len(stages) - split}/{len(stages)} stages {list(stages[split:])}"
    )




def model_init(data_name, mode='full', client_model_layers=None):
    """Build a full model or one of its split endpoints.
    ;; data_name selects the dataset architecture. mode is full, client, or server.
    client_model_layers counts logical client stages: 1-3 for MNIST and 1-9 for CIFAR-10.
    None or default uses the historical split at stage 2."""
    data_name = str(data_name).strip().lower()
    if mode == 'full':
        if (data_name == 'mnist'):
            model = Net_mnist()
        elif (data_name == 'cifar10'):
            model = CIFAR10_ResNet18_full()
        elif (data_name == 'purchase'):
            model = Net_purchase()
        elif (data_name == 'adult'):
            model = Net_adult()
        return model
    elif mode == 'client':
        if data_name == 'mnist':
            return Net_mnist_client(resolve_client_model_layers(data_name, client_model_layers))
        elif data_name == 'cifar10':
            return CIFAR10_ResNet18_client(resolve_client_model_layers(data_name, client_model_layers))
        elif data_name == 'purchase':
            return Net_purchase_client()
        elif data_name == 'adult':
            return Net_adult_client()
    elif mode == 'server':
        if data_name == 'mnist':
            return Net_mnist_server(resolve_client_model_layers(data_name, client_model_layers))
        elif data_name == 'cifar10':
            return CIFAR10_ResNet18_server(resolve_client_model_layers(data_name, client_model_layers))
        elif data_name == 'purchase':
            return Net_purchase_server()
        elif data_name == 'adult':
            return Net_adult_server()


# MNIST models
class Net_mnist(nn.Module):
    def __init__(self):
        super(Net_mnist, self).__init__()
        self.conv1 = nn.Conv2d(1, 20, 5, 1)
        self.conv2 = nn.Conv2d(20, 50, 5, 1)
        self.fc1 = nn.Linear(4 * 4 * 50, 500)
        self.fc2 = nn.Linear(500, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2, 2)
        x = x.view(-1, 4 * 4 * 50)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class Net_mnist_client(nn.Module):
    """MNIST client with one, two, or three stages."""

    def __init__(self, client_model_layers=2):
        super(Net_mnist_client, self).__init__()
        self.client_model_layers = resolve_client_model_layers('mnist', client_model_layers)
        self.conv1 = nn.Conv2d(1, 20, 5, 1)
        if self.client_model_layers >= 2:
            self.conv2 = nn.Conv2d(20, 50, 5, 1)
        if self.client_model_layers >= 3:
            self.fc1 = nn.Linear(4 * 4 * 50, 500)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2, 2)
        if self.client_model_layers >= 2:
            x = F.relu(self.conv2(x))
            x = F.max_pool2d(x, 2, 2)
        if self.client_model_layers >= 3:
            x = torch.flatten(x, 1)
            x = F.relu(self.fc1(x))
        return x


class Net_mnist_server(nn.Module):
    """MNIST server containing the stages not assigned to the client."""

    def __init__(self, client_model_layers=2):
        super(Net_mnist_server, self).__init__()
        self.client_model_layers = resolve_client_model_layers('mnist', client_model_layers)
        if self.client_model_layers < 2:
            self.conv2 = nn.Conv2d(20, 50, 5, 1)
        if self.client_model_layers < 3:
            self.fc1 = nn.Linear(4 * 4 * 50, 500)
        self.fc2 = nn.Linear(500, 10)

    def forward(self, x):
        if self.client_model_layers < 2:
            x = F.relu(self.conv2(x))
            x = F.max_pool2d(x, 2, 2)
        if self.client_model_layers < 3:
            x = torch.flatten(x, 1)
            x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


# CIFAR-10 ResNet-18 models

# Full ResNet-18 for comparison.
class CIFAR10_ResNet18_full(nn.Module):
    """Unsplit CIFAR-10 ResNet-18."""

    def __init__(self):
        super(CIFAR10_ResNet18_full, self).__init__()

        self.model = models.resnet18(weights=None)

        # Adapt the input layer for CIFAR-10.
        self.model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.model.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Use a 10-class output layer.
        self.model.fc = nn.Linear(512, 10)

        self._initialize_weights()

    def _initialize_weights(self):
        nn.init.kaiming_normal_(self.model.conv1.weight, mode='fan_out', nonlinearity='relu')
        nn.init.normal_(self.model.fc.weight, 0, 0.01)
        nn.init.constant_(self.model.fc.bias, 0)

    def forward(self, x):
        return self.model(x)


def _new_cifar10_resnet18():
    try:
        return models.resnet18(weights=None)
    except TypeError:
        return models.resnet18(pretrained=False)


class CIFAR10_ResNet18_client(nn.Module):
    """CIFAR-10 ResNet-18 client split at BasicBlock boundaries."""

    def __init__(self, client_model_layers=2):
        super(CIFAR10_ResNet18_client, self).__init__()
        self.client_model_layers = resolve_client_model_layers('cifar10', client_model_layers)
        resnet = _new_cifar10_resnet18()

        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        # Match CIFRA10-NEW's CIFAR stem without early spatial downsampling.
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        if self.client_model_layers >= 2:
            self.layer1_block1 = resnet.layer1[0]
        if self.client_model_layers >= 3:
            self.layer1_block2 = resnet.layer1[1]
        if self.client_model_layers >= 4:
            self.layer2_block1 = resnet.layer2[0]
        if self.client_model_layers >= 5:
            self.layer2_block2 = resnet.layer2[1]
        if self.client_model_layers >= 6:
            self.layer3_block1 = resnet.layer3[0]
        if self.client_model_layers >= 7:
            self.layer3_block2 = resnet.layer3[1]
        if self.client_model_layers >= 8:
            self.layer4_block1 = resnet.layer4[0]
        if self.client_model_layers >= 9:
            self.layer4_block2 = resnet.layer4[1]

        nn.init.kaiming_normal_(self.conv1.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        if self.client_model_layers >= 2:
            x = self.layer1_block1(x)
        if self.client_model_layers >= 3:
            x = self.layer1_block2(x)
        if self.client_model_layers >= 4:
            x = self.layer2_block1(x)
        if self.client_model_layers >= 5:
            x = self.layer2_block2(x)
        if self.client_model_layers >= 6:
            x = self.layer3_block1(x)
        if self.client_model_layers >= 7:
            x = self.layer3_block2(x)
        if self.client_model_layers >= 8:
            x = self.layer4_block1(x)
        if self.client_model_layers >= 9:
            x = self.layer4_block2(x)
        return x


class CIFAR10_ResNet18_server(nn.Module):
    """CIFAR-10 ResNet-18 server split at BasicBlock boundaries."""

    def __init__(self, client_model_layers=2):
        super(CIFAR10_ResNet18_server, self).__init__()
        self.client_model_layers = resolve_client_model_layers('cifar10', client_model_layers)
        resnet = _new_cifar10_resnet18()

        if self.client_model_layers < 2:
            self.layer1_block1 = resnet.layer1[0]
        if self.client_model_layers < 3:
            self.layer1_block2 = resnet.layer1[1]
        if self.client_model_layers < 4:
            self.layer2_block1 = resnet.layer2[0]
        if self.client_model_layers < 5:
            self.layer2_block2 = resnet.layer2[1]
        if self.client_model_layers < 6:
            self.layer3_block1 = resnet.layer3[0]
        if self.client_model_layers < 7:
            self.layer3_block2 = resnet.layer3[1]
        if self.client_model_layers < 8:
            self.layer4_block1 = resnet.layer4[0]
        if self.client_model_layers < 9:
            self.layer4_block2 = resnet.layer4[1]
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, 10)
        nn.init.normal_(self.fc.weight, 0, 0.01)
        nn.init.constant_(self.fc.bias, 0)

    def forward(self, x):
        if self.client_model_layers < 2:
            x = self.layer1_block1(x)
        if self.client_model_layers < 3:
            x = self.layer1_block2(x)
        if self.client_model_layers < 4:
            x = self.layer2_block1(x)
        if self.client_model_layers < 5:
            x = self.layer2_block2(x)
        if self.client_model_layers < 6:
            x = self.layer3_block1(x)
        if self.client_model_layers < 7:
            x = self.layer3_block2(x)
        if self.client_model_layers < 8:
            x = self.layer4_block1(x)
        if self.client_model_layers < 9:
            x = self.layer4_block2(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


# Variant 1: split after max pooling (smallest client).
class CIFAR10_ResNet18_v1_client(nn.Module):
    """Split after the first pooling layer."""

    def __init__(self):
        super(CIFAR10_ResNet18_v1_client, self).__init__()

        try:
            resnet = models.resnet18(weights=None)
        except TypeError:
            resnet = models.resnet18(pretrained=False)

        # Adapt the stem to CIFAR-10's 32x32 inputs.
        # kernel_size=3, stride=1, padding=1 preserves 32x32 spatial dimensions.
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool  # Keep the pooling layer on the client.

        # Initialize model weights.
        self._initialize_weights()

    def _initialize_weights(self):
        nn.init.kaiming_normal_(self.conv1.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x):
        # Input: [batch, 3, 32, 32]
        x = self.conv1(x)  # -> [batch, 64, 32, 32]
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)  # Output after the first pooling layer: [batch, 64, 16, 16]

        return x


class CIFAR10_ResNet18_v1_server(nn.Module):
    """Server endpoint for split variant 1."""

    def __init__(self):
        super(CIFAR10_ResNet18_v1_server, self).__init__()

        try:
            resnet = models.resnet18(weights=None)
        except TypeError:
            resnet = models.resnet18(pretrained=False)

        # The server contains all residual blocks.
        self.layer1 = resnet.layer1  # This includes layer1.
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4

        # Adaptive average pooling.
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # Set the classifier to 10 outputs.
        self.fc = nn.Linear(512, 10)

        self._initialize_weights()

    def _initialize_weights(self):
        nn.init.normal_(self.fc.weight, 0, 0.01)
        nn.init.constant_(self.fc.bias, 0)

    def forward(self, x):
        # Input after client max pooling: [batch, 64, 16, 16]
        x = self.layer1(x)  # -> [batch, 64, 16, 16]
        x = self.layer2(x)  # -> [batch, 128, 8, 8]
        x = self.layer3(x)  # -> [batch, 256, 4, 4]
        x = self.layer4(x)  # -> [batch, 512, 2, 2]

        x = self.avgpool(x)  # -> [batch, 512, 1, 1]
        x = torch.flatten(x, 1)
        x = self.fc(x)  # -> [batch, 10]

        return x


# Variant 2: split after the first residual block.
class CIFAR10_ResNet18_v2_client(nn.Module):
    """Split after the first residual block."""

    def __init__(self):
        super(CIFAR10_ResNet18_v2_client, self).__init__()

        try:
            resnet = models.resnet18(weights=None)
        except TypeError:
            resnet = models.resnet18(pretrained=False)

        # Adapt the input layer.
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool

        # Keep only the first BasicBlock of layer1.
        self.layer1_block1 = resnet.layer1[0]  # First residual block.

        self._initialize_weights()

    def _initialize_weights(self):
        nn.init.kaiming_normal_(self.conv1.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x):
        # Input: [batch, 3, 32, 32]
        x = self.conv1(x)  # -> [batch, 64, 32, 32]
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)  # -> [batch, 64, 16, 16]
        x = self.layer1_block1(x)  # Output after the first residual block: [batch, 64, 16, 16]

        return x


class CIFAR10_ResNet18_v2_server(nn.Module):
    """Server endpoint for split variant 2."""

    def __init__(self):
        super(CIFAR10_ResNet18_v2_server, self).__init__()

        try:
            resnet = models.resnet18(weights=None)
        except TypeError:
            resnet = models.resnet18(pretrained=False)

        # The server starts at the second residual block of layer1.
        # layer1[1] is the second residual block.
        self.layer1_block2 = resnet.layer1[1]  # Second residual block of layer1.
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, 10)

        self._initialize_weights()

    def _initialize_weights(self):
        nn.init.normal_(self.fc.weight, 0, 0.01)
        nn.init.constant_(self.fc.bias, 0)

    def forward(self, x):
        # Input after the client's first residual block: [batch, 64, 16, 16]
        x = self.layer1_block2(x)  # Output after the second residual block: [batch, 64, 16, 16]
        x = self.layer2(x)  # -> [batch, 128, 8, 8]
        x = self.layer3(x)  # -> [batch, 256, 4, 4]
        x = self.layer4(x)  # -> [batch, 512, 2, 2]

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x


# Variant 3: split after layer1 (largest client of the three).
class CIFAR10_ResNet18_v3_client(nn.Module):
    """Split after layer1."""

    def __init__(self):
        super(CIFAR10_ResNet18_v3_client, self).__init__()

        try:
            resnet = models.resnet18(weights=None)
        except TypeError:
            resnet = models.resnet18(pretrained=False)

        # Adapt the input layer.
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool

        # Include all of layer1 (two residual blocks).
        self.layer1 = resnet.layer1

        self._initialize_weights()

    def _initialize_weights(self):
        nn.init.kaiming_normal_(self.conv1.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x):
        # Input: [batch, 3, 32, 32]
        x = self.conv1(x)  # -> [batch, 64, 32, 32]
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)  # -> [batch, 64, 16, 16]
        x = self.layer1(x)  # Output after layer1: [batch, 64, 16, 16]

        return x


class CIFAR10_ResNet18_v3_server(nn.Module):
    """Server endpoint for split variant 3."""

    def __init__(self):
        super(CIFAR10_ResNet18_v3_server, self).__init__()

        try:
            resnet = models.resnet18(weights=None)
        except TypeError:
            resnet = models.resnet18(pretrained=False)

        # The server starts at layer2.
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, 10)

        self._initialize_weights()

    def _initialize_weights(self):
        nn.init.normal_(self.fc.weight, 0, 0.01)
        nn.init.constant_(self.fc.bias, 0)

    def forward(self, x):
        # Input after client layer1: [batch, 64, 16, 16]
        x = self.layer2(x)  # -> [batch, 128, 8, 8]
        x = self.layer3(x)  # -> [batch, 256, 4, 4]
        x = self.layer4(x)  # -> [batch, 512, 2, 2]

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x




# Purchase models
class Net_purchase(nn.Module):
    def __init__(self):
        super(Net_purchase, self).__init__()
        self.fc1 = nn.Linear(600, 300)
        self.fc2 = nn.Linear(300, 50)
        self.fc3 = nn.Linear(50, 2)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        return x


class Net_purchase_client(nn.Module):
    """Client endpoint of the Purchase model."""

    def __init__(self):
        super(Net_purchase_client, self).__init__()
        self.fc1 = nn.Linear(600, 300)

    def forward(self, x):
        x = F.relu(self.fc1(x))  # Split after the first fully connected layer.
        return x


class Net_purchase_server(nn.Module):
    """Server endpoint of the Purchase model."""

    def __init__(self):
        super(Net_purchase_server, self).__init__()
        self.fc2 = nn.Linear(300, 50)
        self.fc3 = nn.Linear(50, 2)

    def forward(self, x):
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        return x


# Adult models
class Net_adult(nn.Module):
    def __init__(self):
        super(Net_adult, self).__init__()
        self.fc1 = nn.Linear(108, 50)
        self.fc2 = nn.Linear(50, 10)
        self.fc3 = nn.Linear(10, 2)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        return x


class Net_adult_client(nn.Module):
    """Client endpoint of the Adult model."""

    def __init__(self):
        super(Net_adult_client, self).__init__()
        self.fc1 = nn.Linear(108, 50)

    def forward(self, x):
        x = F.relu(self.fc1(x))  # Split after the first fully connected layer.
        return x


class Net_adult_server(nn.Module):
    """Server endpoint of the Adult model."""

    def __init__(self):
        super(Net_adult_server, self).__init__()
        self.fc2 = nn.Linear(50, 10)
        self.fc3 = nn.Linear(10, 2)

    def forward(self, x):
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        return x


# All_CNN model
class All_CNN(nn.Module):
    def __init__(self, filters_percentage=1., n_channels=3, num_classes=10, dropout=False, batch_norm=True):
        super(All_CNN, self).__init__()
        n_filter1 = int(96 * filters_percentage)
        n_filter2 = int(192 * filters_percentage)
        self.features = nn.Sequential(
            Conv(n_channels, n_filter1, kernel_size=3, batch_norm=batch_norm),
            Conv(n_filter1, n_filter1, kernel_size=3, batch_norm=batch_norm),
            Conv(n_filter1, n_filter2, kernel_size=3, stride=2, padding=1, batch_norm=batch_norm),
            nn.Dropout(inplace=True) if dropout else Identity(),
            Conv(n_filter2, n_filter2, kernel_size=3, stride=1, batch_norm=batch_norm),
            Conv(n_filter2, n_filter2, kernel_size=3, stride=1, batch_norm=batch_norm),
            Conv(n_filter2, n_filter2, kernel_size=3, stride=2, padding=1, batch_norm=batch_norm),
            nn.Dropout(inplace=True) if dropout else Identity(),
            Conv(n_filter2, n_filter2, kernel_size=3, stride=1, batch_norm=batch_norm),
            Conv(n_filter2, n_filter2, kernel_size=1, stride=1, batch_norm=batch_norm),
            nn.AvgPool2d(8),
            Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(n_filter2, num_classes),
        )

    def forward(self, x):
        features = self.features(x)
        output = self.classifier(features)
        return output


class Conv(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=None, output_padding=0,
                 activation_fn=nn.ReLU, batch_norm=True, transpose=False):
        if padding is None:
            padding = (kernel_size - 1) // 2
        model = []
        if not transpose:
            model += [nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding,
                                bias=not batch_norm)]
        else:
            model += [nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding,
                                         output_padding=output_padding, bias=not batch_norm)]
        if batch_norm:
            model += [nn.BatchNorm2d(out_channels, affine=True)]
        model += [activation_fn()]
        super(Conv, self).__init__(*model)


class Identity(nn.Module):
    def __init__(self):
        super(Identity, self).__init__()

    def forward(self, x):
        return x


class Flatten(nn.Module):
    def __init__(self):
        super(Flatten, self).__init__()

    def forward(self, x):
        return x.view(x.size(0), -1)
