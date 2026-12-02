"""Logical communication and analytical FLOP estimates for batch experiments.

The project runs SFL in one process, so no physical network bytes are emitted.
These helpers account for the tensors that a distributed deployment would send
and estimate arithmetic from the executed model structure. Evaluation, MIA,
checkpoint I/O, and spreadsheet generation are deliberately excluded.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass


ITERATIVE_ALGORITHMS = {
    'Finetune', 'NoT', 'SURE', 'FedOSD', 'MoDe', 'SalUn',
    'FedCARE', 'FedMemPrune',
}


def _mode_updates(mode):
    normalized = str(mode).strip().lower().replace('-', '_')
    if normalized == 'client_only':
        return True, False
    if normalized == 'server_only':
        return False, True
    return True, True


def _tensor(value):
    if hasattr(value, 'detach'):
        return value
    if isinstance(value, (tuple, list)):
        return next((_tensor(item) for item in value if _tensor(item) is not None), None)
    if isinstance(value, dict):
        return next((_tensor(item) for item in value.values() if _tensor(item) is not None), None)
    return None


def _pair_size(pair):
    values = []
    for model in pair:
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        parameter_bytes = sum(
            parameter.numel() * parameter.element_size() for parameter in model.parameters()
        )
        buffer_bytes = sum(buffer.numel() * buffer.element_size() for buffer in model.buffers())
        values.append((int(parameter_count), int(parameter_bytes + buffer_bytes)))
    return values


def _module_flops(module, inputs, output):
    import torch
    import torch.nn as nn

    out = _tensor(output)
    inp = _tensor(inputs)
    if out is None:
        return 0
    output_elements = int(out.numel())
    if isinstance(module, nn.Conv2d):
        kernel = math.prod(module.kernel_size)
        per_output = (module.in_channels // module.groups) * kernel
        return output_elements * (2 * per_output + (1 if module.bias is not None else 0))
    if isinstance(module, nn.Linear):
        return output_elements * (2 * module.in_features + (1 if module.bias is not None else 0))
    if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
                           nn.GroupNorm, nn.LayerNorm)):
        return output_elements * 5
    if isinstance(module, (nn.ReLU, nn.ReLU6, nn.LeakyReLU, nn.ELU, nn.GELU,
                           nn.Sigmoid, nn.Tanh)):
        return output_elements
    if isinstance(module, (nn.MaxPool1d, nn.MaxPool2d, nn.MaxPool3d,
                           nn.AvgPool1d, nn.AvgPool2d, nn.AvgPool3d)):
        kernel = module.kernel_size
        kernel_ops = math.prod(kernel) if isinstance(kernel, tuple) else int(kernel)
        return output_elements * kernel_ops
    if isinstance(module, nn.AdaptiveAvgPool2d) and inp is not None and inp.ndim >= 4:
        in_area = int(inp.shape[-2] * inp.shape[-1])
        out_area = max(1, int(out.shape[-2] * out.shape[-1]))
        return output_elements * max(1, in_area // out_area)
    return 0


def profile_split_pair(pair, sample):
    """Profile one inference sample without advancing a shuffled DataLoader."""
    import torch

    client = copy.deepcopy(pair[0]).cpu().eval()
    server = copy.deepcopy(pair[1]).cpu().eval()
    flops = {'client': 0, 'server': 0}
    handles = []

    def register(root, side):
        for module in root.modules():
            if any(True for _ in module.children()):
                continue
            handles.append(module.register_forward_hook(
                lambda mod, inp, out, side=side: flops.__setitem__(
                    side, flops[side] + _module_flops(mod, inp, out)
                )
            ))

    register(client, 'client')
    register(server, 'server')
    data = sample[0] if isinstance(sample, (tuple, list)) else sample
    if data.ndim in (2, 3):
        data = data.unsqueeze(0)
    try:
        with torch.no_grad():
            activation = client(data.cpu())
            server(activation)
    finally:
        for handle in handles:
            handle.remove()
    activation_tensor = _tensor(activation)
    activation_bytes = int(
        activation_tensor.numel() * activation_tensor.element_size()
        / max(1, int(data.shape[0]))
    )
    sizes = _pair_size(pair)
    return {
        'client_forward_flops_per_sample': int(flops['client'] / max(1, int(data.shape[0]))),
        'server_forward_flops_per_sample': int(flops['server'] / max(1, int(data.shape[0]))),
        'cut_activation_bytes_per_sample': activation_bytes,
        'client_parameter_count': sizes[0][0],
        'server_parameter_count': sizes[1][0],
        'client_model_bytes': sizes[0][1],
        'server_model_bytes': sizes[1][1],
    }


def _loader_samples(loader):
    return len(loader.dataset) if loader is not None else 0


def _active_loaders(loaders, forget_client_idx):
    return [
        loader for index, loader in enumerate(loaders)
        if index != int(forget_client_idx)
    ]


@dataclass
class RoundCost:
    communication_bytes: float = 0.0
    flops: float = 0.0

    def scaled(self, factor):
        return RoundCost(self.communication_bytes * factor, self.flops * factor)

    def __add__(self, other):
        return RoundCost(
            self.communication_bytes + other.communication_bytes,
            self.flops + other.flops,
        )


def _training_pass(profile, samples, local_epochs, mode, clients, aggregate=True,
                   force_full_backward=False):
    update_client, update_server = _mode_updates(mode)
    sample_passes = max(0, int(samples)) * max(1, int(local_epochs))
    client_factor = 3 if (force_full_backward or update_client) else 1
    if force_full_backward or update_server:
        server_factor = 3
    elif update_client:
        server_factor = 2
    else:
        server_factor = 1
    flops = sample_passes * (
        client_factor * profile['client_forward_flops_per_sample']
        + server_factor * profile['server_forward_flops_per_sample']
    )
    communication = sample_passes * profile['cut_activation_bytes_per_sample']
    if force_full_backward or update_client:
        communication += sample_passes * profile['cut_activation_bytes_per_sample']
    if aggregate and update_client and clients:
        communication += 2 * int(clients) * profile['client_model_bytes']
        flops += int(clients) * profile['client_parameter_count']
    if aggregate and update_server and clients:
        # Server replicas are aggregated inside the split-server role: compute
        # is counted, but this is not traffic between the two server roles.
        flops += int(clients) * profile['server_parameter_count']
    return RoundCost(float(communication), float(flops))


def _parameter_arithmetic(profile, mode, multiplier=1.0):
    update_client, update_server = _mode_updates(mode)
    count = (
        profile['client_parameter_count'] * int(update_client)
        + profile['server_parameter_count'] * int(update_server)
    )
    return RoundCost(0.0, float(count) * float(multiplier))


def _actual_rounds(epochs, default_rounds):
    numeric = [int(epoch) for epoch in epochs if isinstance(epoch, (int, float))]
    return max(numeric, default=default_rounds)


def estimate_algorithm_cost(name, mode, pair, loaders, params, args, epochs):
    """Estimate executed and projected costs for the fixed-budget protocol.

    Projection preserves one-off work and extends only the iterative portion.
    The result is intentionally explicit about its analytical assumptions.
    """
    if not loaders:
        raise ValueError('Cost estimation requires at least one training loader')
    sample = loaders[0].dataset[0]
    profile = profile_split_pair(pair, sample)
    active = _active_loaders(loaders, getattr(params, 'forget_client_idx', 0))
    active_samples = sum(_loader_samples(loader) for loader in active)
    active_clients = len(active)
    all_samples = sum(_loader_samples(loader) for loader in loaders)
    local_epochs = max(1, int(getattr(params, 'local_epoch', 1)))
    run_budget = max(1, int(getattr(args, 'total_rounds', 40)))
    projection_rounds = 40
    actual_rounds = min(run_budget, _actual_rounds(epochs, run_budget))
    fixed_rounds = 0
    fixed = RoundCost()
    round_cost = RoundCost()
    projected_extra = RoundCost()
    projection_applicable = name in ITERATIVE_ALGORITHMS

    if name == 'Finetune':
        round_cost = _training_pass(
            profile, active_samples, local_epochs, mode, active_clients
        )
    elif name == 'NoT':
        fixed = _parameter_arithmetic(profile, mode)
        round_cost = _training_pass(
            profile, active_samples, local_epochs, mode, active_clients
        )
    elif name == 'SURE':
        # Current Fisher scans every supplied training sample once and computes
        # gradients through the complete split model before local perturbation.
        fisher_samples = int(getattr(
            params, 'cost_importance_sample_count',
            getattr(args, 'cost_importance_sample_count', all_samples),
        ))
        fixed = _training_pass(
            profile, fisher_samples, 1, 'joint', 0,
            aggregate=False, force_full_backward=True,
        ) + _parameter_arithmetic(profile, mode, multiplier=4.0)
        round_cost = _training_pass(
            profile, active_samples, local_epochs, mode, active_clients
        )
    elif name == 'SalUn':
        forget_loader = getattr(params, 'class_forget_loader', None)
        if forget_loader is None and 0 <= int(getattr(params, 'forget_client_idx', -1)) < len(loaders):
            forget_loader = loaders[int(params.forget_client_idx)]
        forget_samples = _loader_samples(forget_loader)
        fixed = _training_pass(
            profile, forget_samples, 1, mode, 0,
            aggregate=False, force_full_backward=True,
        )
        # Each SalUn epoch scans the forget set and all retained sets.
        round_cost = _training_pass(
            profile, forget_samples + active_samples, 1, mode, 0, aggregate=False
        )
    elif name == 'MoDe':
        retained_pass = _training_pass(
            profile, active_samples, local_epochs, mode, active_clients
        )
        round_cost = retained_pass.scaled(2.0)
        target_loader = getattr(params, 'class_forget_loader', None)
        if target_loader is None and 0 <= int(getattr(params, 'forget_client_idx', -1)) < len(loaders):
            target_loader = loaders[int(params.forget_client_idx)]
        guidance = _training_pass(
            profile, _loader_samples(target_loader), 1, mode, 0, aggregate=False
        )
        guidance_rounds_actual = min(
            actual_rounds, max(0, int(getattr(params, 'mode_degrade_rounds', 0)))
        )
        fixed = guidance.scaled(guidance_rounds_actual)
        guidance_rounds_projected = min(
            projection_rounds, max(0, int(getattr(params, 'mode_degrade_rounds', 0)))
        )
        projected_extra = guidance.scaled(
            max(0, guidance_rounds_projected - guidance_rounds_actual)
        )
    elif name == 'FedMemPrune':
        fedmem_epochs = max(1, int(getattr(params, 'fedmemprune_local_epochs', 3)))
        fixed = _parameter_arithmetic(profile, mode, multiplier=2.0)
        round_cost = _training_pass(
            profile, active_samples, fedmem_epochs, mode, active_clients
        )
    elif name == 'FedCARE':
        forget_loader = getattr(params, 'class_forget_loader', None)
        if forget_loader is None and 0 <= int(getattr(params, 'forget_client_idx', -1)) < len(loaders):
            forget_loader = loaders[int(params.forget_client_idx)]
        fixed_rounds = max(1, int(getattr(params, 'fedcare_unlearning_epochs', 1)))
        fixed = _training_pass(
            profile,
            _loader_samples(forget_loader),
            fixed_rounds,
            mode,
            0,
            aggregate=False,
        )
        generator_steps = max(0, int(getattr(params, 'fedcare_generator_steps', 0)))
        generator_batch = max(0, int(getattr(params, 'fedcare_reference_batch_size', 0)))
        fixed += RoundCost(
            0.0,
            generator_steps * generator_batch * 3.0 * (
                profile['client_forward_flops_per_sample']
                + profile['server_forward_flops_per_sample']
            ),
        )
        round_cost = _training_pass(
            profile, active_samples, local_epochs, mode, active_clients
        )
    elif name == 'FedOSD':
        round_cost = _training_pass(
            profile, active_samples, local_epochs, mode, active_clients
        ) + _parameter_arithmetic(profile, mode, multiplier=max(1, active_clients) * 4.0)
    elif name in ('FedEraser', 'FedRecovery'):
        # Historical reconstruction exchanges/combines model-sized updates and
        # has no homogeneous recovery tail to extrapolate.
        # FedEraser exports the initial model at epoch zero before any reconstruction.
        steps = sum(epoch > 0 for epoch in epochs) if name == 'FedEraser' else len(epochs)
        update_client, _ = _mode_updates(mode)
        communication = (
            2 * max(1, active_clients) * profile['client_model_bytes'] * steps
            if update_client else 0
        )
        fixed = RoundCost(
            float(communication),
            float(steps * max(1, active_clients) * (
                profile['client_parameter_count'] + profile['server_parameter_count']
            ) * 4),
        )
        actual_rounds = steps
        projection_applicable = False
    else:
        round_cost = _training_pass(
            profile, active_samples, local_epochs, mode, active_clients
        )

    iterative_rounds = max(0, actual_rounds - fixed_rounds)
    actual = fixed + round_cost.scaled(iterative_rounds)
    projected = actual
    if projection_applicable:
        projected = fixed + round_cost.scaled(max(0, projection_rounds - fixed_rounds)) + projected_extra

    return {
        'cost_estimation_version': 'sfl-logical-v1',
        'cost_estimation_method': (
            'analytical executed-structure estimate; module forward FLOPs with '
            'backward multipliers; logical tensor traffic; excludes evaluation/MIA/I/O'
        ),
        'cost_projection_applicable': bool(projection_applicable),
        'cost_actual_rounds': int(actual_rounds),
        'cost_projected_rounds': int(projection_rounds if projection_applicable else actual_rounds),
        'fixed_communication_bytes': int(round(fixed.communication_bytes)),
        'fixed_computation_flops': int(round(fixed.flops)),
        'recovery_communication_bytes': int(round(round_cost.communication_bytes * iterative_rounds)),
        'recovery_computation_flops': int(round(round_cost.flops * iterative_rounds)),
        'actual_communication_bytes': int(round(actual.communication_bytes)),
        'actual_communication_GB': actual.communication_bytes / 1e9,
        'actual_computation_flops': int(round(actual.flops)),
        'actual_computation_TFLOPs': actual.flops / 1e12,
        'projected_40_communication_bytes': int(round(projected.communication_bytes)),
        'projected_40_communication_GB': projected.communication_bytes / 1e9,
        'projected_40_computation_flops': int(round(projected.flops)),
        'projected_40_computation_TFLOPs': projected.flops / 1e12,
        **profile,
        'cost_active_clients': int(active_clients),
        'cost_active_samples_per_round': int(active_samples),
        'cost_local_epochs': int(local_epochs),
    }


def estimate_loaded_baseline_cost(name, mode, pair, loaders, params, args, rounds):
    """Mark Original cost N/A and reconstruct full Retrain training cost."""
    sample = loaders[0].dataset[0]
    profile = profile_split_pair(pair, sample)
    active = loaders if name == 'Original' else _active_loaders(
        loaders, getattr(params, 'forget_client_idx', 0)
    )
    samples = sum(_loader_samples(loader) for loader in active)
    clients = len(active)
    if name == 'Original':
        return {
            'cost_estimation_version': 'sfl-logical-v1',
            'cost_estimation_method': (
                'loaded Original reference; unlearning/recovery communication and '
                'computation costs are not applicable'
            ),
            'cost_projection_applicable': False,
            'cost_actual_rounds': 'N/A',
            'cost_projected_rounds': 'N/A',
            'fixed_communication_bytes': 'N/A',
            'fixed_computation_flops': 'N/A',
            'recovery_communication_bytes': 'N/A',
            'recovery_computation_flops': 'N/A',
            'actual_communication_bytes': 'N/A',
            'actual_communication_GB': 'N/A',
            'actual_computation_flops': 'N/A',
            'actual_computation_TFLOPs': 'N/A',
            'projected_40_communication_bytes': 'N/A',
            'projected_40_communication_GB': 'N/A',
            'projected_40_computation_flops': 'N/A',
            'projected_40_computation_TFLOPs': 'N/A',
            **profile,
            'cost_active_clients': 'N/A',
            'cost_active_samples_per_round': 'N/A',
            'cost_local_epochs': 'N/A',
        }
    training_mode = 'joint' if name == 'Original' else mode
    per_round = _training_pass(
        profile, samples, max(1, int(getattr(params, 'local_epoch', 1))),
        training_mode, clients,
    )
    total = per_round.scaled(max(0, int(rounds)))
    return {
        'cost_estimation_version': 'sfl-logical-v1',
        'cost_estimation_method': (
            'Original is a loaded reference with zero unlearning cost; Retrain cost is '
            'reconstructed from saved rounds, data sizes, model structure, and logical '
            'SFL traffic; excludes evaluation/MIA/I/O'
        ),
        'cost_projection_applicable': False,
        'cost_actual_rounds': int(rounds),
        'cost_projected_rounds': int(rounds),
        'fixed_communication_bytes': 0,
        'fixed_computation_flops': 0,
        'recovery_communication_bytes': 0,
        'recovery_computation_flops': 0,
        'actual_communication_bytes': int(round(total.communication_bytes)),
        'actual_communication_GB': total.communication_bytes / 1e9,
        'actual_computation_flops': int(round(total.flops)),
        'actual_computation_TFLOPs': total.flops / 1e12,
        'projected_40_communication_bytes': int(round(total.communication_bytes)),
        'projected_40_communication_GB': total.communication_bytes / 1e9,
        'projected_40_computation_flops': int(round(total.flops)),
        'projected_40_computation_TFLOPs': total.flops / 1e12,
        **profile,
        'cost_active_clients': int(clients),
        'cost_active_samples_per_round': int(samples),
        'cost_local_epochs': int(getattr(params, 'local_epoch', 1)),
    }
