"""FedCARE adapted to endpoint-constrained split federated unlearning.

The implementation follows the three stages in the IJCAI 2026 paper:
data-free class-conditional synthesis, conflict-aware projected gradient
ascent, and relearning-resistant recovery.  The authors' linked repository
was empty when this adapter was implemented, so this module is a paper-based
reproduction rather than a copy of released source code.
"""

import copy
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


PAPER_URL = "https://www.ijcai.org/proceedings/2026/0621.pdf"
SOURCE_URL = "https://github.com/thechosenchu/FedCARE"


def _group_count(channels):
    for groups in (8, 4, 2):
        if channels % groups == 0:
            return groups
    return 1


class FedCAREPseudoGenerator(nn.Module):
    """Lightweight GN decoder used for data-free class-conditional inversion."""

    def __init__(self, image_shape, num_classes, latent_dim=64):
        super().__init__()
        channels, height, width = map(int, image_shape)
        self.image_shape = (channels, height, width)
        self.num_classes = int(num_classes)
        self.latent_dim = int(latent_dim)
        self.label_embedding = nn.Embedding(self.num_classes, 32)
        self.project = nn.Linear(self.latent_dim + 32, 128 * 4 * 4)
        self.blocks = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(128, 96, 3, padding=1),
            nn.GroupNorm(_group_count(96), 96),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(96, 64, 3, padding=1),
            nn.GroupNorm(_group_count(64), 64),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.GroupNorm(_group_count(32), 32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, channels, 3, padding=1),
        )

    def forward(self, noise, labels, data_name):
        embedded = self.label_embedding(labels)
        features = self.project(torch.cat((noise, embedded), dim=1))
        features = features.view(noise.shape[0], 128, 4, 4)
        pixels = torch.sigmoid(self.blocks(features))
        pixels = F.interpolate(
            pixels, size=self.image_shape[1:], mode='bilinear', align_corners=False
        )
        if str(data_name).lower() == 'mnist':
            mean = pixels.new_tensor((0.1307,)).view(1, -1, 1, 1)
            std = pixels.new_tensor((0.3081,)).view(1, -1, 1, 1)
        else:
            mean = pixels.new_tensor((0.5, 0.5, 0.5)).view(1, -1, 1, 1)
            std = pixels.new_tensor((0.5, 0.5, 0.5)).view(1, -1, 1, 1)
        return (pixels - mean) / std


def _tv_loss(images):
    vertical = (images[:, :, 1:, :] - images[:, :, :-1, :]).abs().mean()
    horizontal = (images[:, :, :, 1:] - images[:, :, :, :-1]).abs().mean()
    return vertical + horizontal


def _diversity_loss(images, noise, epsilon=1e-8):
    rolled_images = images.roll(1, dims=0)
    rolled_noise = noise.roll(1, dims=0)
    image_distance = (images - rolled_images).abs().flatten(1).mean(1)
    noise_distance = (noise - rolled_noise).abs().flatten(1).mean(1)
    return (image_distance / (noise_distance + epsilon) + epsilon).reciprocal().mean()


def _full_logits(client_model, server_model, inputs, ub):
    return ub._extract_logits(ub._forward_server_model(server_model, client_model(inputs)))


def _infer_generator_spec(forget_loader, client_model, server_model, device, ub):
    try:
        sample_batch = next(iter(forget_loader))
    except StopIteration as exc:
        raise ValueError('FedCARE requires a non-empty forget loader') from exc
    inputs, _ = ub._extract_inputs_targets(sample_batch, device)
    if inputs.ndim != 4:
        raise ValueError(f'FedCARE image generator expects NCHW input, got {tuple(inputs.shape)}')
    with torch.no_grad():
        logits = _full_logits(client_model, server_model, inputs[:1], ub)
    if logits.ndim != 2:
        raise ValueError(f'FedCARE expects class logits [N,C], got {tuple(logits.shape)}')
    return tuple(inputs.shape[1:]), int(logits.shape[1])


def _temporarily_freeze(models):
    state = []
    for model in models:
        state.append((model.training, {name: p.requires_grad for name, p in model.named_parameters()}))
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
    return state


def _restore_freeze_state(models, state):
    for model, (training, requires_grad) in zip(models, state):
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(requires_grad[name])
        model.train(training)


def _train_or_load_generator(client_model, server_model, forget_loader, params, device, ub):
    from .checkpoints import load_tensor_checkpoint, save_tensor_checkpoint

    image_shape, num_classes = _infer_generator_spec(
        forget_loader, client_model, server_model, device, ub
    )
    latent_dim = int(getattr(params, 'fedcare_latent_dim', 64))
    cache_value = getattr(params, 'fedcare_generator_cache_path', None)
    cache_path = Path(cache_value) if cache_value else None
    generator = FedCAREPseudoGenerator(image_shape, num_classes, latent_dim).to(device)
    diagnostics = {
        'paper': PAPER_URL,
        'linked_source_repository': SOURCE_URL,
        'source_status_at_implementation': 'empty_repository_paper_based_reproduction',
        'image_shape': list(image_shape),
        'num_classes': num_classes,
        'latent_dim': latent_dim,
    }
    if cache_path is not None and cache_path.is_file():
        payload = load_tensor_checkpoint(cache_path, device)
        expected = (tuple(payload['image_shape']), int(payload['num_classes']), int(payload['latent_dim']))
        actual = (tuple(image_shape), num_classes, latent_dim)
        if expected != actual:
            raise ValueError(f'Incompatible FedCARE generator cache: {expected} != {actual}')
        generator.load_state_dict(payload['state_dict'])
        diagnostics.update(payload.get('diagnostics', {}), loaded_from_cache=True)
        return generator.eval(), diagnostics

    steps = max(1, int(getattr(params, 'fedcare_generator_steps', 100)))
    batch_size = max(2, int(getattr(params, 'fedcare_reference_batch_size', 32)))
    generator_lr = float(getattr(params, 'fedcare_generator_lr', 1e-3))
    tv_gamma = float(getattr(params, 'fedcare_tv_gamma', 1e-2))
    diversity_weight = float(getattr(params, 'fedcare_diversity_weight', 0.5))
    optimizer = torch.optim.Adam(generator.parameters(), lr=generator_lr)
    frozen_state = _temporarily_freeze((client_model, server_model))
    tv_weight = None
    final_loss = None
    final_accuracy = None
    started = time.perf_counter()
    try:
        generator.train()
        for _ in range(steps):
            labels = torch.randint(0, num_classes, (batch_size,), device=device)
            noise = torch.randn(batch_size, latent_dim, device=device)
            images = generator(noise, labels, getattr(params, 'data_name', 'cifar10'))
            logits = _full_logits(client_model, server_model, images, ub)
            semantic = F.cross_entropy(logits, labels)
            tv = _tv_loss(images)
            if tv_weight is None:
                tv_weight = tv_gamma * float(semantic.detach()) / max(float(tv.detach()), 1e-12)
            diversity = _diversity_loss(images, noise)
            loss = semantic + tv_weight * tv + diversity_weight * diversity
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            final_loss = float(loss.detach())
            final_accuracy = float((logits.argmax(1) == labels).float().mean().item() * 100.0)
    finally:
        _restore_freeze_state((client_model, server_model), frozen_state)

    diagnostics.update({
        'loaded_from_cache': False,
        'training_steps': steps,
        'generator_lr': generator_lr,
        'tv_gamma': tv_gamma,
        'adaptive_tv_weight': tv_weight,
        'diversity_weight': diversity_weight,
        'final_objective': final_loss,
        'final_teacher_accuracy': final_accuracy,
        'training_seconds': time.perf_counter() - started,
    })
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        save_tensor_checkpoint({
            'state_dict': {k: v.detach().cpu() for k, v in generator.state_dict().items()},
            'image_shape': image_shape,
            'num_classes': num_classes,
            'latent_dim': latent_dim,
            'diagnostics': diagnostics,
        }, cache_path)
    return generator.eval(), diagnostics


def _writable_named_parameters(client_model, server_model, mode, ub):
    writable = []
    if ub.mode_unlearns_client(mode):
        writable.extend(('client', name, parameter) for name, parameter in client_model.named_parameters()
                        if parameter.is_floating_point())
    if ub.mode_unlearns_server(mode):
        writable.extend(('server', name, parameter) for name, parameter in server_model.named_parameters()
                        if parameter.is_floating_point())
    if not writable:
        raise ValueError(f'FedCARE found no writable parameters for mode={mode}')
    return writable


def _replace_none_gradients(gradients, parameters):
    return [torch.zeros_like(parameter) if gradient is None else gradient
            for gradient, parameter in zip(gradients, parameters)]


def _projected_ascent_epoch(client_model, server_model, forget_loader, generator,
                            num_classes, params, mode, device, ub):
    named = _writable_named_parameters(client_model, server_model, mode, ub)
    parameters = [entry[2] for entry in named]
    old_requires_grad = {
        'client': {name: p.requires_grad for name, p in client_model.named_parameters()},
        'server': {name: p.requires_grad for name, p in server_model.named_parameters()},
    }
    writable_ids = {id(parameter) for parameter in parameters}
    for model in (client_model, server_model):
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(id(parameter) in writable_ids)

    latent_dim = generator.latent_dim
    class_unlearning = bool(getattr(params, 'class_unlearning', False))
    forget_class = int(getattr(params, 'forget_class', -1))
    reference_classes = [c for c in range(num_classes)
                         if not class_unlearning or c != forget_class]
    if not reference_classes:
        raise ValueError('FedCARE reference label set is empty')
    lr = float(getattr(params, 'fedcare_unlearning_lr', 1e-4))
    epsilon = float(getattr(params, 'fedcare_projection_epsilon', 1e-12))
    conflict_steps = 0
    total_steps = 0
    try:
        for batch in forget_loader:
            inputs, targets = ub._extract_inputs_targets(batch, device)
            target_loss = F.cross_entropy(_full_logits(client_model, server_model, inputs, ub), targets)
            target_grads = torch.autograd.grad(
                target_loss, parameters, allow_unused=True
            )
            target_grads = _replace_none_gradients(target_grads, parameters)

            labels = torch.as_tensor(
                [reference_classes[i % len(reference_classes)] for i in range(len(targets))],
                dtype=torch.long, device=device,
            )
            labels = labels[torch.randperm(len(labels), device=device)]
            with torch.no_grad():
                pseudo = generator(
                    torch.randn(len(labels), latent_dim, device=device), labels,
                    getattr(params, 'data_name', 'cifar10'),
                )
            reference_loss = F.cross_entropy(
                _full_logits(client_model, server_model, pseudo, ub), labels
            )
            reference_grads = torch.autograd.grad(
                reference_loss, parameters, allow_unused=True
            )
            reference_grads = _replace_none_gradients(reference_grads, parameters)
            dot = sum((target * reference).sum()
                      for target, reference in zip(target_grads, reference_grads))
            norm = sum(reference.square().sum() for reference in reference_grads)
            coefficient = torch.clamp(dot, min=0.0) / (norm + epsilon)
            if float(dot.detach()) > 0.0:
                conflict_steps += 1
            with torch.no_grad():
                for parameter, target, reference in zip(parameters, target_grads, reference_grads):
                    direction = target - coefficient * reference
                    parameter.add_(direction, alpha=lr)
            total_steps += 1
    finally:
        for model, side in ((client_model, 'client'), (server_model, 'server')):
            for name, parameter in model.named_parameters():
                parameter.requires_grad_(old_requires_grad[side][name])
    return total_steps, conflict_steps


def _last_parameterized_module_names(model):
    candidates = []
    for module_name, module in model.named_modules():
        direct = list(module.named_parameters(recurse=False))
        if direct:
            candidates.append((module_name, [name for name, _ in direct]))
    if not candidates:
        return []
    module_name, local_names = candidates[-1]
    return [(module_name + '.' + name) if module_name else name for name in local_names]


def _recovery_parameter_keys(client_model, server_model, mode, ub):
    if ub.mode_unlearns_server(mode):
        linear_modules = [name for name, module in server_model.named_modules()
                          if isinstance(module, nn.Linear)]
        if linear_modules:
            prefix = linear_modules[-1]
            names = [(prefix + '.' + name) if prefix else name
                     for name, _ in dict(server_model.named_modules())[prefix].named_parameters(recurse=False)]
        else:
            names = _last_parameterized_module_names(server_model)
        return [('server', name) for name in names], 'classifier_head'
    names = _last_parameterized_module_names(client_model)
    return [('client', name) for name in names], 'client_endpoint_last_module_proxy'


def _train_recovery_local(client_model, server_model, data_loader, keys, params, device, ub):
    models = {'client': client_model, 'server': server_model}
    selected = set(keys)
    trainable = []
    original_requires_grad = {}
    for side, model in models.items():
        model.eval()
        original_requires_grad[side] = {name: p.requires_grad for name, p in model.named_parameters()}
        for name, parameter in model.named_parameters():
            enabled = (side, name) in selected
            parameter.requires_grad_(enabled)
            if enabled:
                trainable.append(parameter)
    if not trainable:
        raise ValueError('FedCARE recovery found no classifier-head parameters')
    optimizer = torch.optim.SGD(
        trainable,
        lr=float(getattr(params, 'fedcare_recovery_lr', getattr(params, 'local_lr', 0.005))),
        momentum=float(getattr(params, 'optimizer_momentum', 0.9)),
        weight_decay=float(getattr(params, 'optimizer_weight_decay', 5e-4)),
    )
    try:
        for _ in range(max(1, int(getattr(params, 'local_epoch', 1)))):
            for batch in data_loader:
                inputs, targets = ub._extract_inputs_targets(batch, device)
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(_full_logits(client_model, server_model, inputs, ub), targets)
                loss.backward()
                optimizer.step()
    finally:
        for side, model in models.items():
            for name, parameter in model.named_parameters():
                parameter.requires_grad_(original_requires_grad[side][name])


def _parameter_map(client_model, server_model):
    return {
        **{('client', name): parameter for name, parameter in client_model.named_parameters()},
        **{('server', name): parameter for name, parameter in server_model.named_parameters()},
    }


def _safe_aggregate_recovery(current, local_pairs, weights, keys, rollback, epsilon=1e-12):
    current_map = _parameter_map(*current)
    local_maps = [_parameter_map(*pair) for pair in local_pairs]
    aggregate = []
    rollback_values = []
    for key in keys:
        delta = sum(weight * (local_map[key].detach() - current_map[key].detach())
                    for weight, local_map in zip(weights, local_maps))
        aggregate.append(delta)
        rollback_values.append(rollback[key].to(delta.device))
    dot = sum((delta * direction).sum()
              for delta, direction in zip(aggregate, rollback_values))
    norm = sum(direction.square().sum() for direction in rollback_values)
    coefficient = torch.clamp(dot, min=0.0) / (norm + epsilon)
    with torch.no_grad():
        for key, delta, direction in zip(keys, aggregate, rollback_values):
            current_map[key].add_(delta - coefficient * direction)
    return float(dot.detach()), float(coefficient.detach())


def sfl_fedcare_unlearning_with_mode(all_global_client_models, all_global_server_models,
                                     client_data_loaders, val_loader, test_loader, params,
                                     retrain_global_client_models=None,
                                     retrain_global_server_models=None):
    """Run the paper-based FedCARE adaptation on the writable SFL endpoint(s)."""
    del retrain_global_client_models, retrain_global_server_models
    from . import SFL_Unlearn_base as ub

    if not params.if_unlearning:
        raise ValueError('FL_params.if_unlearning should be True for unlearning')
    mode = ub.normalize_unlearning_mode(getattr(params, 'unlearning_mode', 'joint'))
    forget_loader, retained_loaders, target_scope = ub._resolve_forget_and_retained_loaders(
        client_data_loaders, params
    )
    if not retained_loaders:
        raise ValueError('FedCARE recovery requires retained clients')
    device = torch.device('cuda' if params.use_gpu * params.cuda_state else 'cpu')
    original_client = ub.safe_model_copy(all_global_client_models[-1]).to(device)
    original_server = ub.safe_model_copy(all_global_server_models[-1]).to(device)
    current_client = ub.safe_model_copy(original_client).to(device)
    current_server = ub.safe_model_copy(original_server).to(device)

    generator, generator_diagnostics = _train_or_load_generator(
        current_client, current_server, forget_loader, params, device, ub
    )
    num_classes = generator.num_classes
    unlearning_epochs = max(1, int(getattr(params, 'fedcare_unlearning_epochs', 1)))
    saved_clients, saved_servers, epochs = [], [], []
    conflict_steps = total_steps = 0
    for epoch in range(1, unlearning_epochs + 1):
        steps, conflicts = _projected_ascent_epoch(
            current_client, current_server, forget_loader, generator, num_classes,
            params, mode, device, ub,
        )
        total_steps += steps
        conflict_steps += conflicts
        saved_clients.append(ub.safe_model_copy(current_client).cpu())
        saved_servers.append(ub.safe_model_copy(current_server).cpu())
        epochs.append(epoch)

    unlearned_anchor = (ub.safe_model_copy(current_client), ub.safe_model_copy(current_server))
    recovery_keys, recovery_scope = _recovery_parameter_keys(
        current_client, current_server, mode, ub
    )
    original_map = _parameter_map(original_client, original_server)
    unlearned_map = _parameter_map(*unlearned_anchor)
    rollback = {
        key: (original_map[key].detach() - unlearned_map[key].detach()).clone()
        for key in recovery_keys
    }
    recovery_rounds = min(
        max(0, int(getattr(params, 'fedcare_recovery_rounds', 39))),
        max(0, int(getattr(params, 'unlearning_round_budget', 40)) - unlearning_epochs),
    )
    ub._batch_recovery_started(params)
    rollback_conflicts = 0
    recovery_completed = 0
    for recovery_round in range(1, recovery_rounds + 1):
        local_pairs = []
        sizes = []
        for retained_loader in retained_loaders:
            local_client = ub.safe_model_copy(current_client).to(device)
            local_server = ub.safe_model_copy(current_server).to(device)
            _train_recovery_local(
                local_client, local_server, retained_loader, recovery_keys,
                params, device, ub,
            )
            local_pairs.append((local_client, local_server))
            sizes.append(max(1, len(retained_loader.dataset)))
        total_size = float(sum(sizes))
        weights = [size / total_size for size in sizes]
        dot, _ = _safe_aggregate_recovery(
            (current_client, current_server), local_pairs, weights,
            recovery_keys, rollback,
            epsilon=float(getattr(params, 'fedcare_projection_epsilon', 1e-12)),
        )
        rollback_conflicts += int(dot > 0.0)
        recovery_completed = recovery_round
        display_client = ub.safe_model_copy(current_client)
        display_server = ub.safe_model_copy(current_server)
        _, val_accuracy = ub.SFL_test(display_client, display_server, val_loader, params)
        _, test_accuracy = ub.SFL_test(display_client, display_server, test_loader, params)
        saved_clients.append(display_client.cpu())
        saved_servers.append(display_server.cpu())
        epochs.append(unlearning_epochs + recovery_round)
        print(
            f'  [FedCARE:{target_scope}] recovery {recovery_round}/{recovery_rounds} | '
            f'Val Acc = {val_accuracy:.2f}% | Test Acc = {test_accuracy:.2f}%'
        )
    params.fedcare_unlearning_checkpoint_count = unlearning_epochs
    params.fedcare_diagnostics = {
        'protocol': 'paper_based_fedcare_sfl_adapter',
        'paper': PAPER_URL,
        'linked_source_repository': SOURCE_URL,
        'target_scope': target_scope,
        'mode': mode,
        'generator': generator_diagnostics,
        'projected_ascent_steps': total_steps,
        'projected_conflict_steps': conflict_steps,
        'unlearning_epochs': unlearning_epochs,
        'recovery_rounds': recovery_completed,
        'recovery_parameter_scope': recovery_scope,
        'recovery_parameter_keys': [f'{side}.{name}' for side, name in recovery_keys],
        'rollback_conflict_rounds': rollback_conflicts,
        'sfl_adaptation': (
            'actual server classifier head recovery' if recovery_scope == 'classifier_head'
            else 'client-only uses the last writable client module because the fixed split server owns the classifier'
        ),
    }
    return saved_clients, saved_servers, epochs
