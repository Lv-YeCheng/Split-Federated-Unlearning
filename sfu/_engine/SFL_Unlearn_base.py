# SFL_Unlearn_base.py
# -*- coding: utf-8 -*-
"""
Created on Thu Aug 27 09:29:20 2020
Split Federated Unlearning for SFLEraser
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import copy
import numpy as np
import time
import math
from .SFL_base import SFL_Train, SFL_test as _base_SFL_test, sfl_fedavg, SFL_global_train_once
from .model_initiation import model_init
from .SFL_Unlearn_SURE import SURENegationController
from .names import CLIENT_ONLY_RECOVERY_JOINT_MODE, LEGACY_MODES


def SFL_test(client, server, loader, params):
    timer = getattr(params, 'batch_stage_timer', None)
    if timer is None:
        return _base_SFL_test(client, server, loader, params)
    with timer.exclude():
        return _base_SFL_test(client, server, loader, params)


def _batch_recovery_started(params):
    timer = getattr(params, 'batch_stage_timer', None)
    if timer is not None:
        timer.switch('recovery')


def unlearning_learning_rate(round_idx, total_rounds, base_lr):
    """Keep the first 10 rounds unchanged, then cosine-decay to 10 percent."""
    base_lr = float(base_lr)
    if round_idx <= 10 or total_rounds <= 10:
        return base_lr
    progress = min(max((round_idx - 10) / (total_rounds - 10), 0.0), 1.0)
    factor = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * factor


def safe_model_copy(model):
    """Copy a model without relying on a .device attribute."""
    if hasattr(torch.cuda, 'empty_cache'):
        torch.cuda.empty_cache()

    # Check the parameter device.
    device = None
    try:
        # Read the device of the first parameter.
        for param in model.parameters():
            device = param.device
            break
    except:
        device = torch.device('cpu')  # Default to CPU.

    # A deep copy preserves the configured dynamic split.
    new_model = copy.deepcopy(model)

    # Move the copy to the same device.
    if device is not None and device.type == 'cuda':
        new_model = new_model.to(device)

    # Release the temporary copy.
    if hasattr(torch.cuda, 'empty_cache'):
        torch.cuda.empty_cache()

    return new_model


VALID_UNLEARNING_MODES = ['client_only', 'server_only', 'joint', CLIENT_ONLY_RECOVERY_JOINT_MODE]


def normalize_unlearning_mode(mode):
    mode = 'joint' if mode is None else str(mode).strip().lower().replace('-', '_')
    aliases = {
        **LEGACY_MODES,
        'client_only_recover_joint': CLIENT_ONLY_RECOVERY_JOINT_MODE,
        'client_only_joint_recovery': CLIENT_ONLY_RECOVERY_JOINT_MODE,
        'client_recovery_joint': CLIENT_ONLY_RECOVERY_JOINT_MODE,
    }
    return aliases.get(mode, mode)


def mode_unlearning_target_mode(mode):
    mode = normalize_unlearning_mode(mode)
    if mode == CLIENT_ONLY_RECOVERY_JOINT_MODE:
        return 'client_only'
    return mode


def mode_recovery_training_mode(mode):
    mode = normalize_unlearning_mode(mode)
    if mode == CLIENT_ONLY_RECOVERY_JOINT_MODE:
        return 'joint'
    return mode


def mode_unlearns_client(mode):
    return mode_unlearning_target_mode(mode) in ['client_only', 'joint']


def mode_unlearns_server(mode):
    return mode_unlearning_target_mode(mode) in ['server_only', 'joint']


class UnlearningModeController:
    """Select which split endpoints can be updated during unlearning."""

    def __init__(self, mode='joint'):
        self.mode = mode
        self._validate_mode()

    def _validate_mode(self):
        """Validate the selected mode."""
        self.mode = normalize_unlearning_mode(self.mode)
        if self.mode not in VALID_UNLEARNING_MODES:
            raise ValueError(f"Invalid unlearning mode: {self.mode}. Valid modes: {VALID_UNLEARNING_MODES}")

    def set_mode(self, mode: str):
        """Set the update mode."""
        self.mode = mode
        self._validate_mode()

    def get_mode_info(self):
        """Return the current mode information."""
        return {
            'mode': self.mode,
            'unlearn_client': mode_unlearns_client(self.mode),
            'unlearn_server': mode_unlearns_server(self.mode),
            'recovery_training_mode': mode_recovery_training_mode(self.mode),
        }

    def print_mode_info(self):
        """Print the current mode information."""
        info = self.get_mode_info()
        print("\n" + "=" * 60)
        print("UNLEARNING MODE CONFIGURATION")
        print("=" * 60)
        print(f"Mode: {info['mode']}")
        print(f"Unlearn Client: {info['unlearn_client']}")
        print(f"Unlearn Server: {info['unlearn_server']}")
        print("=" * 60)

    def apply_unlearning_mode(self, original_client_models, original_server_models, forget_client_idx):
        """Select the endpoint models for the current mode."""
        target_mode = mode_unlearning_target_mode(self.mode)
        if target_mode == 'client_only':
            # Update the client only.
            filtered_client_models = [model for i, model in enumerate(original_client_models)
                                      if i != forget_client_idx]
            filtered_server_models = original_server_models.copy()

        elif target_mode == 'server_only':
            # Update the server only.
            filtered_client_models = original_client_models.copy()
            filtered_server_models = [model for i, model in enumerate(original_server_models)
                                      if i != forget_client_idx]

        elif target_mode == 'joint':
            # Update both endpoints.
            filtered_client_models = [model for i, model in enumerate(original_client_models)
                                      if i != forget_client_idx]
            filtered_server_models = [model for i, model in enumerate(original_server_models)
                                      if i != forget_client_idx]

        return filtered_client_models, filtered_server_models

    def create_partial_unlearned_models(self, old_client_model, old_server_model,
                                        new_client_model, new_server_model):
        """Build a model pair with changes limited to the selected endpoints."""
        import copy

        target_mode = mode_unlearning_target_mode(self.mode)
        if target_mode == 'client_only':
            return safe_model_copy(new_client_model), safe_model_copy(old_server_model)

        elif target_mode == 'server_only':
            return safe_model_copy(old_client_model), safe_model_copy(new_server_model)

        elif target_mode == 'joint':
            return safe_model_copy(new_client_model), safe_model_copy(new_server_model)

    def compute_fedavg_with_mode(self, client_models, server_models, forget_client_idx):
        """Apply FedAvg to the endpoints writable in this mode."""
        import copy
        from .SFL_base import sfl_fedavg

        target_mode = mode_unlearning_target_mode(self.mode)
        if target_mode == 'client_only':
            filtered_client_models = [model for i, model in enumerate(client_models)
                                      if i != forget_client_idx]
            avg_client_model = sfl_fedavg(filtered_client_models) if filtered_client_models else safe_model_copy(
                client_models[0])
            avg_server_model = sfl_fedavg(server_models) if server_models else None

        elif target_mode == 'server_only':
            filtered_server_models = [model for i, model in enumerate(server_models)
                                      if i != forget_client_idx]
            avg_client_model = sfl_fedavg(client_models) if client_models else None
            avg_server_model = sfl_fedavg(filtered_server_models) if filtered_server_models else safe_model_copy(
                server_models[0])

        elif target_mode == 'joint':
            filtered_client_models = [model for i, model in enumerate(client_models)
                                      if i != forget_client_idx]
            filtered_server_models = [model for i, model in enumerate(server_models)
                                      if i != forget_client_idx]
            avg_client_model = sfl_fedavg(filtered_client_models) if filtered_client_models else None
            avg_server_model = sfl_fedavg(filtered_server_models) if filtered_server_models else None

        return avg_client_model, avg_server_model


def sfl_federated_learning_unlearning(init_global_client_model, init_global_server_model,
                                      client_loaders, test_loader, FL_params):
    """Train SFL and perform unlearning from saved checkpoints.
    ;; Save the complete training history, then select checkpoints spaced
    by the configured delta-t interval during unlearning."""
    print(5 * "#" + "  Split Federated Learning Start" + 5 * "#")
    print(f"  Saving all epochs for full history (Δt={FL_params.save_interval} for unlearning)")
    std_time = time.time()

    # Train SFL and save the full history.
    (all_global_client_models, all_global_server_models,
     all_client_models, all_server_models) = SFL_Train(
        init_global_client_model, init_global_server_model,
        client_loaders, test_loader, FL_params
    )

    end_time = time.time()
    time_learn = end_time - std_time
    print(5 * "#" + "  Split Federated Learning End" + 5 * "#")
    print(f"Learning time: {time_learn:.2f} seconds")
    print(f"Saved full history: {len(all_global_client_models)} epochs (0-{FL_params.global_epoch})")

    print('\n')
    print(5 * "#" + "  Split Federated Unlearning Start" + 5 * "#")
    unlearn_start_time = time.time()

    # Configure unlearning.
    FL_params.if_unlearning = True

    # Log the update mode.
    print(f"\nUnlearning Configuration:")
    print(f"  Mode: {getattr(FL_params, 'unlearning_mode', 'joint')}")
    print(f"  Unlearn Client: {getattr(FL_params, 'unlearn_client', True)}")
    print(f"  Unlearn Server: {getattr(FL_params, 'unlearn_server', True)}")

    # Use the unlearning entry point for all three modes.
    (unlearn_global_client_models, unlearn_global_server_models,
     delta_t_epochs) = sfl_unlearning_with_mode(
        all_global_client_models, all_global_server_models,
        client_loaders, test_loader, test_loader, FL_params
    )

    unlearn_end_time = time.time()
    time_unlearn = unlearn_end_time - unlearn_start_time
    print(5 * "#" + "  Split Federated Unlearning End" + 5 * "#")
    print(f"Unlearning time: {time_unlearn:.2f} seconds")
    print(f"Unlearned at Δt epochs: {delta_t_epochs}")

    # Package the results.
    return (all_global_client_models, all_global_server_models,
            unlearn_global_client_models, unlearn_global_server_models,
            delta_t_epochs,
            {'learning_time': time_learn, 'unlearning_time': time_unlearn,
             'save_interval': FL_params.save_interval, 'selected_epochs': delta_t_epochs})


def sfl_unlearning_step_with_mode(old_local_models, ref_local_models,
                                old_global_model, current_global_model):
    """Calibrate one FedEraser update.
    ;; old_local_models includes the forgotten client. ref_local_models excludes
    that client. The new model adds step_length * step_direction to
    current_global_model. The length is the norm of the original update
    relative to old_global_model; the direction is the normalized reference
    update relative to current_global_model."""

    # Validate model lists.
    if not old_local_models or not ref_local_models:
        print(f"[WARNING] Empty model lists: old={len(old_local_models)}, ref={len(ref_local_models)}")
        return safe_model_copy(current_global_model)

    # Read the state dictionaries.
    current_state = current_global_model.state_dict()
    old_global_state = old_global_model.state_dict()

    # Initialize the result state.
    new_state = {}

    # Calibrate each parameter tensor.
    for layer_name in old_global_state.keys():
        # Read this parameter's shape.
        layer_shape = old_global_state[layer_name].shape

        # Initialize the accumulators.
        old_avg = torch.zeros_like(old_global_state[layer_name])
        ref_avg = torch.zeros_like(old_global_state[layer_name])

        # Average the original local models.
        for model in old_local_models:
            old_avg += model.state_dict()[layer_name]
        old_avg /= len(old_local_models)

        # Average the reference local models.
        for model in ref_local_models:
            ref_avg += model.state_dict()[layer_name]
        ref_avg /= len(ref_local_models)

        # Compute the calibrated FedEraser update.
        # Compute the original update, including the forgotten client.
        old_update = old_avg - old_global_state[layer_name]

        # Compute the reference direction from the remaining clients.
        ref_update = ref_avg - current_state[layer_name]

        # Compute the update length and direction.
        step_length = torch.norm(old_update)
        ref_update_norm = torch.norm(ref_update)

        # Avoid dividing by zero.
        if ref_update_norm < 1e-10:
            print(f"[WARNING] ref_update norm too small ({ref_update_norm:.6f}) at layer {layer_name}")
            step_direction = torch.zeros_like(ref_update)
        else:
            step_direction = ref_update / ref_update_norm

        # Apply the calibrated update.
        new_state[layer_name] = current_state[layer_name] + step_length * step_direction

    # Construct and return the new model.
    new_model = safe_model_copy(current_global_model)
    new_model.load_state_dict(new_state)

    return new_model


def adapt_models_for_delta_t(global_models, client_models_list, save_epochs, target_interval):
    """Expand interval-sampled checkpoints into per-epoch lists.
    ;; save_epochs identifies the epochs for global_models and client_models_list.
    Leave unsaved global checkpoints as None and local checkpoints as empty lists."""
    if not save_epochs:
        return global_models, client_models_list

    max_epoch = max(save_epochs)

    adapted_global_models = [None] * (max_epoch + 1)
    adapted_client_models = [[]] * (max_epoch + 1)

    # Insert the saved epochs.
    for epoch, global_model, client_models in zip(save_epochs, global_models, client_models_list):
        adapted_global_models[epoch] = safe_model_copy(global_model)
        adapted_client_models[epoch] = safe_model_copy(client_models) if client_models else []

    # Unsaved epochs could be interpolated if needed.
    # Leave unsaved entries unset.

    return adapted_global_models, adapted_client_models


def interpolate_for_delta_t(full_history_models, delta_t_models, delta_t_epochs, total_epochs):
    """Fill the epoch sequence with the nearest interval checkpoints.
    ;; full_history_models supplies the original history. delta_t_models and
    delta_t_epochs identify the unlearning checkpoints; total_epochs sets
    the length of the expanded history."""
    if len(delta_t_models) != len(delta_t_epochs):
        raise ValueError("delta_t_models and delta_t_epochs must have the same length")

    interpolated_models = []

    for epoch in range(total_epochs + 1):  # Include epoch zero.
        # Use the saved model at exact interval checkpoints.
        if epoch in delta_t_epochs:
            idx = delta_t_epochs.index(epoch)
            interpolated_models.append(safe_model_copy(delta_t_models[idx]))
        else:
            # Find the nearest saved epochs.
            prev_idx = max([i for i, e in enumerate(delta_t_epochs) if e <= epoch])
            next_idx = min([i for i, e in enumerate(delta_t_epochs) if e >= epoch])

            if prev_idx == next_idx:  # Handle positions outside the saved range.
                interpolated_models.append(safe_model_copy(delta_t_models[prev_idx]))
            else:
                # Copy the closer saved checkpoint.
                prev_epoch = delta_t_epochs[prev_idx]
                next_epoch = delta_t_epochs[next_idx]

                if epoch - prev_epoch <= next_epoch - epoch:
                    # Use the earlier checkpoint.
                    interpolated_models.append(safe_model_copy(delta_t_models[prev_idx]))
                else:
                    # Use the later checkpoint.
                    interpolated_models.append(safe_model_copy(delta_t_models[next_idx]))

    return interpolated_models


def compute_update_from_aggregated_models(prev_model, curr_model, model_type='client'):
    """Compute the floating-point update between aggregated checkpoints."""

    prev_state = prev_model.state_dict()
    curr_state = curr_model.state_dict()

    # Compute updates for each parameter.
    layer_updates = {}
    for layer_name in prev_state.keys():
        prev_param = prev_state[layer_name]
        curr_param = curr_state[layer_name]

        # Use floating-point arithmetic.
        if prev_param.dtype in [torch.float16, torch.float32, torch.float64, torch.complex64, torch.complex128]:
            update = curr_param - prev_param
        else:
            # Convert integer tensors to floating point.
            update = curr_param.to(torch.float32) - prev_param.to(torch.float32)

        layer_updates[layer_name] = update

    return layer_updates


def compute_update_between_models(current_model, target_model, model_type='client'):
    """Compute the update direction: target_model minus current_model."""
    current_state = current_model.state_dict()
    target_state = target_model.state_dict()

    layer_diffs = {}
    for layer_name in current_state.keys():
        current_param = current_state[layer_name]
        target_param = target_state[layer_name]

        # Check the tensor dtype.
        if current_param.dtype in [torch.float16, torch.float32, torch.float64]:
            diff = target_param - current_param
        else:
            diff = target_param.to(torch.float32) - current_param.to(torch.float32)

        layer_diffs[layer_name] = diff

    return layer_diffs


def apply_correction_with_update(current_model, step_update, direction_update):
    """Apply a calibrated correction to current_model.
    ;; step_update from Original determines the step length. direction_update
    from calibration determines the normalized direction."""
    import torch
    import copy

    current_state = current_model.state_dict()
    new_state = {}
    parameter_names = set(dict(current_model.named_parameters()))
    variance_names = {
        (name + '.' if name else '') + 'running_var'
        for name, module in current_model.named_modules()
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)
        and module.running_var is not None
    }

    for layer_name in current_state.keys():
        if layer_name not in parameter_names:
            # Buffers follow calibration statistics, never historical norm scaling.
            value = current_state[layer_name].detach().clone()
            if layer_name in direction_update:
                delta = direction_update[layer_name].to(device=value.device)
                value = (value.to(torch.float64) + delta.to(torch.float64)).to(value.dtype)
            if not torch.isfinite(value).all():
                raise FloatingPointError(f'FedEraser non-finite calibrated buffer: {layer_name}')
            if layer_name in variance_names:
                if (value < -1e-6).any():
                    raise FloatingPointError(f'FedEraser negative calibrated BN variance: {layer_name}')
                value = value.clamp_min(0)
            new_state[layer_name] = value
            continue
        # Update history covers floating-point state only; keep integer buffers unchanged.
        if layer_name not in step_update or layer_name not in direction_update:
            new_state[layer_name] = current_state[layer_name].detach().clone()
            continue

        # Read the parameter dtype.
        current_dtype = current_state[layer_name].dtype

        # Use the original update norm as the step length.
        # Use floating-point arithmetic for the norm.
        if step_update[layer_name].dtype not in [torch.float16, torch.float32, torch.float64, torch.complex64,
                                                 torch.complex128]:
            # Convert non-floating, non-complex tensors to floating point.
            step_tensor = step_update[layer_name].to(torch.float32)
        else:
            step_tensor = step_update[layer_name]

        step_tensor = step_tensor.to(device=current_state[layer_name].device, dtype=torch.float64)
        if not torch.isfinite(step_tensor).all():
            raise FloatingPointError(f'FedEraser non-finite historical update: {layer_name}')
        step_length = torch.norm(step_tensor)

        # Normalize the direction.
        if direction_update[layer_name].dtype not in [torch.float16, torch.float32, torch.float64, torch.complex64,
                                                      torch.complex128]:
            direction_tensor = direction_update[layer_name].to(torch.float32)
        else:
            direction_tensor = direction_update[layer_name]

        direction_tensor = direction_tensor.to(device=step_tensor.device, dtype=torch.float64)
        if not torch.isfinite(direction_tensor).all():
            raise FloatingPointError(f'FedEraser non-finite calibration update: {layer_name}')
        direction_norm = torch.norm(direction_tensor)

        if direction_norm < 1e-10:
            step_direction = torch.zeros_like(direction_tensor, dtype=torch.float32)
        else:
            step_direction = direction_tensor / direction_norm

        # Apply the correction in the appropriate dtype.
        if current_dtype in [torch.int64, torch.long, torch.int32, torch.int16, torch.int8]:
            # Handle integer tensors separately.
            # Compute in floating point, then restore the original integer dtype.
            correction = step_length * step_direction
            new_state[layer_name] = (current_state[layer_name].to(torch.float32) + correction).to(current_dtype)
        else:
            # Compute directly for floating-point tensors.
            new_state[layer_name] = (current_state[layer_name].double() + step_length * step_direction).to(current_dtype)
        if not torch.isfinite(new_state[layer_name]).all():
            raise FloatingPointError(f'FedEraser non-finite corrected parameter: {layer_name}')

    # Construct the updated model.
    new_model = safe_model_copy(current_model)
    new_model.load_state_dict(new_state)

    return new_model

_FLOAT_DTYPES = (torch.float16, torch.float32, torch.float64, torch.bfloat16)


def copy_update_dict(update_dict):
    """Deep-copy the update dictionary."""
    if update_dict is None:
        return None
    return {name: tensor.detach().clone() for name, tensor in update_dict.items()}


def subtract_update_dicts(update_a, update_b):
    """Subtract update dictionaries parameter by parameter."""
    return {
        name: update_a[name].detach().clone() - update_b[name].to(update_a[name].device)
        for name in update_a.keys()
    }


def scale_update_dict(update_dict, scale):
    """Scale the update dictionary by a scalar."""
    if update_dict is None:
        return None
    return {name: tensor.detach().clone() * float(scale) for name, tensor in update_dict.items()}


def move_update_dict(update_dict, device='cpu'):
    """Move an update dictionary to the requested device."""
    if update_dict is None:
        return None
    return {name: tensor.detach().to(device).clone() for name, tensor in update_dict.items()}


def weighted_sum_update_dicts(update_dicts, weights):
    """Compute a weighted sum of update dictionaries."""
    if not update_dicts or not weights or len(update_dicts) != len(weights):
        return None

    weighted_update = None
    for update_dict, weight in zip(update_dicts, weights):
        if update_dict is None:
            continue
        if weighted_update is None:
            weighted_update = {
                name: tensor.detach().clone() * float(weight)
                for name, tensor in update_dict.items()
            }
        else:
            for name in weighted_update.keys():
                weighted_update[name] += update_dict[name].to(weighted_update[name].device) * float(weight)

    return weighted_update


def update_dict_l2_norm_sq(update_dict):
    """Return the squared L2 norm of the update."""
    if not update_dict:
        return 0.0

    total = 0.0
    for tensor in update_dict.values():
        work_tensor = tensor.detach()
        if work_tensor.dtype not in _FLOAT_DTYPES:
            work_tensor = work_tensor.to(torch.float32)
        total += float(torch.sum(work_tensor * work_tensor).item())
    return total


def joint_update_score(client_update, server_update, mode='joint'):
    """Compute the update strength on writable endpoints for FedRecovery weighting."""
    total = 0.0
    if mode_unlearns_client(mode):
        total += update_dict_l2_norm_sq(client_update)
    if mode_unlearns_server(mode):
        total += update_dict_l2_norm_sq(server_update)
    return max(total, 1e-12)

def model_dict_distance_sq(model_a, model_b):
    """Return the squared parameter L2 distance between two models."""
    if model_a is None or model_b is None:
        return 0.0

    state_a = model_a.state_dict()
    state_b = model_b.state_dict()

    total = 0.0
    for layer_name in state_a.keys():
        tensor_a = state_a[layer_name].detach()
        tensor_b = state_b[layer_name].detach().to(tensor_a.device)

        if tensor_a.dtype not in _FLOAT_DTYPES:
            tensor_a = tensor_a.to(torch.float32)
        if tensor_b.dtype not in _FLOAT_DTYPES:
            tensor_b = tensor_b.to(torch.float32)

        diff = tensor_a - tensor_b
        total += float(torch.sum(diff * diff).item())

    return total


def joint_model_distance(client_model_a, client_model_b,
                         server_model_a, server_model_b,
                         mode='joint'):
    """Compute the combined model distance on writable endpoints."""
    total = 0.0

    if mode_unlearns_client(mode):
        total += model_dict_distance_sq(client_model_a, client_model_b)

    if mode_unlearns_server(mode):
        total += model_dict_distance_sq(server_model_a, server_model_b)

    return float(np.sqrt(max(total, 0.0)))


def apply_additive_update_to_model(model, additive_update, alpha=1.0):
    """Add a parameter update to the model."""
    if additive_update is None:
        return safe_model_copy(model)

    current_state = model.state_dict()
    new_state = {}

    for layer_name, current_param in current_state.items():
        if layer_name not in additive_update:
            new_state[layer_name] = current_param.detach().clone()
            continue

        update_tensor = additive_update[layer_name].to(current_param.device)
        if current_param.dtype in _FLOAT_DTYPES:
            new_state[layer_name] = current_param + float(alpha) * update_tensor.to(current_param.dtype)
        else:
            new_state[layer_name] = current_param.detach().clone()

    new_model = safe_model_copy(model)
    new_model.load_state_dict(new_state)
    return new_model


def normalize_weight_list(weights):
    """Normalize the weights."""
    if not weights:
        return []
    weights = [max(float(w), 0.0) for w in weights]
    total = sum(weights)
    if total <= 0.0:
        return [1.0 / len(weights)] * len(weights)
    return [w / total for w in weights]


def build_training_phase_weights(FL_params, client_data_loaders):
    """Build client aggregation weights for Original training."""
    num_clients = len(client_data_loaders)
    if num_clients == 0:
        return []

    if getattr(FL_params, 'use_custom_weights', False):
        try:
            client_weights = calculate_client_weights(
                FL_params,
                client_data_loaders,
                strategy=getattr(FL_params, 'weight_strategy', 'uniform'),
                is_training_phase='original'
            )
            return normalize_weight_list(client_weights)
        except Exception as exc:
            print(f"Warning: could not compute Original training weights; using uniform weights: {exc}")

    return [1.0 / num_clients] * num_clients


def filter_and_normalize_weights(weights, forget_client_idx=None):
    """Remove the forgotten client and renormalize the weights."""
    if not weights:
        return []
    filtered = [float(w) for idx, w in enumerate(weights) if idx != forget_client_idx]
    return normalize_weight_list(filtered)


def estimate_fedrecovery_noise_std(distance_bound, epsilon, beta, noise_scale=1.0):
    """Estimate the Gaussian noise scale using the FedRecovery formulation."""
    distance_bound = float(max(distance_bound, 0.0))
    epsilon = float(max(epsilon, 0.0))
    beta = float(beta)
    noise_scale = float(max(noise_scale, 0.0))

    if distance_bound <= 0.0 or epsilon <= 0.0 or noise_scale <= 0.0:
        return 0.0

    beta = min(max(beta, 1e-12), 1.0 - 1e-12)
    log_term = np.log(1.0 / beta)
    denominator = np.sqrt(log_term + epsilon) - np.sqrt(log_term)
    if denominator <= 1e-12:
        return 0.0

    sigma = (distance_bound / (np.sqrt(2.0) * denominator)) * noise_scale
    return float(max(sigma, 0.0))


def add_gaussian_noise_to_model(model, std, noise_seed=None):
    """Add independently sampled Gaussian noise to floating-point parameters on CPU or GPU."""
    std = float(max(std, 0.0))
    if std <= 0.0:
        return safe_model_copy(model)

    noisy_model = safe_model_copy(model)
    state = noisy_model.state_dict()

    generators = {}
    base_seed = int(noise_seed) if noise_seed is not None else None

    for layer_name, tensor in state.items():
        if tensor.dtype not in _FLOAT_DTYPES:
            continue

        generator = None
        if base_seed is not None:
            device = tensor.device
            device_key = str(device)
            if device_key not in generators:
                if device.type == 'cuda':
                    gen = torch.Generator(device=device)
                    device_offset = 1000003 * ((device.index or 0) + 1)
                else:
                    gen = torch.Generator(device='cpu')
                    device_offset = 0
                gen.manual_seed(base_seed + device_offset)
                generators[device_key] = gen
            generator = generators[device_key]

        noise = torch.randn(
            tensor.shape,
            generator=generator,
            device=tensor.device,
            dtype=tensor.dtype,
        ) * std
        state[layer_name] = tensor + noise

    noisy_model.load_state_dict(state)
    return noisy_model


def maybe_add_fedrecovery_noise(client_model, server_model, client_update, server_update, FL_params):
    """Add configured noise to the FedRecovery result."""
    if not getattr(FL_params, 'fedrecovery_enable_noise', False):
        return safe_model_copy(client_model), safe_model_copy(server_model), 0.0

    mode = normalize_unlearning_mode(getattr(FL_params, 'unlearning_mode', 'joint'))
    distance_bound = np.sqrt(joint_update_score(client_update, server_update, mode))
    sigma = estimate_fedrecovery_noise_std(
        distance_bound,
        getattr(FL_params, 'fedrecovery_epsilon', 3.0),
        getattr(FL_params, 'fedrecovery_beta', 1e-3),
        getattr(FL_params, 'fedrecovery_noise_scale', 1.0)
    )

    if sigma <= 0.0:
        return safe_model_copy(client_model), safe_model_copy(server_model), 0.0

    base_seed = getattr(FL_params, 'seed', 0)
    noisy_client = safe_model_copy(client_model)
    noisy_server = safe_model_copy(server_model)

    if mode_unlearns_client(mode):
        noisy_client = add_gaussian_noise_to_model(client_model, sigma, noise_seed=base_seed + 131)
    if mode_unlearns_server(mode):
        noisy_server = add_gaussian_noise_to_model(server_model, sigma, noise_seed=base_seed + 719)

    return noisy_client, noisy_server, sigma


def _move_data_to_device(data, device):
    """Recursively move batch values to the requested device."""
    if torch.is_tensor(data):
        return data.to(device)
    if isinstance(data, (list, tuple)):
        return type(data)(_move_data_to_device(item, device) for item in data)
    if isinstance(data, dict):
        return {key: _move_data_to_device(value, device) for key, value in data.items()}
    return data


def _extract_inputs_targets(batch, device):
    """Extract inputs and labels from the batch."""
    batch = _move_data_to_device(batch, device)
    if isinstance(batch, (list, tuple)):
        if len(batch) < 2:
            raise ValueError('Batch must contain at least inputs and targets')
        return batch[0], batch[1]
    if isinstance(batch, dict):
        input_keys = ['inputs', 'input', 'data', 'image', 'images', 'x']
        target_keys = ['targets', 'target', 'label', 'labels', 'y']
        inputs = next((batch[key] for key in input_keys if key in batch), None)
        targets = next((batch[key] for key in target_keys if key in batch), None)
        if inputs is None or targets is None:
            raise ValueError('Could not infer inputs/targets from batch dict')
        return inputs, targets
    raise ValueError(f'Unsupported batch type for gradient reconstruction: {type(batch)}')


def _forward_server_model(server_model, smashed_data):
    """Run the server forward pass with support for multiple output formats."""
    if isinstance(smashed_data, (list, tuple)):
        return server_model(*smashed_data)
    if isinstance(smashed_data, dict):
        return server_model(**smashed_data)
    return server_model(smashed_data)


def _extract_logits(model_output):
    """Extract logits from model output."""
    if torch.is_tensor(model_output):
        return model_output
    if isinstance(model_output, (list, tuple)):
        for item in model_output:
            if torch.is_tensor(item):
                return item
        raise ValueError('Could not find tensor logits in model output list/tuple')
    if isinstance(model_output, dict):
        for key in ['logits', 'output', 'outputs', 'pred', 'prediction']:
            if key in model_output and torch.is_tensor(model_output[key]):
                return model_output[key]
        for value in model_output.values():
            if torch.is_tensor(value):
                return value
        raise ValueError('Could not find tensor logits in model output dict')
    raise ValueError(f'Unsupported model output type: {type(model_output)}')


def _zero_model_grads(model):
    model.zero_grad(set_to_none=True)


def _initialize_grad_accumulator(model):
    grads = {}
    for name, param in model.named_parameters():
        if param.requires_grad and param.dtype in _FLOAT_DTYPES:
            grads[name] = torch.zeros_like(param, dtype=param.dtype, device=param.device)
    return grads


def _finalize_average_gradients(grad_sums, normalizer):
    if normalizer <= 0:
        return {name: tensor.detach().clone() for name, tensor in grad_sums.items()}
    return {name: tensor.detach().clone() / float(normalizer) for name, tensor in grad_sums.items()}


def compute_split_client_gradients(client_model, server_model, client_loader, device, criterion=None):
    """Reconstruct one client's historical client and server gradients at the given checkpoint."""
    criterion = nn.CrossEntropyLoss() if criterion is None else criterion

    old_client_mode = client_model.training
    old_server_mode = server_model.training
    client_model.eval()
    server_model.eval()

    client_grad_sums = _initialize_grad_accumulator(client_model)
    server_grad_sums = _initialize_grad_accumulator(server_model)
    total_samples = 0

    for batch in client_loader:
        inputs, targets = _extract_inputs_targets(batch, device)
        batch_size = int(targets.shape[0]) if hasattr(targets, 'shape') and len(targets.shape) > 0 else 1

        _zero_model_grads(client_model)
        _zero_model_grads(server_model)

        smashed = client_model(inputs)
        outputs = _forward_server_model(server_model, smashed)
        logits = _extract_logits(outputs)
        loss = criterion(logits, targets)
        loss.backward()

        for name, param in client_model.named_parameters():
            if name in client_grad_sums and param.grad is not None:
                client_grad_sums[name] += param.grad.detach() * batch_size

        for name, param in server_model.named_parameters():
            if name in server_grad_sums and param.grad is not None:
                server_grad_sums[name] += param.grad.detach() * batch_size

        total_samples += batch_size

    _zero_model_grads(client_model)
    _zero_model_grads(server_model)

    if old_client_mode:
        client_model.train()
    if old_server_mode:
        server_model.train()

    avg_client_grads = _finalize_average_gradients(client_grad_sums, total_samples)
    avg_server_grads = _finalize_average_gradients(server_grad_sums, total_samples)
    return avg_client_grads, avg_server_grads


def negate_first_layer_parameters(model):
    """Multiply all parameters of the first trainable layer by -1.
    ;; Return a copy of the negated model and the layer prefix, or None
    as the prefix if no eligible layer is found."""
    negated_model = safe_model_copy(model)

    first_prefix = None
    for name, _ in negated_model.named_parameters():
        first_prefix = name.rsplit('.', 1)[0] if '.' in name else name
        break

    if first_prefix is None:
        return negated_model, None

    with torch.no_grad():
        for name, param in negated_model.named_parameters():
            if name == first_prefix or name.startswith(first_prefix + '.'):
                if param.dtype in _FLOAT_DTYPES:
                    param.mul_(-1.0)

    return negated_model, first_prefix


def apply_not_negation_by_mode(client_model, server_model, mode='joint'):
    """Apply one NoT first-layer perturbation for every SFL unlearning mode.

    In ``joint`` mode the client first layer is the single perturbation target;
    the subsequent recovery stage may still update both endpoints.
    """
    mode = mode_unlearning_target_mode(mode)
    out_client = safe_model_copy(client_model)
    out_server = safe_model_copy(server_model)
    negated_layers = {}

    if mode in ['client_only', 'joint']:
        out_client, client_prefix = negate_first_layer_parameters(out_client)
        negated_layers['client'] = client_prefix

    if mode == 'server_only':
        out_server, server_prefix = negate_first_layer_parameters(out_server)
        negated_layers['server'] = server_prefix

    return out_client, out_server, negated_layers


def _sure_layer_prefix(param_name):
    """Map a parameter name to its layer prefix (e.g., conv1.weight to conv1)."""
    return param_name.rsplit('.', 1)[0] if '.' in param_name else param_name


def _is_float_trainable_param(param):
    return param is not None and param.requires_grad and param.dtype in _FLOAT_DTYPES


def _sure_independent_param_features(delta, after, temporal_state=None,
                                       direction_rho=0.9, recency_rho=0.9,
                                       eps=1e-8):
    """Build the eight causal SURE features for one parameter tensor.

    ``temporal_state`` is updated in place and contains only the recursive
    statistics needed by future local epochs.  No raw update history is kept.
    The calculation order is intentionally causal:

      1) C uses the *previous* direction EMA;
      2) Grow uses the *previous* long-term Acc baseline;
      3) direction/accumulation/recency states are committed afterwards.
    """
    delta = delta.detach().float().cpu()
    after = after.detach().float().cpu()
    before = after - delta
    abs_delta = torch.abs(delta)
    abs_after = torch.abs(after)

    state = temporal_state if isinstance(temporal_state, dict) else {}
    previous_count = max(int(state.get('count', 0)), 0)

    previous_direction = state.get('direction_ema')
    if not torch.is_tensor(previous_direction) or tuple(previous_direction.shape) != tuple(delta.shape):
        previous_direction = torch.zeros_like(delta)
        previous_count = 0
    else:
        previous_direction = previous_direction.detach().float().cpu()

    # For Conv/Linear weights, calculate cosine consistency independently for
    # every output channel and broadcast it back to the parameter tensor.  A
    # one-dimensional bias/parameter naturally falls back to scalar sign
    # agreement for each element.
    if delta.dim() >= 2:
        delta_units = delta.reshape(delta.shape[0], -1)
        previous_units = previous_direction.reshape(previous_direction.shape[0], -1)
        numerator = torch.sum(delta_units * previous_units, dim=1)
        denominator = (
            torch.norm(delta_units, p=2, dim=1)
            * torch.norm(previous_units, p=2, dim=1)
        )
        has_direction_units = denominator > float(eps)
        cosine_units = torch.where(
            has_direction_units,
            numerator / (denominator + float(eps)),
            torch.zeros_like(numerator),
        )
        consistency_units = torch.where(
            has_direction_units,
            0.5 * (1.0 + torch.clamp(cosine_units, -1.0, 1.0)),
            torch.full_like(cosine_units, 0.5),
        )
        broadcast_shape = [delta.shape[0]] + [1] * (delta.dim() - 1)
        consistency = consistency_units.reshape(broadcast_shape).expand_as(delta).clone()
    else:
        direction_denom = torch.abs(delta) * torch.abs(previous_direction)
        has_direction = direction_denom > float(eps)
        direction_cosine = torch.where(
            has_direction,
            (delta * previous_direction) / (direction_denom + float(eps)),
            torch.zeros_like(delta),
        )
        consistency = torch.where(
            has_direction,
            0.5 * (1.0 + torch.clamp(direction_cosine, -1.0, 1.0)),
            torch.full_like(delta, 0.5),
        )

    acc_sum_previous = state.get('acc_sum')
    if not torch.is_tensor(acc_sum_previous) or tuple(acc_sum_previous.shape) != tuple(delta.shape):
        acc_sum_previous = torch.zeros_like(abs_delta)
        previous_count = 0
    else:
        acc_sum_previous = acc_sum_previous.detach().float().cpu()

    if previous_count > 0:
        acc_previous = acc_sum_previous / float(previous_count)
    else:
        acc_previous = torch.zeros_like(abs_delta)
    acc_sum = acc_sum_previous + abs_delta
    acc = acc_sum / float(previous_count + 1)

    rec_previous = state.get('rec_ema')
    if previous_count <= 0 or not torch.is_tensor(rec_previous) or tuple(rec_previous.shape) != tuple(delta.shape):
        rec = abs_delta.clone()
    else:
        rec_previous = rec_previous.detach().float().cpu()
        rho_rec = min(max(float(recency_rho), 0.0), 0.999999)
        rec = rho_rec * rec_previous + (1.0 - rho_rec) * abs_delta

    if previous_count > 0:
        grow = torch.relu(rec - acc_previous) / (acc_previous + float(eps))
    else:
        grow = torch.zeros_like(abs_delta)

    if previous_count <= 0:
        direction_ema = delta.clone()
    else:
        rho_direction = min(max(float(direction_rho), 0.0), 0.999999)
        direction_ema = rho_direction * previous_direction + (1.0 - rho_direction) * delta

    if isinstance(temporal_state, dict):
        temporal_state.clear()
        temporal_state.update({
            'direction_ema': direction_ema.detach().float().cpu(),
            'acc_sum': acc_sum.detach().float().cpu(),
            'rec_ema': rec.detach().float().cpu(),
            'count': int(previous_count + 1),
        })

    return {
        'D': abs_delta,
        'A': abs_after,
        'Flip': (torch.sign(after) != torch.sign(before)).to(dtype=torch.float32),
        'C': torch.clamp(consistency, 0.0, 1.0),
        'RUpd': abs_delta / (torch.abs(before) + float(eps)),
        'Acc': acc,
        'Rec': rec,
        'Grow': grow,
    }


def build_layer_updates_from_model(current_model, reference_model=None, eps=1e-8):
    """Construct layer-level and parameter-level update features for SURE.
    ;; Each layer entry includes scalar features D, A, Flip, C, RUpd, Acc, Rec,
    and Grow for layer selection and alpha. param_features stores the same
    keys per parameter, as tensors for channel or neuron alpha.
    ;; Use current minus reference when a reference model exists; otherwise
    use current parameter magnitude as a provisional importance estimate.
    Store parameter-shaped features as float32 tensors on CPU."""
    if current_model is None:
        return {}

    reference_state = reference_model.state_dict() if reference_model is not None else None
    grouped = {}

    def _to_cpu_float(tensor):
        return tensor.detach().float().cpu()

    for name, param in current_model.named_parameters():
        if not _is_float_trainable_param(param):
            continue

        layer_name = _sure_layer_prefix(name)
        cur = param.detach()
        cur_float = _to_cpu_float(cur)
        abs_cur = torch.abs(cur_float)

        has_reference = (
            reference_state is not None
            and name in reference_state
            and tuple(reference_state[name].shape) == tuple(cur.shape)
        )
        if has_reference:
            ref = reference_state[name].detach().to(device=cur.device, dtype=cur.dtype)
            delta = _to_cpu_float(cur - ref)
        else:
            # Use the current parameter state when update history is unavailable.
            delta = cur_float

        # This non-temporal fallback represents the first observation of the
        # independent feature system.  The online path below carries the full
        # recursive C/Acc/Rec/Grow states across local epochs.
        param_feature = _sure_independent_param_features(
            delta,
            cur_float,
            temporal_state={},
            eps=eps,
        )
        if not has_reference:
            # With no reference model theta- is unknown.  Preserve a stable
            # magnitude-only fallback instead of pretending every non-zero
            # parameter crossed zero.
            param_feature['Flip'] = torch.zeros_like(cur_float)
            param_feature['RUpd'] = abs_cur / (torch.mean(abs_cur) + eps)

        item = grouped.setdefault(layer_name, {
            'param_features': {},
            'D_vals': [], 'A_vals': [], 'Flip_vals': [], 'C_vals': [],
            'RUpd_vals': [], 'Acc_vals': [], 'Rec_vals': [], 'Grow_vals': [],
        })
        item['param_features'][name] = param_feature
        item['D_vals'].append(param_feature['D'].mean().detach())
        item['A_vals'].append(param_feature['A'].mean().detach())
        item['Flip_vals'].append(param_feature['Flip'].mean().detach())
        item['C_vals'].append(param_feature['C'].mean().detach())
        item['RUpd_vals'].append(param_feature['RUpd'].mean().detach())
        item['Acc_vals'].append(param_feature['Acc'].mean().detach())
        item['Rec_vals'].append(param_feature['Rec'].mean().detach())
        item['Grow_vals'].append(param_feature['Grow'].mean().detach())

    layer_updates = {}
    for layer_name, vals in grouped.items():
        def mean_stack(key):
            tensors = vals[key]
            if not tensors:
                return torch.tensor(0.0)
            return torch.stack([t.float().cpu() for t in tensors]).mean()

        layer_updates[layer_name] = {
            'D': mean_stack('D_vals'),
            'A': mean_stack('A_vals'),
            'Flip': mean_stack('Flip_vals'),
            'C': mean_stack('C_vals'),
            'RUpd': mean_stack('RUpd_vals'),
            'Acc': mean_stack('Acc_vals'),
            'Rec': mean_stack('Rec_vals'),
            'Grow': mean_stack('Grow_vals'),
            'param_features': vals.get('param_features', {}),
        }

    return layer_updates

def build_layer_updates_from_update_dict(update_dict, current_model=None, eps=1e-8,
                                         temporal_feature_state=None,
                                         before_param_state=None,
                                         direction_rho=0.9,
                                         recency_rho=0.9):
    """
    Build SURE multi-granularity features from one client's own local update dict.

    update_dict is usually one item from training_update_history:
        local_model_after_one_epoch - global_model_before_that_epoch

    The update tensor itself is the main signal.  The online path additionally
    supplies ``before_param_state`` and ``temporal_feature_state`` so all eight
    independent causal features are exact and recursively updated during initial
    training.  ``current_model`` remains only as a legacy/offline approximation.
    """
    if not update_dict:
        return {}

    model_param_map = {}
    if current_model is not None:
        for name, param in current_model.named_parameters():
            if _is_float_trainable_param(param):
                model_param_map[name] = param.detach()

    def _to_cpu_float(tensor):
        return tensor.detach().float().cpu()

    grouped = {}

    # Prefer the model's trainable parameter order; fall back to update_dict order.
    if model_param_map:
        candidate_names = [name for name in model_param_map.keys() if name in update_dict]
    else:
        candidate_names = list(update_dict.keys())

    for name in candidate_names:
        update_tensor = update_dict.get(name)
        if update_tensor is None or not torch.is_tensor(update_tensor):
            continue
        if update_tensor.dtype not in _FLOAT_DTYPES:
            continue

        delta = _to_cpu_float(update_tensor)
        exact_before = None
        if isinstance(before_param_state, dict):
            candidate_before = before_param_state.get(name)
            if torch.is_tensor(candidate_before) and tuple(candidate_before.shape) == tuple(delta.shape):
                exact_before = candidate_before.detach().float().cpu()

        has_parameter_reference = exact_before is not None
        if exact_before is not None:
            after = exact_before + delta
            # Advance the reconstructed local model state for the next local epoch.
            before_param_state[name] = after.detach().float().cpu()
        elif name in model_param_map and tuple(model_param_map[name].shape) == tuple(update_tensor.shape):
            # Legacy/offline fallback: current_model acts as an approximate after-state.
            after = _to_cpu_float(model_param_map[name])
            has_parameter_reference = True
        else:
            # Last-resort fallback retains shape and update information.  Exact A,
            # Flip and RUpd require the online path's reconstructed before-state.
            after = delta.clone()

        param_state = None
        if isinstance(temporal_feature_state, dict):
            param_state = temporal_feature_state.setdefault(name, {})
        param_feature = _sure_independent_param_features(
            delta,
            after,
            temporal_state=param_state,
            direction_rho=direction_rho,
            recency_rho=recency_rho,
            eps=eps,
        )
        if not has_parameter_reference:
            abs_delta = torch.abs(delta)
            param_feature['Flip'] = torch.zeros_like(delta)
            param_feature['RUpd'] = abs_delta / (torch.mean(abs_delta) + eps)

        layer_name = _sure_layer_prefix(name)
        item = grouped.setdefault(layer_name, {
            'param_features': {},
            'D_vals': [], 'A_vals': [], 'Flip_vals': [], 'C_vals': [],
            'RUpd_vals': [], 'Acc_vals': [], 'Rec_vals': [], 'Grow_vals': [],
        })
        item['param_features'][name] = param_feature
        item['D_vals'].append(param_feature['D'].mean().detach())
        item['A_vals'].append(param_feature['A'].mean().detach())
        item['Flip_vals'].append(param_feature['Flip'].mean().detach())
        item['C_vals'].append(param_feature['C'].mean().detach())
        item['RUpd_vals'].append(param_feature['RUpd'].mean().detach())
        item['Acc_vals'].append(param_feature['Acc'].mean().detach())
        item['Rec_vals'].append(param_feature['Rec'].mean().detach())
        item['Grow_vals'].append(param_feature['Grow'].mean().detach())

    return _finalize_grouped_layer_updates(grouped)


def _finalize_grouped_layer_updates(grouped):
    """Convert grouped param_features plus feature value lists into layer_updates."""
    layer_updates = {}
    for layer_name, vals in grouped.items():
        def mean_stack(key):
            tensors = vals.get(key, [])
            if not tensors:
                return torch.tensor(0.0)
            return torch.stack([t.float().cpu() for t in tensors]).mean()

        layer_updates[layer_name] = {
            'D': mean_stack('D_vals'),
            'A': mean_stack('A_vals'),
            'Flip': mean_stack('Flip_vals'),
            'C': mean_stack('C_vals'),
            'RUpd': mean_stack('RUpd_vals'),
            'Acc': mean_stack('Acc_vals'),
            'Rec': mean_stack('Rec_vals'),
            'Grow': mean_stack('Grow_vals'),
            'param_features': vals.get('param_features', {}),
        }
    return layer_updates


def _rebuild_layer_scalars_from_param_features(layer_updates):
    """Recompute layer-level scalar features after combining param_features."""
    rebuilt = {}
    for layer_name, feats in (layer_updates or {}).items():
        param_features = feats.get('param_features', {}) or {}
        item = {'param_features': param_features}
        for key in ['D', 'A', 'Flip', 'C', 'RUpd', 'Acc', 'Rec', 'Grow']:
            vals = []
            for pf in param_features.values():
                if key in pf and torch.is_tensor(pf[key]):
                    vals.append(pf[key].detach().float().mean().cpu())
            if vals:
                item[key] = torch.stack(vals).mean()
            else:
                value = feats.get(key, torch.tensor(0.0))
                item[key] = value.detach().float().cpu() if torch.is_tensor(value) else torch.tensor(float(value))
        rebuilt[layer_name] = item
    return rebuilt


def combine_layer_update_groups(layer_update_groups, aggregation='mean'):
    """
    Combine multiple update groups from the same forgotten client into one SURE input.

    aggregation:
      - 'mean': stable average contribution across rounds.
      - 'max':  keeps the strongest per-parameter signal observed in any round.
      - 'sum':  cumulative contribution magnitude across rounds.
    """
    groups = [g for g in (layer_update_groups or []) if g]
    if not groups:
        return {}

    aggregation = str(aggregation or 'mean').strip().lower()
    if aggregation not in {'mean', 'max', 'sum'}:
        aggregation = 'mean'

    combined = {}
    counts = {}
    for group in groups:
        for layer_name, feats in group.items():
            dst_layer = combined.setdefault(layer_name, {'param_features': {}})
            dst_count_layer = counts.setdefault(layer_name, {})
            param_features = feats.get('param_features', {}) or {}
            for param_name, pf in param_features.items():
                dst_pf = dst_layer['param_features'].setdefault(param_name, {})
                dst_count_pf = dst_count_layer.setdefault(param_name, {})
                for key in ['D', 'A', 'Flip', 'C', 'RUpd', 'Acc', 'Rec', 'Grow']:
                    if key not in pf or not torch.is_tensor(pf[key]):
                        continue
                    tensor = pf[key].detach().float().cpu()
                    if key not in dst_pf:
                        dst_pf[key] = tensor.clone()
                        dst_count_pf[key] = 1
                    else:
                        if tuple(dst_pf[key].shape) != tuple(tensor.shape):
                            continue
                        if aggregation == 'max':
                            dst_pf[key] = torch.maximum(dst_pf[key], tensor)
                        else:
                            dst_pf[key] += tensor
                        dst_count_pf[key] += 1

    if aggregation == 'mean':
        for layer_name, param_counts in counts.items():
            for param_name, key_counts in param_counts.items():
                pf = combined[layer_name]['param_features'][param_name]
                for key, count in key_counts.items():
                    if count > 0:
                        pf[key] = pf[key] / float(count)

    # For sum/max no division is needed. Recompute scalar layer features from param tensors.
    return _rebuild_layer_scalars_from_param_features(combined)



# ==================== SURE temporal dynamic-beta alpha ====================

_TEMPORAL_ALPHA_SOURCES = {
    'temporal_beta_local_epoch_update_history',
    'forget_client_temporal_beta_local_epoch_update_history',
    'client_temporal_beta_local_epoch_update_history',
    'temporal_local_epoch_update_history',
    'client_temporal_update_history',
}


def _is_temporal_beta_alpha_source(alpha_source):
    return str(alpha_source or '').strip().lower() in _TEMPORAL_ALPHA_SOURCES


def _update_dict_strength(update_dict):
    """Return ||update||_2 over floating tensors; used as round/local strength."""
    if not update_dict:
        return 0.0
    total = 0.0
    for tensor in update_dict.values():
        if not torch.is_tensor(tensor) or tensor.dtype not in _FLOAT_DTYPES:
            continue
        t = tensor.detach().float().cpu()
        total += float(torch.sum(t * t).item())
    return float(np.sqrt(max(total, 0.0)))


_SURE_FEATURE_KEYS = ['D', 'A', 'Flip', 'C', 'RUpd', 'Acc', 'Rec', 'Grow']


def _sure_normalize_vector_minmax(values, eps=1e-8):
    """Min-max normalize one flattened feature vector to [0, 1].

    If the feature has no signal (all values are zero), keep it as zero. If it
    has a constant non-zero value, assign 0.5 because it has strength but no
    cross-layer discrimination.
    """
    if not torch.is_tensor(values) or values.numel() == 0:
        return values
    v = values.detach().float().cpu()
    v_min = v.min()
    v_max = v.max()
    v_range = v_max - v_min
    if float(v_max.item()) <= eps:
        return torch.zeros_like(v, dtype=torch.float32)
    if float(v_range.item()) <= eps:
        return torch.full_like(v, 0.5, dtype=torch.float32)
    return torch.clamp((v - v_min) / (v_range + eps), 0.0, 1.0)


def normalize_round_features_cross_layer(round_updates, rupd_clip_percentile=99.0,
                                         grow_clip_percentile=99.0, eps=1e-8):
    """Feature-wise cross-layer normalization for one global-epoch signal.

    For every feature key, all parameter tensors from all layers are flattened
    together and normalized jointly. This makes D/A/Flip/C/RUpd/Acc/Rec/Grow
    comparable before S_phys/S_mag are computed. RUpd and Grow are clipped by
    current-round percentiles before min-max normalization to suppress ratios
    that explode around a near-zero denominator.
    """
    if not round_updates:
        return {}

    # Avoid mutating the original round_updates in case it is reused by logs.
    normalized = copy.deepcopy(round_updates)
    clip_percent = float(rupd_clip_percentile)
    clip_percent = min(max(clip_percent, 0.0), 100.0)
    grow_clip_percent = float(grow_clip_percentile)
    grow_clip_percent = min(max(grow_clip_percent, 0.0), 100.0)

    for key in _SURE_FEATURE_KEYS:
        refs = []
        flat_parts = []
        for layer_name, feats in (normalized or {}).items():
            for param_name, pf in (feats.get('param_features', {}) or {}).items():
                tensor = pf.get(key)
                if not torch.is_tensor(tensor):
                    continue
                t = tensor.detach().float().cpu()
                refs.append((layer_name, param_name, t.shape, t.numel()))
                flat_parts.append(t.reshape(-1))
        if not flat_parts:
            continue

        flat = torch.cat(flat_parts)
        key_clip_percent = clip_percent if key == 'RUpd' else grow_clip_percent
        if key in {'RUpd', 'Grow'} and flat.numel() > 0 and key_clip_percent < 100.0:
            try:
                threshold = torch.quantile(flat, key_clip_percent / 100.0)
            except Exception:
                threshold = torch.tensor(
                    float(np.percentile(flat.numpy(), key_clip_percent)),
                    dtype=flat.dtype,
                )
            if torch.isfinite(threshold):
                flat = torch.clamp(flat, min=0.0, max=float(threshold.item()))
            else:
                flat = torch.clamp(flat, min=0.0)
        elif key in {'RUpd', 'Grow'}:
            flat = torch.clamp(flat, min=0.0)

        flat_norm = _sure_normalize_vector_minmax(flat, eps=eps)
        offset = 0
        for layer_name, param_name, shape, numel in refs:
            next_offset = offset + int(numel)
            value = flat_norm[offset:next_offset].reshape(tuple(shape)).clone()
            normalized[layer_name]['param_features'][param_name][key] = value
            offset = next_offset

    return _rebuild_layer_scalars_from_param_features(normalized)


def _extract_client_local_epoch_update_entries(update_history, side, client_id):
    """Extract sorted local-epoch update entries for one client and one SFL side."""
    if not update_history:
        return []
    side = str(side).strip().lower()
    if side == 'client':
        role = update_history.get('federated_aggregation_server', {})
        entries = role.get('client_local_epoch_update_history', []) or []
        update_key = 'client_update'
    elif side == 'server':
        role = update_history.get('split_server', {})
        entries = role.get('server_local_epoch_update_history', []) or []
        update_key = 'server_update'
    else:
        return []

    client_id = int(client_id)
    result = []
    for entry in entries:
        try:
            cid = int(entry.get('client_id', -1))
        except (TypeError, ValueError):
            continue
        if cid != client_id:
            continue
        update = entry.get(update_key)
        if not update:
            continue
        try:
            epoch = int(entry.get('epoch', entry.get('global_epoch', 0)))
        except (TypeError, ValueError):
            epoch = 0
        try:
            local_epoch = int(entry.get('local_epoch', 0))
        except (TypeError, ValueError):
            local_epoch = 0
        result.append({
            'epoch': epoch,
            'local_epoch': local_epoch,
            'client_id': cid,
            'update': copy_update_dict(update),
            'strength': _update_dict_strength(update),
        })
    result.sort(key=lambda x: (x['epoch'], x['local_epoch']))
    return result


def _list_client_ids_with_local_epoch_history(update_history, side):
    if not update_history:
        return []
    side = str(side).strip().lower()
    if side == 'client':
        entries = (update_history.get('federated_aggregation_server', {})
                   .get('client_local_epoch_update_history', []) or [])
    elif side == 'server':
        entries = (update_history.get('split_server', {})
                   .get('server_local_epoch_update_history', []) or [])
    else:
        return []
    ids = set()
    for entry in entries:
        try:
            ids.add(int(entry.get('client_id', -1)))
        except (TypeError, ValueError):
            pass
    return sorted(cid for cid in ids if cid >= 0)


def _group_local_entries_by_global_epoch(entries):
    grouped = {}
    for entry in entries:
        grouped.setdefault(int(entry.get('epoch', 0)), []).append(entry)
    result = []
    for epoch in sorted(grouped.keys()):
        items = sorted(grouped[epoch], key=lambda x: int(x.get('local_epoch', 0)))
        result.append((epoch, items))
    return result


def _weighted_mix_layer_update_groups(layer_update_groups, weights=None, max_mix=0.3):
    """Combine local-epoch groups inside one global epoch into one round signal.

    For each ordinary feature tensor:
        round_feature = (1-rho) * weighted_mean(local_features)
                        + rho * max(local_features)
    Flip is treated as a sign-change count across local epochs, so it is summed
    instead of being averaged. This lets layer/channel/neuron-level Flip values
    range from 0 to the number of local epochs in the current global epoch.
    """
    groups = [g for g in (layer_update_groups or []) if g]
    if not groups:
        return {}
    if weights is None or len(weights) != len(groups):
        weights = [1.0 / len(groups)] * len(groups)
    weights = [max(float(w), 0.0) for w in weights]
    total_weight = sum(weights)
    if total_weight <= 0.0:
        weights = [1.0 / len(groups)] * len(groups)
    else:
        weights = [w / total_weight for w in weights]
    rho = float(min(max(max_mix, 0.0), 1.0))

    combined = {}
    max_store = {}
    for group, weight in zip(groups, weights):
        for layer_name, feats in group.items():
            dst_layer = combined.setdefault(layer_name, {'param_features': {}})
            max_layer = max_store.setdefault(layer_name, {'param_features': {}})
            for param_name, pf in (feats.get('param_features', {}) or {}).items():
                dst_pf = dst_layer['param_features'].setdefault(param_name, {})
                max_pf = max_layer['param_features'].setdefault(param_name, {})
                for key in _SURE_FEATURE_KEYS:
                    if key not in pf or not torch.is_tensor(pf[key]):
                        continue
                    tensor = pf[key].detach().float().cpu()
                    if key not in dst_pf:
                        if key == 'Flip':
                            dst_pf[key] = tensor.clone()
                        else:
                            dst_pf[key] = tensor.clone() * float(weight)
                        max_pf[key] = tensor.clone()
                    else:
                        if tuple(dst_pf[key].shape) != tuple(tensor.shape):
                            continue
                        if key == 'Flip':
                            # Count how many local epochs changed sign for each parameter unit.
                            dst_pf[key] += tensor
                        else:
                            dst_pf[key] += tensor * float(weight)
                        max_pf[key] = torch.maximum(max_pf[key], tensor)

    if rho > 0.0:
        for layer_name, layer in combined.items():
            for param_name, pf in (layer.get('param_features', {}) or {}).items():
                max_pf = (max_store.get(layer_name, {}).get('param_features', {}) or {}).get(param_name, {})
                for key, tensor in list(pf.items()):
                    if key == 'Flip':
                        # Flip is already a cross-local-epoch count; do not pull it back to [0, 1].
                        continue
                    if key in max_pf and torch.is_tensor(max_pf[key]) and tuple(max_pf[key].shape) == tuple(tensor.shape):
                        pf[key] = (1.0 - rho) * tensor + rho * max_pf[key]

    return _rebuild_layer_scalars_from_param_features(combined)


def combine_local_epoch_groups_for_round(layer_update_groups, update_dicts=None, aggregation='weighted_mean_max', max_mix=0.3):
    aggregation = str(aggregation or 'weighted_mean_max').strip().lower()
    if aggregation in {'mean', 'max', 'sum'}:
        return combine_layer_update_groups(layer_update_groups, aggregation=aggregation)

    strengths = [_update_dict_strength(u) for u in (update_dicts or [])]
    if not strengths or len(strengths) != len(layer_update_groups):
        weights = None
    else:
        total = sum(strengths)
        weights = [s / total for s in strengths] if total > 0 else None
    return _weighted_mix_layer_update_groups(layer_update_groups, weights=weights, max_mix=max_mix)


def _compute_temporal_H_from_features(param_features, lambda_phys=0.5, lambda_mag=0.5):
    """Compute H after feature-wise cross-layer normalization.

    The four physical features and the four magnitude features use equal weights.
    """
    return (
        float(lambda_phys) * (
            0.25 * param_features['D'] + 0.25 * param_features['A']
            + 0.25 * param_features['Flip'] + 0.25 * param_features['C']
        )
        + float(lambda_mag) * (
            0.25 * param_features['RUpd'] + 0.25 * param_features['Acc']
            + 0.25 * param_features['Rec'] + 0.25 * param_features['Grow']
        )
    ).detach().float().cpu()


def _round_layer_updates_to_M_map(round_updates, round_strength, running_max_strength,
                                  lambda_phys=0.5, lambda_mag=0.5,
                                  rupd_clip_percentile=99.0,
                                  grow_clip_percentile=99.0):
    """Convert one global-epoch batch update to normalized importance M tensors.

    Pipeline:
      1) feature-wise cross-layer normalization, with RUpd percentile clipping;
      2) equal-weight S_phys/S_mag H computation;
      3) cross-layer min-max normalization of H;
      4) round-strength gain.
    """
    round_updates = normalize_round_features_cross_layer(
        round_updates,
        rupd_clip_percentile=rupd_clip_percentile,
        grow_clip_percentile=grow_clip_percentile,
    )
    h_map = {}
    layer_map = {}
    flat_scores = []
    for layer_name, feats in (round_updates or {}).items():
        for param_name, pf in (feats.get('param_features', {}) or {}).items():
            if not all(k in pf for k in ['D', 'A', 'Flip', 'C', 'RUpd', 'Acc', 'Rec', 'Grow']):
                continue
            H = _compute_temporal_H_from_features(pf, lambda_phys=lambda_phys, lambda_mag=lambda_mag)
            h_map[param_name] = H
            layer_map[param_name] = layer_name
            flat_scores.append(H.reshape(-1))

    if not flat_scores:
        return {}, layer_map, 0.0

    all_scores = torch.cat(flat_scores)
    h_min = all_scores.min()
    h_max = all_scores.max()
    h_range = h_max - h_min
    if float(h_range.item()) <= 1e-12:
        normalized_map = {name: torch.full_like(H, 0.5, dtype=torch.float32) for name, H in h_map.items()}
    else:
        normalized_map = {name: torch.clamp((H - h_min) / (h_range + 1e-8), 0.0, 1.0) for name, H in h_map.items()}

    denom = max(float(running_max_strength), 1e-12)
    round_gain = float(min(max(float(round_strength) / denom, 0.0), 1.0))
    normalized_map = {name: torch.clamp(M * round_gain, 0.0, 1.0) for name, M in normalized_map.items()}
    return normalized_map, layer_map, round_gain


def _dynamic_beta_tensor(M, R_prev, round_index, total_rounds, FL_params):
    """Compute beta_{c,r,u} from history updates only; shape follows M."""
    beta_min = float(getattr(FL_params, 'sure_beta_min', 0.50))
    beta_max = float(getattr(FL_params, 'sure_beta_max', 0.98))
    beta_early = float(getattr(FL_params, 'sure_beta_early', 0.85))
    beta_late = float(getattr(FL_params, 'sure_beta_late', 0.97))
    beta_tau = max(float(getattr(FL_params, 'sure_beta_tau', 3.0)), 1e-6)
    beta_eta = float(getattr(FL_params, 'sure_beta_eta', 0.25))
    response_new = float(getattr(FL_params, 'sure_beta_response_new', 1.0))
    response_late = float(getattr(FL_params, 'sure_beta_response_late', 0.5))

    r = max(int(round_index), 0)
    base = beta_early + (beta_late - beta_early) * (1.0 - float(np.exp(-float(r) / beta_tau)))
    if total_rounds <= 1:
        late_factor = 0.0
    else:
        late_factor = float(r) / float(max(total_rounds - 1, 1))
    D = response_new * torch.relu(M - R_prev) + response_late * late_factor * M
    beta = torch.clamp(torch.full_like(M, float(base)) - beta_eta * D, beta_min, beta_max)
    return beta


def _tensor_stats_dict(tensor):
    if not torch.is_tensor(tensor) or tensor.numel() == 0:
        return {'mean': 0.0, 'min': 0.0, 'max': 0.0, 'std': 0.0}
    flat = tensor.detach().float().cpu().reshape(-1)
    return {
        'mean': float(flat.mean().item()),
        'min': float(flat.min().item()),
        'max': float(flat.max().item()),
        'std': float(flat.std(unbiased=False).item()) if flat.numel() > 1 else 0.0,
    }


def _channel_importance_from_tensor(tensor):
    if not torch.is_tensor(tensor) or tensor.dim() == 0:
        return None
    t = tensor.detach().float().cpu()
    if t.dim() == 1:
        return torch.clamp(t, 0.0, 1.0)
    return torch.clamp(t.reshape(t.shape[0], -1).mean(dim=1), 0.0, 1.0)


def _alpha_from_importance(importance, FL_params):
    """Map normalized importance directly to the only supported endpoint, -R."""
    return -torch.clamp(importance.detach().float().cpu(), 0.0, 1.0)


def _build_temporal_precomputed_layer_updates(R_state, param_to_layer, beta_values_by_layer, FL_params, total_rounds):
    grouped = {}
    for param_name, R in R_state.items():
        layer_name = param_to_layer.get(param_name, _sure_layer_prefix(param_name))
        R = torch.clamp(R.detach().float().cpu(), 0.0, 1.0)
        alpha_tensor = _alpha_from_importance(R, FL_params)
        channel_importance = _channel_importance_from_tensor(R)
        channel_alpha = _alpha_from_importance(channel_importance, FL_params) if channel_importance is not None else None

        pf = {
            # Keep ordinary feature keys for debugging/backward compatibility.
            'D': R, 'A': R, 'Flip': torch.zeros_like(R), 'C': R,
            'RUpd': R, 'Acc': R, 'Rec': R, 'Grow': R,
            # Precomputed temporal alpha consumed directly by SURENegationController.
            'precomputed_neuron_alpha': alpha_tensor,
            'precomputed_neuron_importance': R,
        }
        if channel_alpha is not None:
            pf['precomputed_channel_alpha'] = channel_alpha
            pf['precomputed_channel_importance'] = channel_importance

        item = grouped.setdefault(layer_name, {'param_features': {}})
        item['param_features'][param_name] = pf

    layer_updates = _rebuild_layer_scalars_from_param_features(grouped)
    for layer_name, feats in layer_updates.items():
        param_features = feats.get('param_features', {}) or {}
        importance_values = []
        for pf in param_features.values():
            imp = pf.get('precomputed_neuron_importance')
            if torch.is_tensor(imp):
                importance_values.append(imp.reshape(-1))
        if importance_values:
            layer_importance = torch.clamp(torch.cat(importance_values).mean(), 0.0, 1.0)
        else:
            layer_importance = torch.tensor(0.0)
        feats['precomputed_layer_importance'] = layer_importance
        feats['precomputed_layer_alpha'] = _alpha_from_importance(layer_importance, FL_params).reshape(())
        feats['temporal_round_count'] = int(total_rounds)
        if layer_name in beta_values_by_layer and beta_values_by_layer[layer_name]:
            feats['temporal_beta_stats'] = _tensor_stats_dict(torch.cat(beta_values_by_layer[layer_name]))
        else:
            feats['temporal_beta_stats'] = {}
    return layer_updates


def build_temporal_layer_updates_from_client_history(FL_params, side, current_model=None, client_id=None):
    """Build final temporal-beta alpha features for one client.

    Time unit: one global epoch. Inside one global epoch, all local epochs of the
    same client are combined into one batch importance M_{c,r}. Across global
    epochs, M_{c,r} is fused with the previous state R_{c,r-1} using dynamic beta.
    """
    update_history = (
        getattr(FL_params, 'training_update_history', None)
        or getattr(FL_params, 'role_history', None)
        or getattr(FL_params, 'update_history', None)
    )
    if client_id is None:
        client_id = int(getattr(FL_params, 'forget_client_idx', 0))
    client_id = int(client_id)

    entries = _extract_client_local_epoch_update_entries(update_history, side, client_id)
    if not entries:
        return {}, {
            'client_id': client_id,
            'side': side,
            'source_used': 'temporal_beta_missing_local_epoch_history',
            'round_count': 0,
            'local_update_count': 0,
        }

    grouped_rounds = _group_local_entries_by_global_epoch(entries)
    max_rounds = int(getattr(FL_params, 'sure_temporal_max_rounds', 0) or 0)
    if max_rounds > 0 and len(grouped_rounds) > max_rounds:
        grouped_rounds = grouped_rounds[-max_rounds:]

    round_aggregation = str(getattr(FL_params, 'sure_temporal_intra_round_aggregation', 'weighted_mean_max')).strip().lower()
    max_mix = float(getattr(FL_params, 'sure_temporal_intra_round_max_mix', 0.3))
    lambda_phys = float(getattr(FL_params, 'lambda_phys', 0.5))
    lambda_mag = float(getattr(FL_params, 'lambda_mag', 0.5))
    rupd_clip_percentile = float(getattr(FL_params, 'sure_rupd_clip_percentile', 99.0))
    grow_clip_percentile = float(getattr(FL_params, 'sure_grow_clip_percentile', 99.0))
    direction_rho = float(getattr(FL_params, 'sure_direction_ema_rho', 0.9))
    recency_rho = float(getattr(FL_params, 'sure_recency_ema_rho', 0.9))
    temporal_feature_state = {}

    # Pre-build every global-round batch signal.
    round_updates_list = []
    round_strengths = []
    local_update_count = 0
    for epoch, local_entries in grouped_rounds:
        local_update_dicts = [entry['update'] for entry in local_entries if entry.get('update')]
        local_update_count += len(local_update_dicts)
        local_groups = [
            build_layer_updates_from_update_dict(
                update_dict,
                current_model=current_model,
                temporal_feature_state=temporal_feature_state,
                direction_rho=direction_rho,
                recency_rho=recency_rho,
            )
            for update_dict in local_update_dicts
        ]
        local_groups = [group for group in local_groups if group]
        if not local_groups:
            continue
        round_updates = combine_local_epoch_groups_for_round(
            local_groups,
            update_dicts=local_update_dicts,
            aggregation=round_aggregation,
            max_mix=max_mix,
        )
        round_strength = float(sum(_update_dict_strength(u) for u in local_update_dicts))
        round_updates_list.append((epoch, round_updates, round_strength, len(local_update_dicts)))
        round_strengths.append(round_strength)

    if not round_updates_list:
        return {}, {
            'client_id': client_id,
            'side': side,
            'source_used': 'temporal_beta_empty_round_updates',
            'round_count': 0,
            'local_update_count': local_update_count,
        }

    R_state = {}
    param_to_layer = {}
    beta_values_by_layer = {}
    running_max_strength = 0.0
    total_rounds = len(round_updates_list)

    for r_idx, (epoch, round_updates, round_strength, _) in enumerate(round_updates_list):
        running_max_strength = max(running_max_strength, float(round_strength))
        M_map, round_layer_map, round_gain = _round_layer_updates_to_M_map(
            round_updates,
            round_strength=round_strength,
            running_max_strength=running_max_strength,
            lambda_phys=lambda_phys,
            lambda_mag=lambda_mag,
            rupd_clip_percentile=rupd_clip_percentile,
            grow_clip_percentile=grow_clip_percentile,
        )
        for param_name, M in M_map.items():
            layer_name = round_layer_map.get(param_name, _sure_layer_prefix(param_name))
            param_to_layer[param_name] = layer_name
            M = torch.clamp(M.detach().float().cpu(), 0.0, 1.0)
            if param_name not in R_state:
                R_state[param_name] = M.clone()
            else:
                R_prev = R_state[param_name]
                if tuple(R_prev.shape) != tuple(M.shape):
                    R_state[param_name] = M.clone()
                    continue
                beta = _dynamic_beta_tensor(M, R_prev, r_idx, total_rounds, FL_params)
                R_state[param_name] = torch.clamp(beta * R_prev + (1.0 - beta) * M, 0.0, 1.0)
                beta_values_by_layer.setdefault(layer_name, []).append(beta.detach().float().reshape(-1).cpu())

        # Parameters not updated in this round keep their previous state. This is safer
        # than forcing M=0 for sparse histories, and matches the meaning of missing update.

    layer_updates = _build_temporal_precomputed_layer_updates(
        R_state,
        param_to_layer,
        beta_values_by_layer,
        FL_params,
        total_rounds=total_rounds,
    )
    temporal_info = {
        'client_id': client_id,
        'side': side,
        'source_used': 'temporal_beta_local_epoch_update_history',
        'round_count': total_rounds,
        'local_update_count': local_update_count,
        'round_aggregation': round_aggregation,
        'max_mix': max_mix,
        'rupd_clip_percentile': rupd_clip_percentile,
        'grow_clip_percentile': grow_clip_percentile,
        'feature_normalization': 'feature_wise_cross_layer_before_H; H_cross_layer_after_H',
        'feature_weights': 'phys=0.25 each; mag=0.25 each',
        'feature_formula_version': 'independent_causal_v1',
        'direction_ema_rho': direction_rho,
        'recency_ema_rho': recency_rho,
        'flip_aggregation': 'sum_count_across_local_epochs',
        'round_strength_min': float(min(round_strengths)) if round_strengths else 0.0,
        'round_strength_max': float(max(round_strengths)) if round_strengths else 0.0,
    }
    return layer_updates, temporal_info


def build_temporal_layer_updates_for_all_clients(FL_params, side, current_model=None):
    """Compute temporal-beta final alpha features for every client with history."""
    update_history = (
        getattr(FL_params, 'training_update_history', None)
        or getattr(FL_params, 'role_history', None)
        or getattr(FL_params, 'update_history', None)
    )
    client_ids = _list_client_ids_with_local_epoch_history(update_history, side)
    cache = {}
    infos = {}
    for client_id in client_ids:
        layer_updates, info = build_temporal_layer_updates_from_client_history(
            FL_params, side, current_model=current_model, client_id=client_id
        )
        if layer_updates:
            cache[int(client_id)] = layer_updates
            infos[int(client_id)] = info
    return cache, infos


def _sure_importance_method(FL_params):
    method = str(
        getattr(FL_params, 'sure_importance_method', 'legacy_temporal_features')
    ).strip().lower().replace('-', '_')
    aliases = {
        'online_fisher': 'fisher',
        'final_fisher': 'fisher',
        'final_model_fisher': 'fisher',
        'final_wanda': 'wanda',
        'final_model_wanda': 'wanda',
    }
    return aliases.get(method, method)


def _sure_uses_online_fisher(FL_params):
    """Compatibility name for post-training importance estimators."""
    return _sure_importance_method(FL_params) in {'fisher', 'wanda'}


def _sure_fisher_importance_mode(FL_params):
    mode = str(
        getattr(FL_params, 'sure_fisher_importance_mode', 'fisher_parameter_magnitude2')
    ).strip().lower().replace('-', '_')
    aliases = {
        'final_fisher': 'fisher2',
        'final_model_fisher': 'fisher2',
        'final_theta2_fisher': 'fisher_parameter_magnitude2',
        'final_model_fisher_parameter_magnitude': 'fisher_parameter_magnitude2',
    }
    mode = aliases.get(mode, mode)
    valid_modes = {
        'fisher2',
        'fisher_parameter_magnitude2',
    }
    if mode not in valid_modes:
        raise ValueError(
            'Training-accumulated Fisher modes are no longer supported. '
            'sure_fisher_importance_mode must be one of '
            f'{sorted(valid_modes)}, got {mode!r}'
        )
    return mode


def _sure_uses_final_model_fisher(FL_params):
    return _sure_fisher_importance_mode(FL_params) in {
        'fisher2',
        'fisher_parameter_magnitude2',
    }


def initialize_sure_online_state(FL_params, planned_rounds_by_client):
    """Initialize the online importance state used during Original training."""
    planned = {
        int(client_id): max(int(total_rounds), 1)
        for client_id, total_rounds in (planned_rounds_by_client or {}).items()
    }
    FL_params.sure_planned_total_rounds_by_client = planned
    if _sure_uses_online_fisher(FL_params):
        FL_params._sure_online_fisher_state = {'client': {}, 'server': {}}
        FL_params._sure_online_temporal_state = {'client': {}, 'server': {}}
    else:
        FL_params._sure_online_temporal_state = {'client': {}, 'server': {}}
    # A fresh initial training must not accidentally consume state from an earlier run.
    for side in ('client', 'server'):
        setattr(FL_params, f'sure_temporal_{side}_R_cache', {})
        setattr(FL_params, f'sure_temporal_{side}_alpha_cache', {})
        setattr(FL_params, f'sure_temporal_{side}_alpha_info', {})
    if _sure_uses_online_fisher(FL_params):
        method = _sure_importance_method(FL_params)
        detail = (_sure_fisher_importance_mode(FL_params)
                  if method == 'fisher' else 'abs_weight_times_activation_rms')
        print(
            f"[SURE-Importance] final-model estimation selected; method={method}, "
            f"detail={detail}, planned T_c={planned}"
        )
    else:
        print(f"[SURE-Online] initialized legacy temporal states; planned T_c={planned}")


def _accumulate_sure_final_fisher_batch(FL_params, side, client_id, model, sample_count):
    """
    Accumulate a batch only during the post-training selected-model scan.

    CrossEntropyLoss uses a batch mean, so this path stores the sample-count
    weighted squared batch gradient. It is an efficient batch empirical-Fisher
    approximation and deliberately excludes FedProx gradients.
    """
    if not _sure_uses_online_fisher(FL_params) or model is None:
        return
    side = str(side).strip().lower()
    if side not in {'client', 'server'}:
        raise ValueError(f'Unsupported Fisher side: {side!r}')
    state_root = getattr(FL_params, '_sure_online_fisher_state', None)
    if not isinstance(state_root, dict):
        raise RuntimeError('SURE online Fisher state was not initialized before training.')

    client_id = int(client_id)
    weight = max(int(sample_count), 1)
    side_states = state_root.setdefault(side, {})
    state = side_states.setdefault(client_id, {
        'fisher_sum': {},
        'param_to_layer': {},
        'sample_count': 0,
        'batch_count': 0,
    })

    for name, param in model.named_parameters():
        grad = param.grad
        if grad is None or not torch.is_floating_point(param):
            continue
        grad_value = grad.detach()
        if grad_value.is_sparse:
            grad_value = grad_value.to_dense()
        contribution = grad_value.float().pow(2).mul(float(weight)).cpu()
        previous = state['fisher_sum'].get(name)
        if previous is None or tuple(previous.shape) != tuple(contribution.shape):
            state['fisher_sum'][name] = contribution.clone()
        else:
            previous.add_(contribution)
        state['param_to_layer'][name] = _sure_layer_prefix(name)

    state['sample_count'] += weight
    state['batch_count'] += 1


def _sure_estimate_final_model_fisher(FL_params, final_client_model,
                                        final_server_model, client_loaders):
    """Estimate per-client diagonal empirical Fisher once on the selected model."""
    if final_client_model is None or final_server_model is None:
        raise ValueError('Final-model Fisher requires both selected Original model endpoints.')
    if client_loaders is None:
        raise ValueError('Final-model Fisher requires the Original client training loaders.')

    use_gpu = bool(getattr(FL_params, 'use_gpu', True))
    cuda_state = bool(getattr(FL_params, 'cuda_state', torch.cuda.is_available()))
    device = torch.device(
        'cuda' if use_gpu and cuda_state and torch.cuda.is_available() else 'cpu'
    )
    client_model = safe_model_copy(final_client_model).to(device)
    server_model = safe_model_copy(final_server_model).to(device)
    # Fisher must not alter the selected model's BN buffers or dropout behavior.
    client_model.eval()
    server_model.eval()
    criterion = nn.CrossEntropyLoss()
    FL_params._sure_online_fisher_state = {'client': {}, 'server': {}}

    try:
        with torch.enable_grad():
            for client_id, loader in enumerate(client_loaders):
                for data, target in loader:
                    data = data.to(device)
                    target = target.to(device)
                    client_model.zero_grad(set_to_none=True)
                    server_model.zero_grad(set_to_none=True)

                    activations = client_model(data)
                    logits = server_model(activations)
                    loss = criterion(logits, target)
                    loss.backward()

                    sample_count = int(target.size(0))
                    _accumulate_sure_final_fisher_batch(
                        FL_params, 'client', client_id, client_model, sample_count
                    )
                    _accumulate_sure_final_fisher_batch(
                        FL_params, 'server', client_id, server_model, sample_count
                    )
    finally:
        client_model.zero_grad(set_to_none=True)
        server_model.zero_grad(set_to_none=True)
        del client_model, server_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _sure_wanda_input_statistics(module, module_input):
    if not module_input or not torch.is_tensor(module_input[0]):
        return None, 0
    values = module_input[0].detach().float()
    if isinstance(module, nn.Linear):
        if values.shape[-1] != module.in_features:
            return None, 0
        rows = values.reshape(-1, module.in_features)
        return rows.pow(2).sum(dim=0).cpu(), int(rows.shape[0])
    if isinstance(module, nn.Conv2d):
        patches = F.unfold(
            values,
            kernel_size=module.kernel_size,
            dilation=module.dilation,
            padding=module.padding,
            stride=module.stride,
        )
        if patches.numel() == 0:
            return None, 0
        return patches.pow(2).sum(dim=(0, 2)).cpu(), int(patches.shape[0] * patches.shape[2])
    return None, 0


def _sure_register_wanda_hooks(FL_params, model, side, active_client):
    handles = []
    state_root = FL_params._sure_online_fisher_state
    for module_name, module in model.named_modules():
        if not isinstance(module, (nn.Conv2d, nn.Linear)):
            continue
        parameter_name = f'{module_name}.weight' if module_name else 'weight'

        def capture(current_module, module_input, _output,
                    parameter_name=parameter_name, module_name=module_name):
            client_id = active_client.get('client_id')
            if client_id is None:
                return
            squared_sum, observation_count = _sure_wanda_input_statistics(
                current_module,
                module_input,
            )
            if squared_sum is None or observation_count <= 0:
                return
            side_states = state_root.setdefault(side, {})
            state = side_states.setdefault(int(client_id), {
                'wanda_activation_sq_sum': {},
                'wanda_activation_count': {},
                'param_to_layer': {},
                'sample_count': 0,
                'batch_count': 0,
            })
            previous = state['wanda_activation_sq_sum'].get(parameter_name)
            if previous is None or tuple(previous.shape) != tuple(squared_sum.shape):
                state['wanda_activation_sq_sum'][parameter_name] = squared_sum.clone()
                state['wanda_activation_count'][parameter_name] = observation_count
            else:
                previous.add_(squared_sum)
                state['wanda_activation_count'][parameter_name] += observation_count
            state['param_to_layer'][parameter_name] = module_name or parameter_name

        handles.append(module.register_forward_hook(capture))
    return handles


def _sure_estimate_final_model_wanda(FL_params, final_client_model,
                                       final_server_model, client_loaders):
    """Collect per-client Wanda activation statistics on the selected model."""
    if final_client_model is None or final_server_model is None:
        raise ValueError('Final-model Wanda requires both selected Original model endpoints.')
    if client_loaders is None:
        raise ValueError('Final-model Wanda requires the Original client training loaders.')

    use_gpu = bool(getattr(FL_params, 'use_gpu', True))
    cuda_state = bool(getattr(FL_params, 'cuda_state', torch.cuda.is_available()))
    device = torch.device(
        'cuda' if use_gpu and cuda_state and torch.cuda.is_available() else 'cpu'
    )
    client_model = safe_model_copy(final_client_model).to(device).eval()
    server_model = safe_model_copy(final_server_model).to(device).eval()
    FL_params._sure_online_fisher_state = {'client': {}, 'server': {}}
    active_client = {'client_id': None}
    handles = (
        _sure_register_wanda_hooks(FL_params, client_model, 'client', active_client)
        + _sure_register_wanda_hooks(FL_params, server_model, 'server', active_client)
    )
    try:
        with torch.no_grad():
            for client_id, loader in enumerate(client_loaders):
                active_client['client_id'] = int(client_id)
                for data, target in loader:
                    data = data.to(device)
                    server_model(client_model(data))
                    sample_count = int(target.size(0))
                    for side in ('client', 'server'):
                        state = FL_params._sure_online_fisher_state[side].get(int(client_id))
                        if state is not None:
                            state['sample_count'] += sample_count
                            state['batch_count'] += 1
    finally:
        active_client['client_id'] = None
        for handle in handles:
            handle.remove()
        del client_model, server_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _sure_finalize_wanda_client_state(FL_params, state, final_model):
    eps = max(float(getattr(FL_params, 'sure_wanda_epsilon', 1e-12)), 1e-20)
    use_log = bool(getattr(FL_params, 'sure_wanda_log_compression', True))
    lower_q = min(max(float(getattr(FL_params, 'sure_wanda_R_lower_percentile', 1.0)), 0.0), 100.0)
    upper_q = min(max(float(getattr(FL_params, 'sure_wanda_R_upper_percentile', 99.0)), 0.0), 100.0)
    if upper_q <= lower_q:
        raise ValueError('sure_wanda_R_upper_percentile must exceed the lower percentile.')

    final_params = dict(final_model.named_parameters()) if final_model is not None else {}
    transformed = {}
    for name, squared_sum in (state.get('wanda_activation_sq_sum', {}) or {}).items():
        weight = final_params.get(name)
        count = max(int((state.get('wanda_activation_count', {}) or {}).get(name, 0)), 1)
        if weight is None or not torch.is_floating_point(weight):
            continue
        rms = torch.sqrt(torch.clamp(squared_sum.float() / float(count), min=0.0) + eps)
        weight_cpu = weight.detach().float().cpu()
        module_name = name[:-len('.weight')] if name.endswith('.weight') else ''
        module = dict(final_model.named_modules()).get(module_name)
        if isinstance(module, nn.Conv2d):
            base = rms.reshape(module.in_channels, *module.kernel_size)
            if module.groups == 1:
                factor = base.unsqueeze(0).expand_as(weight_cpu)
            else:
                in_per_group = module.in_channels // module.groups
                out_per_group = module.out_channels // module.groups
                factor = torch.stack([
                    base[group * in_per_group:(group + 1) * in_per_group]
                    for group in range(module.groups)
                ]).repeat_interleave(out_per_group, dim=0)
        else:
            factor = rms.reshape(1, -1).expand_as(weight_cpu)
        score = weight_cpu.abs() * factor
        transformed[name] = torch.log1p(score) if use_log else score

    finite_parts = [
        value.reshape(-1)[torch.isfinite(value.reshape(-1))]
        for value in transformed.values() if value.numel() > 0
    ]
    finite_parts = [part for part in finite_parts if part.numel() > 0]
    if not finite_parts:
        return {}, {'lower': 0.0, 'upper': 0.0}
    flat = torch.cat(finite_parts)
    lower = torch.quantile(flat, lower_q / 100.0)
    upper = torch.quantile(flat, upper_q / 100.0)
    scale = upper - lower
    R_state = {}
    for name, value in transformed.items():
        R = (torch.zeros_like(value) if float(scale.item()) <= eps else
             torch.clamp((value - lower) / (scale + eps), 0.0, 1.0))
        R_state[name] = torch.where(torch.isfinite(R), R, torch.zeros_like(R)).cpu()
    return R_state, {'lower': float(lower.item()), 'upper': float(upper.item())}


def _sure_finalize_fisher_client_state(FL_params, state, final_model):
    fisher_sum = state.get('fisher_sum', {}) or {}
    sample_count = max(int(state.get('sample_count', 0)), 1)
    eps = max(float(getattr(FL_params, 'sure_fisher_epsilon', 1e-12)), 1e-20)
    importance_mode = _sure_fisher_importance_mode(FL_params)
    use_log = bool(getattr(FL_params, 'sure_fisher_log_compression', True))
    lower_q = min(max(float(getattr(FL_params, 'sure_fisher_R_lower_percentile', 1.0)), 0.0), 100.0)
    upper_q = min(max(float(getattr(FL_params, 'sure_fisher_R_upper_percentile', 99.0)), 0.0), 100.0)
    if upper_q <= lower_q:
        raise ValueError('sure_fisher_R_upper_percentile must be greater than the lower percentile.')

    final_params = {
        name: param.detach().float().cpu()
        for name, param in final_model.named_parameters()
    } if final_model is not None else {}
    eligible_weight_names = None
    if bool(getattr(FL_params, 'sure_weight_only_importance', False)) and final_model is not None:
        eligible_weight_names = {
            f'{module_name}.weight' if module_name else 'weight'
            for module_name, module in final_model.named_modules()
            if isinstance(module, (nn.Conv2d, nn.Linear))
        }
    transformed = {}
    for name, total in fisher_sum.items():
        if eligible_weight_names is not None and name not in eligible_weight_names:
            continue
        fisher = torch.clamp(total.detach().float().cpu() / float(sample_count), min=0.0)
        if importance_mode == 'fisher_parameter_magnitude2':
            theta = final_params.get(name)
            if theta is None or tuple(theta.shape) != tuple(fisher.shape):
                raise RuntimeError(
                    f'Cannot apply final-parameter magnitude to Fisher parameter {name!r}: '
                    'the selected Original model has no matching parameter.'
                )
            importance = fisher * theta.pow(2)
        else:
            importance = fisher
        transformed[name] = torch.log1p(importance) if use_log else importance

    finite_parts = [
        value.reshape(-1)[torch.isfinite(value.reshape(-1))]
        for value in transformed.values()
        if value.numel() > 0
    ]
    finite_parts = [part for part in finite_parts if part.numel() > 0]
    if not finite_parts:
        return {}, {'lower': 0.0, 'upper': 0.0}
    flat = torch.cat(finite_parts, dim=0)
    lower = torch.quantile(flat, lower_q / 100.0)
    upper = torch.quantile(flat, upper_q / 100.0)
    scale = upper - lower

    R_state = {}
    for name, value in transformed.items():
        if float(scale.item()) <= eps:
            R = torch.zeros_like(value)
        else:
            R = torch.clamp((value - lower) / (scale + eps), 0.0, 1.0)
        R_state[name] = torch.where(torch.isfinite(R), R, torch.zeros_like(R)).cpu()
    return R_state, {'lower': float(lower.item()), 'upper': float(upper.item())}


def _update_sure_online_side(FL_params, side, records, current_model, global_epoch):
    side = str(side).strip().lower()
    update_key = 'client_update' if side == 'client' else 'server_update'
    state_root = getattr(FL_params, '_sure_online_temporal_state', None)
    if not isinstance(state_root, dict):
        raise RuntimeError('SURE online state was not initialized before training.')
    side_states = state_root.setdefault(side, {})
    planned = getattr(FL_params, 'sure_planned_total_rounds_by_client', {}) or {}

    round_aggregation = str(
        getattr(FL_params, 'sure_temporal_intra_round_aggregation', 'weighted_mean_max')
    ).strip().lower()
    max_mix = float(getattr(FL_params, 'sure_temporal_intra_round_max_mix', 0.3))
    lambda_phys = float(getattr(FL_params, 'lambda_phys', 0.5))
    lambda_mag = float(getattr(FL_params, 'lambda_mag', 0.5))
    rupd_clip_percentile = float(getattr(FL_params, 'sure_rupd_clip_percentile', 99.0))
    grow_clip_percentile = float(getattr(FL_params, 'sure_grow_clip_percentile', 99.0))
    direction_rho = float(getattr(FL_params, 'sure_direction_ema_rho', 0.9))
    recency_rho = float(getattr(FL_params, 'sure_recency_ema_rho', 0.9))

    records_by_client = {}
    for record in records or []:
        update_dict = record.get(update_key)
        if not update_dict:
            continue
        client_id = int(record.get('client_id', -1))
        if client_id < 0:
            continue
        records_by_client.setdefault(client_id, []).append(record)

    for client_id, client_records in records_by_client.items():
        client_records = sorted(client_records, key=lambda item: int(item.get('local_epoch', 0)))
        update_dicts = [record[update_key] for record in client_records if record.get(update_key)]
        state = side_states.setdefault(client_id, {
            'R_state': {},
            'param_to_layer': {},
            'feature_state': {},
            'running_max_strength': 0.0,
            'round_count': 0,
            'local_update_count': 0,
            'first_global_epoch': int(global_epoch),
            'last_global_epoch': int(global_epoch),
        })

        # Reconstruct the exact parameter state at the beginning of this
        # client's local training.  ``current_model`` is the client's final
        # local model and every update_dict is one sequential local-epoch delta.
        # This gives exact theta-/theta+ without persisting either model history.
        before_param_state = {}
        if current_model is not None:
            total_delta_by_param = {}
            for update_dict in update_dicts:
                for param_name, tensor in (update_dict or {}).items():
                    if not torch.is_tensor(tensor) or tensor.dtype not in _FLOAT_DTYPES:
                        continue
                    value = tensor.detach().float().cpu()
                    if param_name not in total_delta_by_param:
                        total_delta_by_param[param_name] = value.clone()
                    elif tuple(total_delta_by_param[param_name].shape) == tuple(value.shape):
                        total_delta_by_param[param_name] += value
            for param_name, param in current_model.named_parameters():
                if not _is_float_trainable_param(param):
                    continue
                final_value = param.detach().float().cpu()
                total_delta = total_delta_by_param.get(param_name)
                if torch.is_tensor(total_delta) and tuple(total_delta.shape) == tuple(final_value.shape):
                    before_param_state[param_name] = final_value - total_delta
                else:
                    before_param_state[param_name] = final_value.clone()

        local_groups = [
            build_layer_updates_from_update_dict(
                update_dict,
                current_model=current_model,
                temporal_feature_state=state['feature_state'],
                before_param_state=before_param_state,
                direction_rho=direction_rho,
                recency_rho=recency_rho,
            )
            for update_dict in update_dicts
        ]
        local_groups = [group for group in local_groups if group]
        if not local_groups:
            continue

        round_updates = combine_local_epoch_groups_for_round(
            local_groups,
            update_dicts=update_dicts,
            aggregation=round_aggregation,
            max_mix=max_mix,
        )
        round_strength = float(sum(_update_dict_strength(update) for update in update_dicts))
        state['running_max_strength'] = max(float(state['running_max_strength']), round_strength)
        M_map, layer_map, _ = _round_layer_updates_to_M_map(
            round_updates,
            round_strength=round_strength,
            running_max_strength=state['running_max_strength'],
            lambda_phys=lambda_phys,
            lambda_mag=lambda_mag,
            rupd_clip_percentile=rupd_clip_percentile,
            grow_clip_percentile=grow_clip_percentile,
        )

        round_index = int(state['round_count'])
        total_rounds = int(planned.get(client_id, getattr(FL_params, 'global_epoch', round_index + 1)))
        for param_name, M in M_map.items():
            layer_name = layer_map.get(param_name, _sure_layer_prefix(param_name))
            state['param_to_layer'][param_name] = layer_name
            M = torch.clamp(M.detach().float().cpu(), 0.0, 1.0)
            previous = state['R_state'].get(param_name)
            if previous is None or tuple(previous.shape) != tuple(M.shape):
                state['R_state'][param_name] = M.clone()
            else:
                beta = _dynamic_beta_tensor(
                    M,
                    previous,
                    round_index,
                    total_rounds,
                    FL_params,
                )
                state['R_state'][param_name] = torch.clamp(
                    beta * previous + (1.0 - beta) * M,
                    0.0,
                    1.0,
                )

        state['round_count'] = round_index + 1
        state['local_update_count'] += len(update_dicts)
        state['last_global_epoch'] = int(global_epoch)


def update_sure_online_state(FL_params, local_epoch_update_records,
                               current_client_model, current_server_model, global_epoch):
    """Consume one global epoch of updates, then allow the caller to release them."""
    if _sure_uses_online_fisher(FL_params):
        return
    _update_sure_online_side(
        FL_params, 'client', local_epoch_update_records, current_client_model, global_epoch
    )
    _update_sure_online_side(
        FL_params, 'server', local_epoch_update_records, current_server_model, global_epoch
    )


def finalize_sure_online_state(FL_params, final_client_model=None,
                                 final_server_model=None, client_loaders=None):
    """Persist only final R states; alpha is materialized later at unlearning time."""
    if _sure_uses_online_fisher(FL_params):
        method = _sure_importance_method(FL_params)
        importance_mode = (_sure_fisher_importance_mode(FL_params)
                           if method == 'fisher' else 'wanda_abs_weight_activation_rms')
        if method == 'fisher' and _sure_uses_final_model_fisher(FL_params):
            print(
                '[SURE-Fisher] estimating per-client Fisher on the selected '
                'Original model with one complete data pass...'
            )
            _sure_estimate_final_model_fisher(
                FL_params,
                final_client_model,
                final_server_model,
                client_loaders,
            )
        elif method == 'wanda':
            print(
                '[SURE-Wanda] estimating per-client parameter importance on the '
                'selected Original model with one complete forward-only data pass...'
            )
            _sure_estimate_final_model_wanda(
                FL_params,
                final_client_model,
                final_server_model,
                client_loaders,
            )

        state_root = getattr(FL_params, '_sure_online_fisher_state', {}) or {}
        result = {}
        final_models = {
            'client': final_client_model,
            'server': final_server_model,
        }
        for side in ('client', 'server'):
            R_cache = {}
            infos = {}
            for client_id, state in (state_root.get(side, {}) or {}).items():
                if method == 'wanda':
                    R_state, calibration = _sure_finalize_wanda_client_state(
                        FL_params, state, final_models[side]
                    )
                else:
                    R_state, calibration = _sure_finalize_fisher_client_state(
                        FL_params, state, final_models[side]
                    )
                if not R_state:
                    continue
                R_cache[int(client_id)] = {
                    'R_state': R_state,
                    'param_to_layer': state.get('param_to_layer', {}) or {},
                    'round_count': int(state.get('batch_count', 0)),
                    'sample_count': int(state.get('sample_count', 0)),
                }
                infos[int(client_id)] = {
                    'client_id': int(client_id),
                    'side': side,
                    'source_used': (
                        'final_model_wanda_R'
                        if method == 'wanda'
                        else 'final_model_empirical_fisher_R'
                    ),
                    'importance_method': method,
                    'importance_mode': importance_mode,
                    'batch_count': int(state.get('batch_count', 0)),
                    'sample_count': int(state.get('sample_count', 0)),
                    'log_compression': bool(getattr(
                        FL_params,
                        'sure_wanda_log_compression' if method == 'wanda'
                        else 'sure_fisher_log_compression',
                        True,
                    )),
                    'R_lower_percentile': float(
                        getattr(
                            FL_params,
                            'sure_wanda_R_lower_percentile' if method == 'wanda'
                            else 'sure_fisher_R_lower_percentile',
                            1.0,
                        )
                    ),
                    'R_upper_percentile': float(
                        getattr(
                            FL_params,
                            'sure_wanda_R_upper_percentile' if method == 'wanda'
                            else 'sure_fisher_R_upper_percentile',
                            99.0,
                        )
                    ),
                    'calibration_lower': calibration['lower'],
                    'calibration_upper': calibration['upper'],
                }
            setattr(FL_params, f'sure_temporal_{side}_R_cache', R_cache)
            setattr(FL_params, f'sure_temporal_{side}_alpha_cache', {})
            setattr(FL_params, f'sure_temporal_{side}_alpha_info', infos)
            result[side] = {'R_cache': R_cache, 'infos': infos}
            print(
                f"[SURE-Importance] finalized {side} R for {len(R_cache)} client(s); "
                f"method={method}, importance_mode={importance_mode}."
            )

        if bool(getattr(FL_params, 'sure_online_release_state_after_finalize', True)):
            FL_params._sure_online_fisher_state = {'client': {}, 'server': {}}
        return result

    state_root = getattr(FL_params, '_sure_online_temporal_state', {}) or {}
    result = {}
    for side in ('client', 'server'):
        R_cache = {}
        infos = {}
        for client_id, state in (state_root.get(side, {}) or {}).items():
            round_count = int(state.get('round_count', 0))
            R_state = state.get('R_state', {}) or {}
            if not R_state:
                continue
            R_cache[int(client_id)] = {
                'R_state': R_state,
                'param_to_layer': state.get('param_to_layer', {}) or {},
                'round_count': round_count,
            }
            infos[int(client_id)] = {
                'client_id': int(client_id),
                'side': side,
                'source_used': 'online_temporal_R_state',
                'round_count': round_count,
                'local_update_count': int(state.get('local_update_count', 0)),
                'round_aggregation': str(
                    getattr(FL_params, 'sure_temporal_intra_round_aggregation', 'weighted_mean_max')
                ),
                'feature_formula_version': str(
                    getattr(FL_params, 'sure_feature_formula_version', 'independent_causal_v1')
                ),
                'direction_ema_rho': float(
                    getattr(FL_params, 'sure_direction_ema_rho', 0.9)
                ),
                'recency_ema_rho': float(
                    getattr(FL_params, 'sure_recency_ema_rho', 0.9)
                ),
                'planned_total_rounds': int(
                    (getattr(FL_params, 'sure_planned_total_rounds_by_client', {}) or {}).get(
                        int(client_id), round_count
                    )
                ),
            }
        setattr(FL_params, f'sure_temporal_{side}_R_cache', R_cache)
        setattr(FL_params, f'sure_temporal_{side}_alpha_cache', {})
        setattr(FL_params, f'sure_temporal_{side}_alpha_info', infos)
        result[side] = {'R_cache': R_cache, 'infos': infos}
        print(
            f"[SURE-Online] finalized {side} R for {len(R_cache)} client(s); "
            "alpha will be mapped from R at unlearning time."
        )

    if bool(getattr(FL_params, 'sure_online_release_state_after_finalize', True)):
        FL_params._sure_online_temporal_state = {'client': {}, 'server': {}}
    return result


def materialize_sure_alpha_from_R(FL_params, side, client_ids=None):
    """Map cached R to alpha on demand without accessing historical parameter updates."""
    side = str(side).strip().lower()
    R_cache = getattr(FL_params, f'sure_temporal_{side}_R_cache', None) or {}
    alpha_cache = getattr(FL_params, f'sure_temporal_{side}_alpha_cache', None) or {}
    infos = getattr(FL_params, f'sure_temporal_{side}_alpha_info', None) or {}
    if client_ids is None:
        requested_ids = sorted(int(client_id) for client_id in R_cache.keys())
    else:
        requested_ids = sorted({int(client_id) for client_id in client_ids})

    created = []
    for client_id in requested_ids:
        if client_id in alpha_cache:
            continue
        state = R_cache.get(client_id)
        if not isinstance(state, dict) or not state.get('R_state'):
            continue
        round_count = int(state.get('round_count', 0))
        layer_updates = _build_temporal_precomputed_layer_updates(
            state.get('R_state', {}),
            state.get('param_to_layer', {}),
            beta_values_by_layer={},
            FL_params=FL_params,
            total_rounds=round_count,
        )
        if not layer_updates:
            continue
        alpha_cache[client_id] = layer_updates
        info = infos.setdefault(client_id, {})
        info['source_used'] = 'online_R_to_alpha_at_unlearning'
        info['round_count'] = round_count
        created.append(client_id)

    setattr(FL_params, f'sure_temporal_{side}_alpha_cache', alpha_cache)
    setattr(FL_params, f'sure_temporal_{side}_alpha_info', infos)
    if created:
        print(
            f"[SURE-{side}] mapped cached R to alpha for client(s) {created}; "
            "no historical update traversal."
        )
    return alpha_cache

def _extract_forget_client_update_dicts(update_history, side, forget_client_idx):
    """Extract all local update dicts generated by forget_client_idx from training_update_history."""
    if not update_history:
        return []
    side = str(side).strip().lower()
    if side == 'client':
        role = update_history.get('federated_aggregation_server', {})
        entries = role.get('client_update_history', []) or []
        updates_key = 'client_updates'
    elif side == 'server':
        role = update_history.get('split_server', {})
        entries = role.get('server_update_history', []) or []
        updates_key = 'server_updates'
    else:
        return []

    forget_client_idx = int(forget_client_idx)
    result = []
    for entry in entries:
        active_ids = list(entry.get('active_client_ids', []))
        updates = entry.get(updates_key, []) or []
        if not updates:
            continue
        if active_ids and forget_client_idx in active_ids:
            pos = active_ids.index(forget_client_idx)
        elif 0 <= forget_client_idx < len(updates):
            pos = forget_client_idx
        else:
            continue
        if 0 <= pos < len(updates) and updates[pos]:
            result.append(copy_update_dict(updates[pos]))
    return result


def _extract_forget_client_local_epoch_update_dicts(update_history, side, forget_client_idx):
    """Extract every local-epoch update group for the target client.

    This is finer-grained than client_update_history. If local_epoch=5 and
    global_epoch=20, one participating client can contribute up to 100 update
    groups. For SFL, side='client' means the client-side model update, and
    side='server' means the split-server model update corresponding to that
    same client and local epoch.
    """
    if not update_history:
        return []

    side = str(side).strip().lower()
    if side == 'client':
        role = update_history.get('federated_aggregation_server', {})
        entries = role.get('client_local_epoch_update_history', []) or []
        update_key = 'client_update'
    elif side == 'server':
        role = update_history.get('split_server', {})
        entries = role.get('server_local_epoch_update_history', []) or []
        update_key = 'server_update'
    else:
        return []

    forget_client_idx = int(forget_client_idx)
    result = []
    for entry in entries:
        try:
            client_id = int(entry.get('client_id', -1))
        except (TypeError, ValueError):
            continue
        if client_id != forget_client_idx:
            continue
        update = entry.get(update_key)
        if update:
            result.append(copy_update_dict(update))
    return result


def _is_local_epoch_alpha_source(alpha_source):
    alpha_source = str(alpha_source or '').strip().lower()
    return alpha_source in {
        'forget_client_local_epoch_update_history',
        'client_local_epoch_update_history',
        'local_epoch_update_history',
        'local_epoch',
    }


def build_layer_updates_from_forget_client_history(FL_params, side, current_model=None):
    """
    Build SURE features from the forgotten client's own update groups.

    Preferred source:
        every local epoch of the forgotten client inside every global epoch.

    Fallback source:
        the older per-global-epoch final local update for the forgotten client.

    Each extracted update dict is converted into one layer_update group. Multiple
    groups are then combined using sure_update_group_aggregation:
        - mean: stable average over local epochs
        - max : strongest observed per-parameter/local-epoch signal
        - sum : cumulative local-epoch contribution
    """
    update_history = (
        getattr(FL_params, 'training_update_history', None)
        or getattr(FL_params, 'role_history', None)
        or getattr(FL_params, 'update_history', None)
    )
    forget_client_idx = int(getattr(FL_params, 'forget_client_idx', 0))
    alpha_source = str(getattr(FL_params, 'sure_alpha_source', 'temporal_beta_local_epoch_update_history')).strip().lower()

    if _is_temporal_beta_alpha_source(alpha_source):
        # Online training saves only R. Map R to alpha deterministically
        # at unlearning time without reading historical parameter updates.
        online_cache = getattr(FL_params, f'sure_temporal_{side}_alpha_cache', None)
        online_infos = getattr(FL_params, f'sure_temporal_{side}_alpha_info', None) or {}
        if bool(getattr(FL_params, 'sure_online_alpha', False)):
            online_cache = materialize_sure_alpha_from_R(
                FL_params,
                side,
                client_ids=[forget_client_idx],
            )
            online_infos = getattr(FL_params, f'sure_temporal_{side}_alpha_info', None) or {}
        if isinstance(online_cache, dict) and forget_client_idx in online_cache:
            info = online_infos.get(forget_client_idx, {}) or {}
            print(
                f"[SURE-{side}] Direct R-mapped alpha hit for client "
                f"{forget_client_idx}; no historical update traversal."
            )
            return (
                online_cache[forget_client_idx],
                int(info.get('round_count', 0)),
                str(info.get(
                    'round_aggregation',
                    getattr(FL_params, 'sure_temporal_intra_round_aggregation', 'weighted_mean_max'),
                )),
                str(info.get('source_used', 'online_temporal_beta_local_epoch_updates')),
            )

        if bool(getattr(FL_params, 'sure_online_alpha', False)):
            raise RuntimeError(
                f"SURE online alpha is enabled, but the {side} cache for "
                f"forget_client_idx={forget_client_idx} is missing. Refusing to rescan historical updates."
            )

        compute_all = bool(getattr(FL_params, 'sure_compute_all_client_alpha', True))
        if compute_all:
            cache, infos = build_temporal_layer_updates_for_all_clients(FL_params, side, current_model=current_model)
            if cache:
                setattr(FL_params, f'sure_temporal_{side}_alpha_cache', cache)
                setattr(FL_params, f'sure_temporal_{side}_alpha_info', infos)
            if forget_client_idx in cache:
                info = infos.get(forget_client_idx, {})
                return (
                    cache[forget_client_idx],
                    int(info.get('round_count', 0)),
                    str(info.get('round_aggregation', getattr(FL_params, 'sure_temporal_intra_round_aggregation', 'weighted_mean_max'))),
                    str(info.get('source_used', alpha_source)),
                )
        temporal_updates, info = build_temporal_layer_updates_from_client_history(
            FL_params, side, current_model=current_model, client_id=forget_client_idx
        )
        if temporal_updates:
            return (
                temporal_updates,
                int(info.get('round_count', 0)),
                str(info.get('round_aggregation', getattr(FL_params, 'sure_temporal_intra_round_aggregation', 'weighted_mean_max'))),
                str(info.get('source_used', alpha_source)),
            )
        print(
            f"[SURE-{side}] Warning: temporal-beta local-epoch history unavailable for "
            f"forget_client_idx={forget_client_idx}; fallback to non-temporal update aggregation."
        )

    source_used = alpha_source
    if _is_local_epoch_alpha_source(alpha_source):
        update_dicts = _extract_forget_client_local_epoch_update_dicts(update_history, side, forget_client_idx)
        if not update_dicts:
            print(
                f"[SURE-{side}] Warning: no local-epoch update groups found for forget_client_idx={forget_client_idx}; "
                "fallback to per-global-epoch final local updates."
            )
            update_dicts = _extract_forget_client_update_dicts(update_history, side, forget_client_idx)
            source_used = 'forget_client_update_history_fallback'
    else:
        update_dicts = _extract_forget_client_update_dicts(update_history, side, forget_client_idx)
        source_used = 'forget_client_update_history'

    max_groups = int(getattr(FL_params, 'sure_max_update_groups', 0) or 0)
    if max_groups > 0 and len(update_dicts) > max_groups:
        update_dicts = update_dicts[-max_groups:]

    groups = [build_layer_updates_from_update_dict(update_dict, current_model=current_model)
              for update_dict in update_dicts]
    groups = [group for group in groups if group]
    aggregation = getattr(FL_params, 'sure_update_group_aggregation', 'max')
    combined = combine_layer_update_groups(groups, aggregation=aggregation)
    return combined, len(groups), aggregation, source_used


def _print_sure_layer_update_table(side, layer_updates, top_n=8):
    """Log the provisional SURE update features for inspection."""
    print(f"[SURE-{side}] Temporary layer_updates built: {len(layer_updates) if layer_updates else 0} layer(s).")
    if not layer_updates:
        return

    print(f"[SURE-{side}] Feature table used for S_phys / S_mag:")
    print(f"[SURE-{side}]   normalization: each feature is cross-layer normalized before H; RUpd is percentile-clipped before normalization")
    print(f"[SURE-{side}]   formula: S_phys = lambda_phys * (0.25D + 0.25A + 0.25Flip + 0.25C)")
    print(f"[SURE-{side}]   formula: S_mag  = lambda_mag  * (0.25RUpd + 0.25Acc + 0.25Rec + 0.25Grow)")
    print(f"[SURE-{side}]   formula: H = S_phys + S_mag")
    print(f"[SURE-{side}]   layer alpha: scalar per layer; temporal path uses precomputed R -> alpha")
    print(f"[SURE-{side}]   channel alpha: vector per output channel/output feature in selected layers")
    print(f"[SURE-{side}]   neuron alpha: tensor per parameter element in selected layers")

    def _scalar(x):
        if torch.is_tensor(x):
            return float(x.detach().float().mean().item()) if x.numel() > 0 else 0.0
        try:
            return float(x)
        except Exception:
            return 0.0

    sorted_items = list(layer_updates.items())
    for idx, (layer, feats) in enumerate(sorted_items[:int(top_n)]):
        print(
            f"[SURE-{side}]   {idx + 1:02d}. {layer}: "
            f"D={_scalar(feats.get('D', 0)):.6g}, "
            f"A={_scalar(feats.get('A', 0)):.6g}, "
            f"Flip={_scalar(feats.get('Flip', 0)):.6g}, "
            f"C={_scalar(feats.get('C', 0)):.6g}, "
            f"RUpd={_scalar(feats.get('RUpd', 0)):.6g}, "
            f"Acc={_scalar(feats.get('Acc', 0)):.6g}, "
            f"Rec={_scalar(feats.get('Rec', 0)):.6g}, "
            f"Grow={_scalar(feats.get('Grow', 0)):.6g}"
        )
    if len(sorted_items) > int(top_n):
        print(f"[SURE-{side}]   ... {len(sorted_items) - int(top_n)} more layer(s) omitted.")


def _create_sure_controller(FL_params, strategy, side):
    """Use separate controllers so identical layer names do not share alpha smoothing."""
    verbose = bool(getattr(FL_params, 'sure_verbose', True))
    debug_top_n = int(getattr(FL_params, 'sure_debug_top_n', 8))
    return SURENegationController(
        enabled=True,
        lambda_phys=float(getattr(FL_params, 'lambda_phys', 0.5)),
        lambda_mag=float(getattr(FL_params, 'lambda_mag', 0.5)),
        negation_strategy=strategy,
        negation_target=getattr(FL_params, 'negation_target', 'layer'),
        top_k_layer=int(getattr(FL_params, 'top_k_layer', 1)),
        top_k_channel=int(getattr(FL_params, 'top_k_channel', 1)),
        top_k_neuron=int(getattr(FL_params, 'top_k_neuron', 1)),
        negation_ratio=float(getattr(FL_params, 'negation_ratio', 0.0)),
        smooth_beta=float(getattr(FL_params, 'alpha_smooth_beta', 0.9)),
        use_alpha_for_layer_selection=bool(getattr(FL_params, 'use_alpha_for_layer_selection', True)),
        fixed_negation_alpha=getattr(FL_params, 'fixed_negation_alpha', None),
        # The original gamma option combined forgotten and retained alpha values for negation.
        # This path uses only forgotten alpha for negation; retained alpha is available for recovery.
        use_gamma_negation=False,
        gamma_min_abs=float(getattr(FL_params, 'gamma_min_abs', 0.1)),
        gamma_max_abs=float(getattr(FL_params, 'gamma_max_abs', 1.0)),
        gamma_kappa=float(getattr(FL_params, 'gamma_kappa', 8.0)),
        gamma_lambda=float(getattr(FL_params, 'gamma_lambda', 1.0)),
        gamma_epsilon=float(getattr(FL_params, 'gamma_epsilon', 1e-8)),
        alpha_gate_mode=str(getattr(FL_params, 'alpha_negation_gate_mode', 'raw_r')),
        alpha_gate_posterior_threshold=float(
            getattr(FL_params, 'alpha_gate_posterior_threshold', 0.5)
        ),
        alpha_gate_epsilon=float(getattr(FL_params, 'alpha_gate_epsilon', 1e-6)),
        use_dual_R=bool(getattr(FL_params, 'sure_use_dual_R', True)),
        dual_R_gamma=float(getattr(FL_params, 'sure_dual_R_gamma', 1.0)),
        restrict_to_precomputed_params=(
            _sure_importance_method(FL_params) == 'wanda'
            or bool(getattr(FL_params, 'sure_weight_only_importance', False))
        ),
        rupd_clip_percentile=float(getattr(FL_params, 'sure_rupd_clip_percentile', 99.0)),
        verbose=verbose,
        debug_top_n=debug_top_n,
        debug_prefix=f"[SURE-{side}]",
        uniform_channel_r=bool(getattr(FL_params, 'sure_uniform_channel_r', False)),
        collect_diagnostics=bool(getattr(FL_params, 'collect_ablation_diagnostics', False)),
    )


def _get_gamma_retain_layer_updates(FL_params, side):
    """Return temporal alpha features of retained clients for gamma common-importance protection."""
    if not bool(getattr(FL_params, 'use_gamma_negation', False)):
        return None

    cache = getattr(FL_params, f'sure_temporal_{side}_alpha_cache', None)
    if not isinstance(cache, dict) or not cache:
        print(f"[SURE-{side}] Gamma warning: no all-client temporal alpha cache found; gamma will use forget alpha only.")
        return []

    forget_client_idx = int(getattr(FL_params, 'forget_client_idx', 0))
    retain_pairs = [(int(client_id), updates) for client_id, updates in cache.items() if int(client_id) != forget_client_idx]
    retain_pairs = sorted(retain_pairs, key=lambda item: item[0])
    retain_ids = [client_id for client_id, _ in retain_pairs]
    retain_updates = [updates for _, updates in retain_pairs if updates]
    print(f"[SURE-{side}] Gamma retained-client alpha cache: retain_clients={retain_ids}")
    if not retain_updates:
        print(f"[SURE-{side}] Gamma warning: retained-client alpha cache is empty; gamma will use forget alpha only.")
    return retain_updates


def _get_dual_R_retain_layer_updates(FL_params, side, model):
    """Build one retained-consensus R view for selected-layer dual-R gating."""
    if not bool(getattr(FL_params, 'sure_use_dual_R', True)):
        return None
    gamma = float(getattr(FL_params, 'sure_dual_R_gamma', 1.0))
    if gamma <= 0.0:
        return None
    retained = _not_build_retain_side_R_importance(FL_params, model, side)
    if not retained:
        print(f"[SURE-{side}] Dual-R gate found no retained R; using forgotten R only.")
        return []
    param_to_layer = {
        name: _sure_layer_prefix(name)
        for name in retained
    }
    updates = _build_temporal_precomputed_layer_updates(
        retained,
        param_to_layer,
        beta_values_by_layer={},
        FL_params=FL_params,
        total_rounds=0,
    )
    return [updates] if updates else []


def apply_sure_negation_by_mode(client_model, server_model, FL_params, mode='joint',
                                  reference_client_model=None, reference_server_model=None):
    """Apply SURE perturbation under the requested endpoint constraint.

    ``joint`` ranks client/server candidates jointly and changes one layer in
    total; client-only and server-only retain their endpoint-local behavior.
    """
    mode = mode_unlearning_target_mode(mode)
    out_client = safe_model_copy(client_model)
    out_server = safe_model_copy(server_model)
    negated_layers = {}

    strategy = str(getattr(FL_params, 'negation_strategy', 'single_end_once')).strip().lower()
    verbose = bool(getattr(FL_params, 'sure_verbose', True))
    debug_top_n = int(getattr(FL_params, 'sure_debug_top_n', 8))
    alpha_source = str(getattr(FL_params, 'sure_alpha_source', 'temporal_beta_local_epoch_update_history')).strip().lower()
    update_group_aggregation = str(getattr(FL_params, 'sure_update_group_aggregation', 'max')).strip().lower()
    # The original gamma option is disabled.
    # It combined forgotten and retained alpha to prioritize updates that hurt the forgotten task less on retained data.
    # This path uses only forgotten alpha for negation and reserves retained alpha for recovery.
    gamma_component_enabled = False
    requested_gamma = bool(getattr(FL_params, 'use_gamma_negation', False))

    if strategy == 'single_end_once' and mode not in ['client_only', 'server_only']:
        raise ValueError("negation_strategy='single_end_once' requires unlearning_mode='client_only' or 'server_only'.")
    if strategy == 'joint_once' and mode != 'joint':
        raise ValueError("negation_strategy='joint_once' requires unlearning_mode='joint'.")
    if strategy not in ['single_end_once', 'joint_once']:
        raise ValueError(f"Only single_end_once and joint_once are supported; got negation_strategy={strategy}.")

    print("\n" + "=" * 70)
    if bool(getattr(FL_params, 'sure_online_alpha', False)):
        print("[SURE] ONLINE R-TO-ALPHA NoT MODULE IS ACTIVE")
    else:
        print("[SURE] HISTORY-UPDATE-BASED NoT MODULE IS ACTIVE")
    print("=" * 70)
    print("[SURE] use_history_alpha=True -> using SURE path instead of original first-layer NoT.")
    print(f"[SURE] mode={mode}, strategy={strategy}")
    print(f"[SURE] alpha_source={alpha_source}")
    if (_is_temporal_beta_alpha_source(alpha_source) or alpha_source in ['forget_client_local_epoch_update_history', 'client_local_epoch_update_history', 'local_epoch_update_history', 'local_epoch', 'forget_client_update_history', 'client_update_history', 'forget_client']):
        if _is_temporal_beta_alpha_source(alpha_source):
            if bool(getattr(FL_params, 'sure_online_alpha', False)):
                print("[SURE] layer/target alpha source: server-side online R cache mapped to alpha at unlearning time")
            else:
                print("[SURE] layer/target alpha source: every client's own local-epoch update history with temporal dynamic beta")
            print(f"[SURE] compute_all_client_alpha={getattr(FL_params, 'sure_compute_all_client_alpha', True)}")
            print(f"[SURE] intra_round_aggregation={getattr(FL_params, 'sure_temporal_intra_round_aggregation', 'weighted_mean_max')}, max_mix={getattr(FL_params, 'sure_temporal_intra_round_max_mix', 0.3)}")
            print(f"[SURE] beta_range=[{getattr(FL_params, 'sure_beta_min', 0.50)}, {getattr(FL_params, 'sure_beta_max', 0.98)}], beta_early={getattr(FL_params, 'sure_beta_early', 0.85)}, beta_late={getattr(FL_params, 'sure_beta_late', 0.97)}, beta_tau={getattr(FL_params, 'sure_beta_tau', 3.0)}, beta_eta={getattr(FL_params, 'sure_beta_eta', 0.25)}")
        else:
            print("[SURE] layer/target alpha source: forgotten client's own local update history")
            print(f"[SURE] update_group_aggregation={update_group_aggregation}, max_update_groups={getattr(FL_params, 'sure_max_update_groups', 0)}")
    elif reference_client_model is not None or reference_server_model is not None:
        print("[SURE] layer/target alpha source: accumulated global parameter update features (current model - reference model)")
    else:
        print("[SURE] layer/target alpha source: temporary layer update features from current model")
    print(f"[SURE] use_alpha_for_layer_selection={getattr(FL_params, 'use_alpha_for_layer_selection', True)}")
    print(f"[SURE] fixed_negation_alpha={getattr(FL_params, 'fixed_negation_alpha', None)}")
    print(f"[SURE] lambda_phys={getattr(FL_params, 'lambda_phys', 0.5)}, lambda_mag={getattr(FL_params, 'lambda_mag', 0.5)}")
    print("[SURE] alpha endpoint: -R (legacy bounded-alpha endpoint removed)")
    print(f"[SURE] target={getattr(FL_params, 'negation_target', 'layer')}, top_k_layer={getattr(FL_params, 'top_k_layer', 1)}")
    print(f"[SURE] top_k_channel={getattr(FL_params, 'top_k_channel', 1)}, top_k_neuron={getattr(FL_params, 'top_k_neuron', 1)}, negation_ratio={getattr(FL_params, 'negation_ratio', 0.0)}")
    print(
        f"[SURE] alpha_negation_gate_mode="
        f"{getattr(FL_params, 'alpha_negation_gate_mode', 'raw_r')}, "
        "GMM disabled"
    )
    print(
        f"[SURE] dual_R_gate={getattr(FL_params, 'sure_use_dual_R', True)}, "
        f"gamma={getattr(FL_params, 'sure_dual_R_gamma', 1.0)}"
    )
    print(f"[SURE] use_gamma_negation={requested_gamma} (disabled in this implementation; effective=False)")
    if requested_gamma:
        print("[SURE] The disabled gamma option would combine forgotten and retained alpha values for negation.")
    if gamma_component_enabled:
        print(f"[SURE] gamma_abs=[{getattr(FL_params, 'gamma_min_abs', 0.1)}, {getattr(FL_params, 'gamma_max_abs', 1.0)}], gamma_kappa={getattr(FL_params, 'gamma_kappa', 8.0)}, gamma_lambda={getattr(FL_params, 'gamma_lambda', 1.0)}, gamma_epsilon={getattr(FL_params, 'gamma_epsilon', 1e-8)}")
    print(f"[SURE] verbose={verbose}, debug_top_n={debug_top_n}")

    if gamma_component_enabled:
        print("[SURE] actual negation strength: gamma from forget-client alpha and retained-client common importance.")
    elif getattr(FL_params, 'fixed_negation_alpha', None) is None:
        print("[SURE] actual negation strength: adaptive alpha at target granularity (layer scalar / channel vector / parameter tensor).")
    else:
        print("[SURE] actual negation strength: fixed_negation_alpha overrides alpha value; alpha is still used for layer selection.")

    if mode == 'joint':
        print(
            "[SURE] joint-mode perturbation policy: rank client/server layers "
            "together and perturb exactly one globally highest-priority layer."
        )

        def _prepare_joint_endpoint(side, model, reference_model):
            if (
                _is_temporal_beta_alpha_source(alpha_source)
                or alpha_source in [
                    'forget_client_local_epoch_update_history',
                    'client_local_epoch_update_history',
                    'local_epoch_update_history',
                    'local_epoch',
                    'forget_client_update_history',
                    'client_update_history',
                    'forget_client',
                ]
            ):
                updates, group_count, aggregation, source_used = (
                    build_layer_updates_from_forget_client_history(
                        FL_params, side, current_model=model
                    )
                )
                if updates:
                    print(
                        f"[SURE-{side}] Alpha built from "
                        f"forget_client_idx={getattr(FL_params, 'forget_client_idx', 0)} "
                        f"own {side}-side update groups: {group_count}, "
                        f"source={source_used}, aggregation={aggregation}"
                    )
                else:
                    print(
                        f"[SURE-{side}] Warning: no forgotten-client {side}-side "
                        "update history found; fallback to model-difference features."
                    )
                    updates = build_layer_updates_from_model(model, reference_model)
            else:
                updates = build_layer_updates_from_model(model, reference_model)

            _print_sure_layer_update_table(side, updates, top_n=debug_top_n)
            if not updates:
                return None

            controller = _create_sure_controller(FL_params, strategy, side)
            retain_updates = (
                _get_gamma_retain_layer_updates(FL_params, side)
                if gamma_component_enabled else
                _get_dual_R_retain_layer_updates(FL_params, side, model)
            )
            alpha_dict = controller.compute_alpha(updates)
            if not alpha_dict:
                return None
            local_selection = controller.select_negation_layers(
                alpha_dict,
                layer_importance_dict=controller.last_layer_importance,
            )
            if not local_selection:
                return None
            layer = local_selection[0]
            score = float(controller.last_layer_priority[layer])
            return {
                'side': side,
                'model': model,
                'updates': updates,
                'retain_updates': retain_updates,
                'controller': controller,
                'alpha_dict': alpha_dict,
                'layer': layer,
                'score': score,
            }

        fixed_first_layer = bool(
            getattr(FL_params, 'sure_fixed_first_layer', False)
        )
        endpoint_specs = [
            ('client', out_client, reference_client_model),
        ] if fixed_first_layer else [
            ('client', out_client, reference_client_model),
            ('server', out_server, reference_server_model),
        ]
        if fixed_first_layer:
            print(
                "[SURE] Ablation fixed-layer policy: joint mode uses the "
                "client endpoint's first eligible layer."
            )
        candidates = [
            item for side, model, reference in endpoint_specs
            for item in [_prepare_joint_endpoint(side, model, reference)]
            if item is not None
        ]

        if not candidates:
            print(
                "[SURE] Warning: both endpoints have no valid SURE layer "
                "scores; fallback to the single NoT client-first-layer perturbation."
            )
            out_client, client_prefix = negate_first_layer_parameters(out_client)
            negated_layers['client'] = client_prefix
            print(f"[SURE] Joint fallback layer: client::{client_prefix}")
            print("=" * 70 + "\n")
            return out_client, out_server, negated_layers

        # Prefer the client endpoint only for an exact numerical tie. This
        # matches the single-layer NoT joint-mode policy and is deterministic.
        chosen = max(
            candidates,
            key=lambda item: (item['score'], item['side'] == 'client'),
        )
        print("[SURE] joint-mode cross-endpoint candidates:")
        for item in candidates:
            marker = "  <-- globally selected" if item is chosen else ""
            print(
                f"  {item['side']}::{item['layer']}, "
                f"priority={item['score']:.6g}{marker}"
            )

        selected_model, selected_layers = chosen['controller'].run_negation(
            chosen['model'],
            chosen['updates'],
            retain_layer_updates=chosen['retain_updates'],
            forced_layers=[chosen['layer']],
            precomputed_alpha=chosen['alpha_dict'],
        )
        if chosen['side'] == 'client':
            out_client = selected_model
        else:
            out_server = selected_model
        negated_layers[chosen['side']] = selected_layers
        if getattr(FL_params, 'collect_ablation_diagnostics', False):
            FL_params.ablation_negation_diagnostics[chosen['side']] = (
                chosen['controller'].last_negation_diagnostics
            )
        print(
            f"[SURE] FINAL global joint-mode layer: "
            f"{chosen['side']}::{chosen['layer']}"
        )
        print(f"[SURE] SURE negation completed. negated_layers={negated_layers}")
        print("=" * 70 + "\n")
        return out_client, out_server, negated_layers

    if mode_unlearns_client(mode):
        print("\n[SURE-client] ----- Client-side SURE starts -----")
        client_group_count = 0
        if (_is_temporal_beta_alpha_source(alpha_source) or alpha_source in ['forget_client_local_epoch_update_history', 'client_local_epoch_update_history', 'local_epoch_update_history', 'local_epoch', 'forget_client_update_history', 'client_update_history', 'forget_client']):
            client_updates, client_group_count, client_agg, client_source_used = build_layer_updates_from_forget_client_history(
                FL_params, 'client', current_model=out_client
            )
            if client_updates:
                print(
                    f"[SURE-client] Alpha built from forget_client_idx={getattr(FL_params, 'forget_client_idx', 0)} "
                    f"own client-side update groups: {client_group_count}, source={client_source_used}, aggregation={client_agg}"
                )
            else:
                print("[SURE-client] Warning: no forgotten-client client-side update history found; fallback to model-difference features.")
                client_updates = build_layer_updates_from_model(out_client, reference_client_model)
        else:
            client_updates = build_layer_updates_from_model(out_client, reference_client_model)
        _print_sure_layer_update_table('client', client_updates, top_n=debug_top_n)
        if not client_updates:
            print("[SURE-client] Warning: empty client layer_updates, fallback to original NoT client negation.")
            out_client, client_prefix = negate_first_layer_parameters(out_client)
            negated_layers['client'] = client_prefix
        else:
            client_controller = _create_sure_controller(FL_params, strategy, 'client')
            retain_client_updates = (
                _get_gamma_retain_layer_updates(FL_params, 'client')
                if gamma_component_enabled else
                _get_dual_R_retain_layer_updates(
                    FL_params, 'client', out_client
                )
            )
            out_client, selected_client_layers = client_controller.run_negation(
                out_client, client_updates, retain_layer_updates=retain_client_updates
            )
            negated_layers['client'] = selected_client_layers
            if getattr(FL_params, 'collect_ablation_diagnostics', False):
                FL_params.ablation_negation_diagnostics['client'] = client_controller.last_negation_diagnostics
            print(f"[SURE-client] FINAL selected client layer(s): {selected_client_layers}")
            print(f"[SURE-client] FINAL priority map: {client_controller.last_layer_priority}")
        print("[SURE-client] ----- Client-side SURE ends -----")

    if mode_unlearns_server(mode):
        print("\n[SURE-server] ----- Server-side SURE starts -----")
        server_group_count = 0
        if (_is_temporal_beta_alpha_source(alpha_source) or alpha_source in ['forget_client_local_epoch_update_history', 'client_local_epoch_update_history', 'local_epoch_update_history', 'local_epoch', 'forget_client_update_history', 'client_update_history', 'forget_client']):
            server_updates, server_group_count, server_agg, server_source_used = build_layer_updates_from_forget_client_history(
                FL_params, 'server', current_model=out_server
            )
            if server_updates:
                print(
                    f"[SURE-server] Alpha built from forget_client_idx={getattr(FL_params, 'forget_client_idx', 0)} "
                    f"own server-side update groups: {server_group_count}, source={server_source_used}, aggregation={server_agg}"
                )
            else:
                print("[SURE-server] Warning: no forgotten-client server-side update history found; fallback to model-difference features.")
                server_updates = build_layer_updates_from_model(out_server, reference_server_model)
        else:
            server_updates = build_layer_updates_from_model(out_server, reference_server_model)
        _print_sure_layer_update_table('server', server_updates, top_n=debug_top_n)
        if not server_updates:
            print("[SURE-server] Warning: empty server layer_updates, fallback to original NoT server negation.")
            out_server, server_prefix = negate_first_layer_parameters(out_server)
            negated_layers['server'] = server_prefix
        else:
            server_controller = _create_sure_controller(FL_params, strategy, 'server')
            retain_server_updates = (
                _get_gamma_retain_layer_updates(FL_params, 'server')
                if gamma_component_enabled else
                _get_dual_R_retain_layer_updates(
                    FL_params, 'server', out_server
                )
            )
            out_server, selected_server_layers = server_controller.run_negation(
                out_server, server_updates, retain_layer_updates=retain_server_updates
            )
            negated_layers['server'] = selected_server_layers
            if getattr(FL_params, 'collect_ablation_diagnostics', False):
                FL_params.ablation_negation_diagnostics['server'] = server_controller.last_negation_diagnostics
            print(f"[SURE-server] FINAL selected server layer(s): {selected_server_layers}")
            print(f"[SURE-server] FINAL priority map: {server_controller.last_layer_priority}")
        print("[SURE-server] ----- Server-side SURE ends -----")

    print(f"\n[SURE] SURE negation completed. negated_layers={negated_layers}")
    print("=" * 70 + "\n")
    return out_client, out_server, negated_layers


def sfl_local_train_once_with_mode(client_model, server_model, data_loader, FL_params, device,
                                  update_client=True, update_server=True):
    """Run one local SFL round, updating only the selected endpoints."""
    if hasattr(torch.cuda, 'empty_cache'):
        torch.cuda.empty_cache()

    # Use eval mode on frozen endpoints to keep buffers such as BatchNorm
    # running_mean and running_var from changing during the forward pass.
    client_model.train() if update_client else client_model.eval()
    server_model.train() if update_server else server_model.eval()
    client_model.to(device)
    server_model.to(device)

    original_client_requires_grad = {name: param.requires_grad for name, param in client_model.named_parameters()}
    original_server_requires_grad = {name: param.requires_grad for name, param in server_model.named_parameters()}

    for _, param in client_model.named_parameters():
        param.requires_grad_(bool(update_client))
    for _, param in server_model.named_parameters():
        param.requires_grad_(bool(update_server))

    client_optimizer = None
    server_optimizer = None
    if update_client:
        client_optimizer = optim.SGD(
            client_model.parameters(),
            lr=FL_params.local_lr,
            momentum=getattr(FL_params, 'optimizer_momentum', 0.9),
            weight_decay=getattr(FL_params, 'optimizer_weight_decay', 1e-4)
        )
    if update_server:
        server_optimizer = optim.SGD(
            server_model.parameters(),
            lr=FL_params.local_lr,
            momentum=getattr(FL_params, 'optimizer_momentum', 0.9),
            weight_decay=getattr(FL_params, 'optimizer_weight_decay', 1e-4)
        )

    criterion = nn.CrossEntropyLoss()
    total_client_loss = 0.0
    total_server_loss = 0.0
    batch_count = 0

    for _ in range(FL_params.local_epoch):
        for data, target in data_loader:
            data, target = data.to(device), target.to(device)

            if client_optimizer is not None:
                client_optimizer.zero_grad(set_to_none=True)
            if server_optimizer is not None:
                server_optimizer.zero_grad(set_to_none=True)

            activations = client_model(data)
            activations = activations.detach().requires_grad_(True)
            outputs = server_model(activations)

            loss = criterion(outputs, target)
            loss.backward()

            grad_activations = activations.grad.detach().clone() if update_client else None

            if server_optimizer is not None:
                server_optimizer.step()

            if update_client and client_optimizer is not None and grad_activations is not None:
                client_optimizer.zero_grad(set_to_none=True)
                client_forward = client_model(data)
                client_forward.backward(grad_activations)
                client_optimizer.step()

            total_client_loss += loss.item()
            total_server_loss += loss.item()
            batch_count += 1

    for name, param in client_model.named_parameters():
        param.requires_grad_(original_client_requires_grad[name])
    for name, param in server_model.named_parameters():
        param.requires_grad_(original_server_requires_grad[name])

    del client_optimizer, server_optimizer
    if hasattr(torch.cuda, 'empty_cache'):
        torch.cuda.empty_cache()

    avg_client_loss = total_client_loss / batch_count if batch_count > 0 else 0.0
    avg_server_loss = total_server_loss / batch_count if batch_count > 0 else 0.0
    return avg_client_loss, avg_server_loss


def sfl_global_train_once_with_mode(global_client_model, global_server_model,
                                    client_loaders, val_loader, FL_params,
                                    mode='joint', skip_forget_client=True, client_weights=None):
    """Run one global fine-tuning round in client_only, server_only, or joint mode."""
    device = torch.device("cuda" if FL_params.use_gpu * FL_params.cuda_state else "cpu")

    training_mode = mode_recovery_training_mode(mode)
    update_client = mode_unlearns_client(training_mode)
    update_server = mode_unlearns_server(training_mode)

    client_models = []
    server_models = []

    for _ in range(FL_params.N_client):
        client_models.append(safe_model_copy(global_client_model))
        server_models.append(safe_model_copy(global_server_model))

    for client_idx in range(FL_params.N_client):
        if skip_forget_client and FL_params.forget_client_idx == client_idx:
            continue

        local_client = client_models[client_idx]
        local_server = server_models[client_idx]

        sfl_local_train_once_with_mode(
            local_client,
            local_server,
            client_loaders[client_idx],
            FL_params,
            device,
            update_client=update_client,
            update_server=update_server,
        )

        client_models[client_idx] = local_client
        server_models[client_idx] = local_server

    if FL_params.forget_client_idx in range(FL_params.N_client) and (FL_params.if_unlearning or FL_params.if_retrain):
        client_models.pop(FL_params.forget_client_idx)
        server_models.pop(FL_params.forget_client_idx)

    if val_loader is not None and client_models and server_models:
        global_client_temp = sfl_fedavg(client_models, client_weights)
        global_server_temp = sfl_fedavg(server_models, client_weights)
        val_loss, val_acc = SFL_test(global_client_temp, global_server_temp, val_loader, FL_params)
        print(f"  NoT fine-tune validation acc: {val_acc:.2f}%")
        del global_client_temp, global_server_temp
        if hasattr(torch.cuda, 'empty_cache'):
            torch.cuda.empty_cache()

    return client_models, server_models


def _not_retain_batch(data, target, forget_class):
    """Filter out forget-class samples when a class-level forget target is known."""
    if forget_class is None or int(forget_class) < 0:
        return data, target
    mask = target != int(forget_class)
    if not torch.any(mask):
        return None, None
    return data[mask], target[mask]


def _not_alpha_tensor_to_importance(alpha_tensor, FL_params):
    """Map saved alpha-like tensors back to [0, 1] importance if needed."""
    if alpha_tensor is None:
        return None
    alpha = alpha_tensor.detach().float().cpu() if torch.is_tensor(alpha_tensor) else torch.tensor(alpha_tensor).float()
    if alpha.numel() == 0:
        return None
    if float(alpha.min().item()) >= 0.0 and float(alpha.max().item()) <= 1.0:
        return torch.clamp(alpha, 0.0, 1.0)
    return torch.clamp(-alpha, 0.0, 1.0)


def _not_extract_param_importance_from_layer_updates(layer_updates, model, FL_params):
    """Return param_name -> retained-client alpha importance tensor on CPU."""
    if not layer_updates:
        return {}
    expected_shapes = {name: tuple(param.shape) for name, param in model.named_parameters()}
    importance_map = {}
    for _, feats in (layer_updates or {}).items():
        param_features = feats.get('param_features', {}) if isinstance(feats, dict) else {}
        for param_name, pf in (param_features or {}).items():
            if param_name not in expected_shapes or not isinstance(pf, dict):
                continue
            importance = pf.get('precomputed_neuron_importance', None)
            if importance is None:
                importance = _not_alpha_tensor_to_importance(pf.get('precomputed_neuron_alpha', None), FL_params)
            elif torch.is_tensor(importance):
                importance = torch.clamp(importance.detach().float().cpu(), 0.0, 1.0)
            else:
                importance = torch.tensor(importance).float().cpu().clamp(0.0, 1.0)
            if importance is None:
                continue
            if tuple(importance.shape) == expected_shapes[param_name]:
                importance_map[param_name] = importance
    return importance_map


def _not_extract_param_importance_from_R_cache_entry(cache_entry, model):
    """Read parameter-level R tensors directly from one client's online R cache."""
    if not isinstance(cache_entry, dict):
        return {}
    R_state = cache_entry.get('R_state', {}) or {}
    expected_shapes = {
        name: tuple(param.shape) for name, param in model.named_parameters()
    }
    importance_map = {}
    for param_name, R in R_state.items():
        if param_name not in expected_shapes or not torch.is_tensor(R):
            continue
        R = torch.clamp(R.detach().float().cpu(), 0.0, 1.0)
        if tuple(R.shape) == expected_shapes[param_name]:
            importance_map[param_name] = R
    return importance_map


def _not_build_retain_side_R_importance(FL_params, model, side,
                                        active_client_ids=None):
    """Aggregate retained clients' cached R into common retained importance."""
    side = str(side).strip().lower()
    cache_attr = f'not_retain_{side}_R_importance_cache'
    cached = getattr(FL_params, cache_attr, None)
    if cached:
        return cached

    R_cache = getattr(FL_params, f'sure_temporal_{side}_R_cache', None) or {}
    if not R_cache:
        print(
            f"  Warning: dual-R recovery found no {side} R cache; "
            "retained guidance disabled"
        )
        return {}

    forget_client_idx = int(getattr(FL_params, 'forget_client_idx', 0))
    if active_client_ids is None:
        active_client_ids = [
            client_id for client_id in R_cache.keys()
            if int(client_id) != forget_client_idx
        ]
    if getattr(FL_params, 'class_unlearning', False):
        # Cache keys represent classes, not the physical recovery clients.
        active_client_ids = [k for k in R_cache if int(k) != forget_client_idx]
    active_client_ids = [
        int(client_id) for client_id in active_client_ids
        if int(client_id) != forget_client_idx
    ]

    param_values = {}
    used_client_ids = []
    for client_id in active_client_ids:
        cache_entry = R_cache.get(client_id)
        if cache_entry is None:
            cache_entry = R_cache.get(str(client_id))
        client_importance = _not_extract_param_importance_from_R_cache_entry(
            cache_entry,
            model,
        )
        if not client_importance:
            continue
        used_client_ids.append(client_id)
        for param_name, R in client_importance.items():
            weight = max(float(cache_entry.get('sample_count', 1)), 1.0)
            param_values.setdefault(param_name, []).append((R, weight))

    eps = float(getattr(FL_params, 'not_retain_R_epsilon', 1e-8))
    retain_importance = {}
    for param_name, values in param_values.items():
        if not values:
            continue
        expected_shape = tuple(values[0][0].shape)
        aligned = [
            torch.clamp(value.detach().float().cpu(), 0.0, 1.0)
            for value, weight in values
            if tuple(value.shape) == expected_shape
        ]
        if not aligned:
            continue
        stacked = torch.stack(aligned, dim=0)
        weights = torch.tensor([weight for value, weight in values if tuple(value.shape) == expected_shape])
        weights = weights / weights.sum()
        weights = weights.reshape((-1,) + (1,) * (stacked.ndim - 1))
        mu_R = (stacked * weights).sum(dim=0)
        sigma_R = (
            ((stacked - mu_R).pow(2) * weights).sum(dim=0).sqrt()
            if stacked.shape[0] > 1
            else torch.zeros_like(mu_R)
        )
        consistency_R = torch.clamp(
            1.0 - sigma_R / (mu_R + eps),
            0.0,
            1.0,
        )
        retain_importance[param_name] = torch.clamp(
            mu_R * consistency_R,
            0.0,
            1.0,
        )

    setattr(FL_params, cache_attr, retain_importance)
    print(
        f"  Dual-R recovery: built common retained R for "
        f"{len(retain_importance)} {side} parameter tensor(s) from "
        f"{len(used_client_ids)} retained client(s)"
    )
    return retain_importance


def _not_build_forget_side_R_importance(FL_params, model, side):
    """Read the forgotten client's suppression importance directly from R."""
    side = str(side).strip().lower()
    cache_attr = f'not_forget_{side}_R_importance_cache'
    cached = getattr(FL_params, cache_attr, None)
    if cached:
        return cached

    forget_client_idx = int(getattr(FL_params, 'forget_client_idx', 0))
    R_cache = getattr(FL_params, f'sure_temporal_{side}_R_cache', None) or {}
    cache_entry = R_cache.get(forget_client_idx)
    if cache_entry is None:
        cache_entry = R_cache.get(str(forget_client_idx))
    forget_importance = _not_extract_param_importance_from_R_cache_entry(
        cache_entry,
        model,
    )
    setattr(FL_params, cache_attr, forget_importance)
    if forget_importance:
        print(
            f"  Dual-R recovery: loaded forgotten-client R for "
            f"{len(forget_importance)} {side} parameter tensor(s)"
        )
    else:
        print(
            f"  Warning: dual-R recovery found no forgotten-client {side} R; "
            "suppression guidance disabled"
        )
    return forget_importance


def _not_build_retain_client_R_importance(FL_params, client_model,
                                          active_client_ids=None):
    return _not_build_retain_side_R_importance(
        FL_params,
        client_model,
        'client',
        active_client_ids=active_client_ids,
    )


def _not_build_retain_server_R_importance(FL_params, server_model,
                                          active_client_ids=None):
    return _not_build_retain_side_R_importance(
        FL_params,
        server_model,
        'server',
        active_client_ids=active_client_ids,
    )


def _not_build_forget_client_R_importance(FL_params, client_model):
    return _not_build_forget_side_R_importance(
        FL_params, client_model, 'client'
    )


def _not_build_forget_server_R_importance(FL_params, server_model):
    return _not_build_forget_side_R_importance(
        FL_params, server_model, 'server'
    )


def _not_build_retain_side_alpha_importance(FL_params, model, side, active_client_ids=None):
    """
    Aggregate retained clients' alpha into common importance:
        mu_R = mean(alpha_i), sigma_R = std(alpha_i),
        c_R = clip(1 - sigma_R / (mu_R + eps), 0, 1),
        a_R = mu_R * c_R.
    """
    side = str(side).strip().lower()
    cache_attr = f'not_retain_{side}_alpha_importance_cache'
    temporal_cache_attr = f'sure_temporal_{side}_alpha_cache'
    temporal_info_attr = f'sure_temporal_{side}_alpha_info'

    cached = getattr(FL_params, cache_attr, None)
    if cached:
        return cached

    alpha_cache = getattr(FL_params, temporal_cache_attr, None)
    if bool(getattr(FL_params, 'sure_online_alpha', False)):
        forget_client_idx = int(getattr(FL_params, 'forget_client_idx', 0))
        if active_client_ids is None:
            R_cache = getattr(FL_params, f'sure_temporal_{side}_R_cache', None) or {}
            requested_ids = [idx for idx in R_cache.keys() if int(idx) != forget_client_idx]
        else:
            requested_ids = [idx for idx in active_client_ids if int(idx) != forget_client_idx]
        alpha_cache = materialize_sure_alpha_from_R(
            FL_params,
            side,
            client_ids=requested_ids,
        )
    if not alpha_cache:
        if bool(getattr(FL_params, 'sure_online_alpha', False)):
            print(f"  Warning: retain-alpha recovery found no {side} R cache; alpha guidance disabled")
            return {}
        else:
            alpha_cache, alpha_infos = build_temporal_layer_updates_for_all_clients(
                FL_params, side, current_model=model
            )
            if alpha_cache:
                setattr(FL_params, temporal_cache_attr, alpha_cache)
                setattr(FL_params, temporal_info_attr, alpha_infos)

    if not alpha_cache:
        print(f"  Warning: retain-alpha recovery found no {side} alpha cache; alpha guidance disabled")
        return {}

    forget_client_idx = int(getattr(FL_params, 'forget_client_idx', 0))
    if active_client_ids is None:
        active_client_ids = [idx for idx in alpha_cache.keys() if int(idx) != forget_client_idx]
    active_client_ids = [int(idx) for idx in active_client_ids if int(idx) != forget_client_idx]

    param_values = {}
    for client_idx in active_client_ids:
        layer_updates = alpha_cache.get(client_idx)
        client_importance = _not_extract_param_importance_from_layer_updates(
            layer_updates, model, FL_params
        )
        for param_name, importance in client_importance.items():
            param_values.setdefault(param_name, []).append(importance)

    eps = float(getattr(FL_params, 'not_retain_alpha_epsilon', 1e-8))
    retain_importance = {}
    for param_name, values in param_values.items():
        if not values:
            continue
        shape = tuple(values[0].shape)
        aligned = [torch.clamp(v.detach().float().cpu(), 0.0, 1.0) for v in values if tuple(v.shape) == shape]
        if not aligned:
            continue
        stack = torch.stack(aligned, dim=0)
        mu_r = stack.mean(dim=0)
        sigma_r = stack.std(dim=0, unbiased=False) if stack.shape[0] > 1 else torch.zeros_like(mu_r)
        c_r = torch.clamp(1.0 - sigma_r / (mu_r + eps), 0.0, 1.0)
        retain_importance[param_name] = torch.clamp(mu_r * c_r, 0.0, 1.0)

    setattr(FL_params, cache_attr, retain_importance)
    print(
        f"  Retain-alpha recovery: built common alpha importance for "
        f"{len(retain_importance)} {side} parameter tensor(s) from "
        f"{len(active_client_ids)} retained client(s)"
    )
    return retain_importance


def _not_get_retain_side_alpha_protect(FL_params, model, side, active_client_ids=None):
    """Return retained-union importance used to avoid suppressing shared parameters."""
    side = str(side).strip().lower()
    cache_attr = f'not_retain_{side}_alpha_protect_cache'
    cached = getattr(FL_params, cache_attr, None)
    if cached:
        return cached
    _not_build_retain_side_alpha_importance(
        FL_params,
        model,
        side,
        active_client_ids=active_client_ids,
    )
    return getattr(FL_params, cache_attr, {}) or {}


def _not_build_retain_client_alpha_importance(FL_params, client_model, active_client_ids=None):
    return _not_build_retain_side_alpha_importance(
        FL_params,
        client_model,
        'client',
        active_client_ids=active_client_ids,
    )


def _not_build_retain_server_alpha_importance(FL_params, server_model, active_client_ids=None):
    return _not_build_retain_side_alpha_importance(
        FL_params,
        server_model,
        'server',
        active_client_ids=active_client_ids,
    )


def _not_build_forget_side_alpha_importance(FL_params, model, side):
    """Build forgotten client's alpha importance for recovery suppression."""
    side = str(side).strip().lower()
    cache_attr = f'not_forget_{side}_alpha_importance_cache'
    cached = getattr(FL_params, cache_attr, None)
    if cached:
        return cached

    forget_client_idx = int(getattr(FL_params, 'forget_client_idx', 0))
    if bool(getattr(FL_params, 'sure_online_alpha', False)):
        alpha_cache = materialize_sure_alpha_from_R(
            FL_params,
            side,
            client_ids=[forget_client_idx],
        )
    else:
        alpha_cache = getattr(FL_params, f'sure_temporal_{side}_alpha_cache', None)
    layer_updates = None
    if alpha_cache and forget_client_idx in alpha_cache:
        layer_updates = alpha_cache.get(forget_client_idx)
    else:
        layer_updates, _, _, _ = build_layer_updates_from_forget_client_history(
            FL_params,
            side,
            current_model=model,
        )

    forget_importance = _not_extract_param_importance_from_layer_updates(
        layer_updates,
        model,
        FL_params,
    )
    setattr(FL_params, cache_attr, forget_importance)
    print(
        f"  Forget-alpha recovery: built suppression importance for "
        f"{len(forget_importance)} {side} parameter tensor(s)"
    )
    return forget_importance


def _not_build_forget_client_alpha_importance(FL_params, client_model):
    return _not_build_forget_side_alpha_importance(FL_params, client_model, 'client')


def _not_build_forget_server_alpha_importance(FL_params, server_model):
    return _not_build_forget_side_alpha_importance(FL_params, server_model, 'server')


def _not_build_forget_exclusive_importance(FL_params, forget_importance,
                                           retain_protect_importance, side):
    """
    Keep only parameters that are important to the forgotten client but weakly
    supported by retained clients:
        e_F = a_F * (1 - a_R_protect) ** p.
    A global Top-Q mask limits suppression to the strongest exclusive scores.
    """
    side = str(side).strip().lower()
    cache_attr = f'not_forget_{side}_exclusive_importance_cache'
    cached = getattr(FL_params, cache_attr, None)
    if cached:
        return cached
    if not forget_importance:
        setattr(FL_params, cache_attr, {})
        return {}

    power = max(float(getattr(FL_params, 'not_forget_exclusive_power', 2.0)), 0.0)
    ratio = float(getattr(FL_params, 'not_forget_exclusive_ratio', 0.20))
    ratio = min(max(ratio, 0.0), 1.0)
    raw_scores = {}
    flattened_scores = []

    for name, forget_tensor in forget_importance.items():
        score = torch.clamp(forget_tensor.detach().float().cpu(), 0.0, 1.0)
        protect_tensor = (retain_protect_importance or {}).get(name)
        if protect_tensor is not None and tuple(protect_tensor.shape) == tuple(score.shape):
            protect_tensor = torch.clamp(protect_tensor.detach().float().cpu(), 0.0, 1.0)
            score = score * torch.pow(1.0 - protect_tensor, power)
        raw_scores[name] = score
        flattened_scores.append(score.reshape(-1))

    if not flattened_scores or ratio <= 0.0:
        exclusive_importance = {
            name: torch.zeros_like(score) for name, score in raw_scores.items()
        }
        setattr(FL_params, cache_attr, exclusive_importance)
        return exclusive_importance

    all_scores = torch.cat(flattened_scores, dim=0)
    if ratio >= 1.0:
        threshold = all_scores.min()
    else:
        threshold = torch.quantile(all_scores, 1.0 - ratio)

    exclusive_importance = {}
    selected_count = 0
    total_count = int(all_scores.numel())
    for name, score in raw_scores.items():
        selected = score >= threshold
        if float(threshold) <= 0.0:
            selected = selected & (score > 0.0)
        selected_count += int(selected.sum().item())
        exclusive_importance[name] = score * selected.to(dtype=score.dtype)

    setattr(FL_params, cache_attr, exclusive_importance)
    selected_ratio = selected_count / max(total_count, 1)
    print(
        f"  Forget-alpha recovery: {side} exclusive Top-Q selected "
        f"{selected_count}/{total_count} parameters ({selected_ratio:.2%}), "
        f"Q={ratio:.2%}, p={power:.2f}"
    )
    return exclusive_importance


def _not_R_stability_loss(student_client_model, reference_client_model,
                          R_importance, device):
    """Tensor-balanced stability weighted directly by cached R importance."""
    if not R_importance:
        return torch.zeros((), device=device)
    reference_params = dict(reference_client_model.named_parameters())
    losses = []
    for name, param in student_client_model.named_parameters():
        if name not in reference_params or name not in R_importance:
            continue
        importance = R_importance[name].to(device=device, dtype=param.dtype)
        if tuple(importance.shape) != tuple(param.shape):
            continue
        reference = reference_params[name].detach().to(device=device, dtype=param.dtype)
        losses.append((importance * (param - reference).pow(2)).mean())
    if not losses:
        return torch.zeros((), device=device)
    return torch.stack(losses).mean()


def _not_apply_R_recovery_gradient_gate(model, retain_R_importance,
                                        forget_R_importance, beta_r,
                                        beta_f, device):
    """Promote common retained R while suppressing forgotten-client R."""
    if (
        (not retain_R_importance or float(beta_r) <= 0.0)
        and (not forget_R_importance or float(beta_f) <= 0.0)
    ):
        return None
    total_sum = 0.0
    total_count = 0
    scale_min = None
    scale_max = None
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.grad is None:
                continue
            scale = torch.ones_like(param.grad)
            forget_suppress = None
            if forget_R_importance and name in forget_R_importance:
                forget_importance = forget_R_importance[name].to(device=device, dtype=param.grad.dtype)
                if tuple(forget_importance.shape) == tuple(param.grad.shape):
                    if float(beta_f) > 0.0:
                        forget_suppress = torch.clamp(
                            1.0 - float(beta_f) * forget_importance,
                            min=0.0,
                            max=1.0,
                        )
            if retain_R_importance and name in retain_R_importance and float(beta_r) > 0.0:
                retain_importance = retain_R_importance[name].to(device=device, dtype=param.grad.dtype)
                if tuple(retain_importance.shape) == tuple(param.grad.shape):
                    scale = scale * (1.0 + float(beta_r) * retain_importance)
            if forget_suppress is not None:
                scale = scale * forget_suppress
            param.grad.mul_(scale)
            total_sum += float(scale.detach().double().sum().item())
            total_count += int(scale.numel())
            current_min = float(scale.detach().min().item())
            current_max = float(scale.detach().max().item())
            scale_min = current_min if scale_min is None else min(scale_min, current_min)
            scale_max = current_max if scale_max is None else max(scale_max, current_max)
    if total_count <= 0:
        return None
    return {
        'sum': total_sum,
        'elements': total_count,
        'min': scale_min,
        'max': scale_max,
    }


def _not_record_recovery_gate_diagnostics(FL_params, side, stats):
    if not stats or not bool(getattr(FL_params, 'collect_ablation_diagnostics', False)):
        return
    root = getattr(FL_params, 'ablation_recovery_gate_diagnostics', None)
    if not isinstance(root, dict):
        root = {}
        FL_params.ablation_recovery_gate_diagnostics = root
    entry = root.setdefault(side, {
        'calls': 0,
        'elements': 0,
        'scale_sum': 0.0,
        'scale_min': None,
        'scale_max': None,
        'scale_mean': 0.0,
    })
    entry['calls'] += 1
    entry['elements'] += int(stats['elements'])
    entry['scale_sum'] += float(stats['sum'])
    entry['scale_min'] = (
        float(stats['min']) if entry['scale_min'] is None
        else min(float(entry['scale_min']), float(stats['min']))
    )
    entry['scale_max'] = (
        float(stats['max']) if entry['scale_max'] is None
        else max(float(entry['scale_max']), float(stats['max']))
    )
    entry['scale_mean'] = entry['scale_sum'] / max(entry['elements'], 1)


def _not_set_requires_grad(model, enabled):
    original = {name: param.requires_grad for name, param in model.named_parameters()}
    for param in model.parameters():
        param.requires_grad_(bool(enabled))
    return original


def _not_restore_requires_grad(model, original_requires_grad):
    for name, param in model.named_parameters():
        if name in original_requires_grad:
            param.requires_grad_(original_requires_grad[name])


def _not_train_mode_aware_dual_R_local_round(client_model, server_model,
                                             reference_client_model, reference_server_model,
                                             data_loader, FL_params, device,
                                             forget_class=-1, update_client=True,
                                             update_server=True,
                                             retain_client_importance=None,
                                             retain_server_importance=None,
                                             forget_client_importance=None,
                                             forget_server_importance=None):
    """Dual-R recovery that updates exactly the side(s) selected by unlearning."""
    client_model.train() if update_client else client_model.eval()
    server_model.train() if update_server else server_model.eval()
    reference_client_model.eval()
    reference_server_model.eval()

    original_client_requires_grad = _not_set_requires_grad(client_model, update_client)
    original_server_requires_grad = _not_set_requires_grad(server_model, update_server)

    optimizer_params = []
    if update_client:
        optimizer_params.extend(list(client_model.parameters()))
    if update_server:
        optimizer_params.extend(list(server_model.parameters()))
    if not optimizer_params:
        _not_restore_requires_grad(client_model, original_client_requires_grad)
        _not_restore_requires_grad(server_model, original_server_requires_grad)
        return 0.0

    optimizer = optim.SGD(
        optimizer_params,
        lr=FL_params.local_lr,
        momentum=getattr(FL_params, 'optimizer_momentum', 0.9),
        weight_decay=getattr(FL_params, 'optimizer_weight_decay', 1e-4),
    )
    criterion = nn.CrossEntropyLoss()
    retain_R_beta = max(float(getattr(FL_params, 'not_retain_R_beta', 0.25)), 0.0)
    retain_R_lambda = max(float(getattr(FL_params, 'not_retain_R_lambda', 0.01)), 0.0)
    # Use one fixed suppression coefficient in every recovery round.
    forget_R_beta = max(float(getattr(FL_params, 'not_forget_R_beta', 0.99)), 0.0)
    forget_R_lambda = max(float(getattr(FL_params, 'not_forget_R_lambda', 0.01)), 0.0)

    total_loss = 0.0
    batch_count = 0

    for _ in range(max(1, int(getattr(FL_params, 'local_epoch', 1)))):
        for data, target in data_loader:
            data, target = data.to(device), target.to(device)
            data, target = _not_retain_batch(data, target, forget_class)
            if data is None:
                continue

            optimizer.zero_grad(set_to_none=True)
            logits = server_model(client_model(data))
            loss = criterion(logits, target)

            if retain_R_lambda > 0.0 and update_client:
                loss = loss + retain_R_lambda * _not_R_stability_loss(
                    client_model,
                    reference_client_model,
                    retain_client_importance,
                    device,
                )
            if retain_R_lambda > 0.0 and update_server:
                loss = loss + retain_R_lambda * _not_R_stability_loss(
                    server_model,
                    reference_server_model,
                    retain_server_importance,
                    device,
                )
            if forget_R_lambda > 0.0 and update_client:
                loss = loss + forget_R_lambda * _not_R_stability_loss(
                    client_model,
                    reference_client_model,
                    forget_client_importance,
                    device,
                )
            if forget_R_lambda > 0.0 and update_server:
                loss = loss + forget_R_lambda * _not_R_stability_loss(
                    server_model,
                    reference_server_model,
                    forget_server_importance,
                    device,
                )

            loss.backward()
            if update_client:
                gate_stats = _not_apply_R_recovery_gradient_gate(
                    client_model,
                    retain_client_importance,
                    forget_client_importance,
                    retain_R_beta,
                    forget_R_beta,
                    device,
                )
                _not_record_recovery_gate_diagnostics(FL_params, 'client', gate_stats)
            if update_server:
                gate_stats = _not_apply_R_recovery_gradient_gate(
                    server_model,
                    retain_server_importance,
                    forget_server_importance,
                    retain_R_beta,
                    forget_R_beta,
                    device,
                )
                _not_record_recovery_gate_diagnostics(FL_params, 'server', gate_stats)
            optimizer.step()

            total_loss += float(loss.item())
            batch_count += 1

    _not_restore_requires_grad(client_model, original_client_requires_grad)
    _not_restore_requires_grad(server_model, original_server_requires_grad)

    del optimizer
    if hasattr(torch.cuda, 'empty_cache'):
        torch.cuda.empty_cache()
    return total_loss / batch_count if batch_count > 0 else 0.0


def _not_mode_aware_dual_R_recovery_round(current_client_model, current_server_model,
                                          client_data_loaders, active_client_ids,
                                          client_weights, FL_params, device,
                                          recovery_training_mode):
    """Recover the same side(s) that were changed by the unlearning mode."""
    update_client = mode_unlearns_client(recovery_training_mode)
    update_server = mode_unlearns_server(recovery_training_mode)
    forget_class = int(getattr(FL_params, 'forget_class', -1))

    retain_client_importance = None
    retain_server_importance = None
    forget_client_importance = None
    forget_server_importance = None
    if update_client:
        retain_client_importance = _not_build_retain_client_R_importance(
            FL_params,
            current_client_model,
            active_client_ids=active_client_ids,
        )
        forget_client_importance = _not_build_forget_client_R_importance(
            FL_params,
            current_client_model,
        )
    if update_server:
        retain_server_importance = _not_build_retain_server_R_importance(
            FL_params,
            current_server_model,
            active_client_ids=active_client_ids,
        )
        forget_server_importance = _not_build_forget_server_R_importance(
            FL_params,
            current_server_model,
        )

    local_client_models = []
    local_server_models = []
    reference_client_model = safe_model_copy(current_client_model).to(device)
    reference_server_model = safe_model_copy(current_server_model).to(device)

    for client_idx in active_client_ids:
        local_client = safe_model_copy(current_client_model).to(device)
        local_server = safe_model_copy(current_server_model).to(device)
        _not_train_mode_aware_dual_R_local_round(
            local_client,
            local_server,
            reference_client_model,
            reference_server_model,
            client_data_loaders[client_idx],
            FL_params,
            device,
            forget_class=forget_class,
            update_client=update_client,
            update_server=update_server,
            retain_client_importance=retain_client_importance,
            retain_server_importance=retain_server_importance,
            forget_client_importance=forget_client_importance,
            forget_server_importance=forget_server_importance,
        )
        if update_client:
            local_client_models.append(local_client)
        if update_server:
            local_server_models.append(local_server)

    if update_client and local_client_models:
        current_client_model = sfl_fedavg(local_client_models, client_weights).to(device)
    else:
        current_client_model = safe_model_copy(current_client_model).to(device)

    if update_server and local_server_models:
        current_server_model = sfl_fedavg(local_server_models, client_weights).to(device)
    else:
        current_server_model = safe_model_copy(current_server_model).to(device)

    del local_client_models, local_server_models, reference_client_model, reference_server_model
    if hasattr(torch.cuda, 'empty_cache'):
        torch.cuda.empty_cache()
    return current_client_model, current_server_model


def _not_forget_data_avoidance_loss(logits, target, margin, epsilon):
    """Push forgotten-client samples away from their original labels under the current server."""
    target = target.long()
    class_count = logits.shape[1]
    target_logits = logits.gather(1, target.view(-1, 1)).squeeze(1)

    other_mask = torch.ones_like(logits, dtype=torch.bool)
    other_mask.scatter_(1, target.view(-1, 1), False)
    other_logits = logits.masked_fill(~other_mask, float('-inf')).max(dim=1).values
    margin_loss = F.relu(target_logits - other_logits + float(margin)).mean()

    probs = F.softmax(logits, dim=1)
    target_probs = probs.gather(1, target.view(-1, 1)).squeeze(1)
    prob_loss = -torch.log(torch.clamp(1.0 - target_probs, min=float(epsilon))).mean()
    entropy_loss = (probs * torch.log(torch.clamp(probs, min=float(epsilon)))).sum(dim=1).mean()

    return margin_loss, prob_loss, entropy_loss


def _not_next_retain_batch(retain_iter, retain_loader):
    if retain_loader is None:
        return None, None, retain_iter
    if retain_iter is None:
        retain_iter = iter(retain_loader)
    try:
        data, target = next(retain_iter)
    except StopIteration:
        retain_iter = iter(retain_loader)
        try:
            data, target = next(retain_iter)
        except StopIteration:
            return None, None, retain_iter
    return data, target, retain_iter


def _not_train_forget_data_avoidance_local_round(client_model, server_model,
                                                 reference_client_model, reference_server_model,
                                                 forget_loader, retain_loader,
                                                 FL_params, device,
                                                 update_client=True, update_server=False,
                                                 forget_client_importance=None,
                                                 forget_server_importance=None):
    """
    FDA-R recovery: use forgotten-client data to avoid the old decision region,
    optionally mixed with weak retained-data CE recovery.
    """
    client_model.train() if update_client else client_model.eval()
    server_model.train() if update_server else server_model.eval()
    reference_client_model.eval()
    reference_server_model.eval()

    original_client_requires_grad = _not_set_requires_grad(client_model, update_client)
    original_server_requires_grad = _not_set_requires_grad(server_model, update_server)

    optimizer_params = []
    if update_client:
        optimizer_params.extend(list(client_model.parameters()))
    if update_server:
        optimizer_params.extend(list(server_model.parameters()))
    if not optimizer_params:
        _not_restore_requires_grad(client_model, original_client_requires_grad)
        _not_restore_requires_grad(server_model, original_server_requires_grad)
        return 0.0

    optimizer = optim.SGD(
        optimizer_params,
        lr=FL_params.local_lr,
        momentum=getattr(FL_params, 'optimizer_momentum', 0.9),
        weight_decay=getattr(FL_params, 'optimizer_weight_decay', 1e-4),
    )
    ce_criterion = nn.CrossEntropyLoss()

    margin = float(getattr(FL_params, 'not_fda_margin', 3.0))
    lambda_avoid = max(float(getattr(FL_params, 'not_fda_lambda_avoid', 15.0)), 0.0)
    lambda_prob = max(float(getattr(FL_params, 'not_fda_lambda_prob', 5.0)), 0.0)
    lambda_entropy = max(float(getattr(FL_params, 'not_fda_lambda_entropy', 0.5)), 0.0)
    lambda_retain = max(float(getattr(FL_params, 'not_fda_lambda_retain', 0.0)), 0.0)
    lambda_anchor = max(float(getattr(FL_params, 'not_fda_lambda_anchor', 0.5)), 0.0)
    epsilon = max(float(getattr(FL_params, 'not_fda_epsilon', 1e-8)), 1e-12)

    total_loss = 0.0
    batch_count = 0
    retain_iter = None

    for _ in range(max(1, int(getattr(FL_params, 'local_epoch', 1)))):
        for forget_data, forget_target in forget_loader:
            forget_data = forget_data.to(device)
            forget_target = forget_target.to(device).long()

            optimizer.zero_grad(set_to_none=True)

            forget_logits = server_model(client_model(forget_data))
            margin_loss, prob_loss, entropy_loss = _not_forget_data_avoidance_loss(
                forget_logits,
                forget_target,
                margin,
                epsilon,
            )
            loss = (
                lambda_avoid * margin_loss
                + lambda_prob * prob_loss
                + lambda_entropy * entropy_loss
            )

            if lambda_retain > 0.0:
                retain_data, retain_target, retain_iter = _not_next_retain_batch(retain_iter, retain_loader)
                if retain_data is not None:
                    retain_data = retain_data.to(device)
                    retain_target = retain_target.to(device).long()
                    retain_logits = server_model(client_model(retain_data))
                    loss = loss + lambda_retain * ce_criterion(retain_logits, retain_target)

            if lambda_anchor > 0.0 and update_client:
                loss = loss + lambda_anchor * _not_R_stability_loss(
                    client_model,
                    reference_client_model,
                    forget_client_importance,
                    device,
                )
            if lambda_anchor > 0.0 and update_server:
                loss = loss + lambda_anchor * _not_R_stability_loss(
                    server_model,
                    reference_server_model,
                    forget_server_importance,
                    device,
                )

            loss.backward()
            optimizer.step()

            total_loss += float(loss.item())
            batch_count += 1

    _not_restore_requires_grad(client_model, original_client_requires_grad)
    _not_restore_requires_grad(server_model, original_server_requires_grad)

    del optimizer
    if hasattr(torch.cuda, 'empty_cache'):
        torch.cuda.empty_cache()
    return total_loss / batch_count if batch_count > 0 else 0.0


def _not_forget_data_avoidance_recovery_round(current_client_model, current_server_model,
                                              client_data_loaders, active_client_ids,
                                              client_weights, FL_params, device,
                                              recovery_training_mode):
    """FDA-R recovery whose update side(s) follow the unlearning mode."""
    update_client = mode_unlearns_client(recovery_training_mode)
    update_server = mode_unlearns_server(recovery_training_mode)
    forget_client_idx = int(getattr(FL_params, 'forget_client_idx', 0))
    if forget_client_idx < 0 or forget_client_idx >= len(client_data_loaders):
        print(f"  Warning: FDA-R found invalid forget_client_idx={forget_client_idx}; skip this round")
        return current_client_model, current_server_model

    forget_loader = client_data_loaders[forget_client_idx]
    lambda_retain = max(float(getattr(FL_params, 'not_fda_lambda_retain', 0.0)), 0.0)

    forget_client_importance = None
    forget_server_importance = None
    if update_client:
        forget_client_importance = _not_build_forget_client_alpha_importance(
            FL_params,
            current_client_model,
        )
    if update_server:
        forget_server_importance = _not_build_forget_server_alpha_importance(
            FL_params,
            current_server_model,
        )

    reference_client_model = safe_model_copy(current_client_model).to(device)
    reference_server_model = safe_model_copy(current_server_model).to(device)

    local_client_models = []
    local_server_models = []
    retained_ids_for_training = active_client_ids if lambda_retain > 0.0 else [None]

    for client_idx in retained_ids_for_training:
        retain_loader = client_data_loaders[client_idx] if client_idx is not None else None
        local_client = safe_model_copy(current_client_model).to(device)
        local_server = safe_model_copy(current_server_model).to(device)
        _not_train_forget_data_avoidance_local_round(
            local_client,
            local_server,
            reference_client_model,
            reference_server_model,
            forget_loader,
            retain_loader,
            FL_params,
            device,
            update_client=update_client,
            update_server=update_server,
            forget_client_importance=forget_client_importance,
            forget_server_importance=forget_server_importance,
        )
        if update_client:
            local_client_models.append(local_client)
        if update_server:
            local_server_models.append(local_server)

    if update_client and local_client_models:
        weights = client_weights if lambda_retain > 0.0 and len(local_client_models) == len(active_client_ids) else None
        current_client_model = sfl_fedavg(local_client_models, weights).to(device)
    else:
        current_client_model = safe_model_copy(current_client_model).to(device)

    if update_server and local_server_models:
        weights = client_weights if lambda_retain > 0.0 and len(local_server_models) == len(active_client_ids) else None
        current_server_model = sfl_fedavg(local_server_models, weights).to(device)
    else:
        current_server_model = safe_model_copy(current_server_model).to(device)

    del local_client_models, local_server_models, reference_client_model, reference_server_model
    if hasattr(torch.cuda, 'empty_cache'):
        torch.cuda.empty_cache()
    return current_client_model, current_server_model


def sfl_weight_negation_unlearning_with_mode(all_global_client_models, all_global_server_models,
                                 client_data_loaders, val_loader, test_loader, FL_params,
                                 retrain_global_client_models=None, retrain_global_server_models=None):
    """NoT: perturb one first layer, then recover with retained clients."""
    if not FL_params.if_unlearning:
        raise ValueError('FL_params.if_unlearning should be True for unlearning')

    mode = normalize_unlearning_mode(getattr(FL_params, 'unlearning_mode', 'joint'))
    recovery_training_mode = mode_recovery_training_mode(mode)
    retain_R_recovery_update_mode = mode_unlearning_target_mode(mode)
    total_epochs = max(len(all_global_client_models) - 1, 1)
    budget = int(getattr(FL_params, 'unlearning_round_budget', 40))
    not_rounds = getattr(FL_params, 'not_finetune_rounds', None)
    if not_rounds is None:
        not_rounds = budget
    not_rounds = max(0, int(not_rounds))
    fda_post_rounds = max(0, int(getattr(FL_params, 'not_fda_post_recovery_rounds', 0)))
    eval_interval = max(1, int(getattr(FL_params, 'save_interval', 1)))
    recovery_mode = str(getattr(FL_params, 'not_recovery_mode', 'fedavg')).strip().lower()
    recovery_mode = recovery_mode.replace('-', '_')
    removed_teacher_modes = {
        'sgcc', 'sgcc_retain_alpha', 'server_guided', 'server_guided_client',
        'server_guided_client_compensation', 'server_guided_retain_alpha',
        'server_guided_client_retain_alpha', 'server_guided_retain_alpha_recovery',
        'virtual_server', 'virtual_server_distill', 'virtual_server_update_distill',
    }
    if recovery_mode in removed_teacher_modes:
        raise ValueError(
            f"Recovery mode '{recovery_mode}' was removed from SURE; use retain_R."
        )
    if recovery_mode in ['old', 'legacy', 'classic', 'normal', 'finetune', 'fine_tune', 'fed_avg']:
        recovery_mode = 'fedavg'
    if recovery_mode in ['fedosd', 'projected', 'fedosd_projection', 'fedosd_posttrain']:
        recovery_mode = 'fedosd_projected'
    if recovery_mode in [
        'retain_r',
        'r_recovery',
        'retain_r_recovery',
        'retain_alpha',
        'alpha_recovery',
        'retain_alpha_recovery',
    ]:
        recovery_mode = 'retain_r'
    if recovery_mode in [
        'fda',
        'fda_r',
        'forget_data',
        'forget_data_avoidance',
        'forget_data_avoidance_recovery',
        'forget_client_data_avoidance',
    ]:
        recovery_mode = 'forget_data_avoidance'
    if recovery_mode not in [
        'fedavg',
        'fedosd_projected',
        'retain_r',
        'forget_data_avoidance',
    ]:
        print(f"  Warning: unknown not_recovery_mode={recovery_mode}, fallback to fedavg")
        recovery_mode = 'fedavg'

    print("\n" + "=" * 60)
    print('NoT UNLEARNING (WEIGHT NEGATION FOR SFL)')
    print(f"{'=' * 60}")
    print(f"Mode: {mode}")
    if recovery_training_mode != mode_unlearning_target_mode(mode):
        print(f"Unlearning target mode: {mode_unlearning_target_mode(mode)}")
        print(f"Recovery training update mode: {recovery_training_mode}")
    print(f"Forget Client: {getattr(FL_params, 'forget_client_idx', -1)}")
    print(f"Fine-tuning rounds: {not_rounds}")
    print(f"Recovery mode: {recovery_mode}")
    if recovery_mode == 'retain_r':
        print("  Dual-R recovery: direct forgotten and retained R caches.")
        print(f"  Dual-R recovery update mode: {retain_R_recovery_update_mode}")
        print(f"  Retained-R beta_R: {getattr(FL_params, 'not_retain_R_beta', 0.25)}")
        print(f"  Retained-R lambda_R: {getattr(FL_params, 'not_retain_R_lambda', 0.01)}")
        print(f"  Forgotten-R beta_F: {getattr(FL_params, 'not_forget_R_beta', 0.99)}")
        print(f"  Forgotten-R lambda_F: {getattr(FL_params, 'not_forget_R_lambda', 0.01)}")
    if recovery_mode == 'forget_data_avoidance':
        print("  FDA-R recovery: forgotten-client data avoids its original labels.")
        print(f"  FDA-R update mode: {retain_R_recovery_update_mode}")
        print(f"  FDA-R margin m: {getattr(FL_params, 'not_fda_margin', 3.0)}")
        print(f"  FDA-R lambda_A: {getattr(FL_params, 'not_fda_lambda_avoid', 15.0)}")
        print(f"  FDA-R lambda_P: {getattr(FL_params, 'not_fda_lambda_prob', 5.0)}")
        print(f"  FDA-R lambda_E: {getattr(FL_params, 'not_fda_lambda_entropy', 0.5)}")
        print(f"  FDA-R lambda_R: {getattr(FL_params, 'not_fda_lambda_retain', 0.0)}")
        print(f"  FDA-R lambda_K: {getattr(FL_params, 'not_fda_lambda_anchor', 0.5)}")
        print(f"  FDA-R post retain-only recovery rounds: {fda_post_rounds}")
    print(f"Evaluation interval: {eval_interval}")

    original_if_unlearning = FL_params.if_unlearning
    original_local_epoch = FL_params.local_epoch
    original_local_lr = float(FL_params.local_lr)
    FL_params.if_unlearning = True
    FL_params.local_epoch = max(1, int(round(original_local_epoch * float(getattr(FL_params, 'forget_local_epoch_ratio', 1.0)))))

    device = torch.device("cuda" if FL_params.use_gpu * FL_params.cuda_state else "cpu")

    original_client_model = safe_model_copy(all_global_client_models[-1]).to(device)
    original_server_model = safe_model_copy(all_global_server_models[-1]).to(device)
    current_client_model = safe_model_copy(original_client_model).to(device)
    current_server_model = safe_model_copy(original_server_model).to(device)
    not_rounds = min(not_rounds, budget)
    fda_post_rounds = min(fda_post_rounds, max(0, budget - not_rounds))

    print(f"[SURE Debug] use_history_alpha={getattr(FL_params, 'use_history_alpha', False)}")
    if getattr(FL_params, 'use_history_alpha', False):
        reference_client_model = getattr(FL_params, 'initial_client_model_for_update_history', None)
        reference_server_model = getattr(FL_params, 'initial_server_model_for_update_history', None)
        if reference_client_model is not None or reference_server_model is not None:
            print("[SURE Debug] Using initial model as reference for accumulated historical parameter updates.")
        else:
            print("[SURE Debug] No reference model found; fallback to current-parameter temporary features.")
        current_client_model, current_server_model, negated_layers = apply_sure_negation_by_mode(
            current_client_model,
            current_server_model,
            FL_params,
            mode=mode,
            reference_client_model=reference_client_model,
            reference_server_model=reference_server_model,
        )
        print(f"SURE negated layer(s): {negated_layers}")
    else:
        current_client_model, current_server_model, negated_layers = apply_not_negation_by_mode(
            current_client_model,
            current_server_model,
            mode=mode
        )
        print(f"Negated first layer(s): {negated_layers}")

    unlearn_global_client_models = [safe_model_copy(current_client_model).cpu()]
    unlearn_global_server_models = [safe_model_copy(current_server_model).cpu()]
    delta_t_epochs = [0]

    initial_val_loss, initial_val_acc = SFL_test(current_client_model, current_server_model, val_loader, FL_params)
    initial_test_loss, initial_test_acc = SFL_test(current_client_model, current_server_model, test_loader, FL_params)
    print(
        f"  Round 0 (after negation) | Val Acc = {initial_val_acc:.2f}% | "
        f"Test Acc = {initial_test_acc:.2f}%"
    )

    active_client_ids = [idx for idx in range(len(client_data_loaders)) if idx != FL_params.forget_client_idx]
    active_loaders = [client_data_loaders[idx] for idx in active_client_ids]
    if getattr(FL_params, 'use_custom_weights', False) and active_loaders:
        try:
            client_weights = calculate_client_weights(
                FL_params,
                active_loaders,
                strategy=getattr(FL_params, 'weight_strategy', 'uniform'),
                is_training_phase='unlearning'
            )
        except Exception as exc:
            print(f"Warning: could not compute NoT fine-tuning weights; using uniform weights: {exc}")
            client_weights = None
    else:
        client_weights = None

    spec = None
    ce_criterion = nn.CrossEntropyLoss()
    base_recovery_lr = float(max(getattr(FL_params, 'local_lr', 0.0), 0.0))
    recovery_lr_multiplier = float(getattr(FL_params, 'not_fedosd_recovery_lr_multiplier', 10.0))
    recovery_lr_multiplier = max(recovery_lr_multiplier, 0.0)
    global_step_size = base_recovery_lr * recovery_lr_multiplier
    projection_strength = float(getattr(FL_params, 'not_fedosd_projection_strength', 0.1))
    projection_strength = min(max(projection_strength, 0.0), 1.0)
    if recovery_mode == 'fedosd_projected':
        spec = build_joint_parameter_spec(current_client_model, current_server_model, mode=recovery_training_mode)
        if not spec:
            print("  Warning: FedOSD projected recovery found no trainable parameters; fallback to fedavg")
            recovery_mode = 'fedavg'
        else:
            print(f"  FedOSD projected recovery base lr: {base_recovery_lr:.6f}")
            print(f"  FedOSD projected recovery lr multiplier: {recovery_lr_multiplier:.3f}")
            print(f"  FedOSD projected recovery step size: {global_step_size:.6f}")
            print(f"  FedOSD projected recovery projection strength: {projection_strength:.3f}")

    _batch_recovery_started(FL_params)
    for round_idx in range(1, not_rounds + 1):
        FL_params.local_lr = unlearning_learning_rate(round_idx, budget, original_local_lr)
        if recovery_mode == 'retain_r':
            current_client_model, current_server_model = _not_mode_aware_dual_R_recovery_round(
                current_client_model,
                current_server_model,
                client_data_loaders,
                active_client_ids,
                client_weights,
                FL_params,
                device,
                retain_R_recovery_update_mode,
            )
            print(
                f"  Dual-R recovery round {round_idx}/{not_rounds} | "
                f"update mode={retain_R_recovery_update_mode}, "
                "frozen side kept in eval mode"
            )
        elif recovery_mode == 'forget_data_avoidance':
            current_client_model, current_server_model = _not_forget_data_avoidance_recovery_round(
                current_client_model,
                current_server_model,
                client_data_loaders,
                active_client_ids,
                client_weights,
                FL_params,
                device,
                retain_R_recovery_update_mode,
            )
            print(
                f"  FDA-R recovery round {round_idx}/{not_rounds} | "
                f"update mode={retain_R_recovery_update_mode}, "
                "forget-client data constrained"
            )
        elif recovery_mode == 'fedosd_projected':
            anchor_vector = flatten_joint_model_difference(
                current_client_model,
                original_client_model,
                current_server_model,
                original_server_model,
                spec,
                device=device,
            )

            projected_joint_grads = []
            for client_loader in active_loaders:
                client_grad, server_grad = compute_split_client_gradients(
                    current_client_model,
                    current_server_model,
                    client_loader,
                    device,
                    criterion=ce_criterion,
                )
                joint_grad = flatten_joint_update(client_grad, server_grad, spec, device=device)
                projected_joint_grads.append(
                    project_gradient_away_from_anchor(
                        joint_grad,
                        anchor_vector,
                        projection_strength=projection_strength,
                    )
                )

            aggregate_grad = aggregate_joint_vectors(projected_joint_grads, weights=client_weights)
            if aggregate_grad is None:
                print(f"  Warning: SURE FedOSD recovery round {round_idx}: aggregate gradient is None, skip update")
            else:
                updated_client_model, updated_server_model = apply_joint_vector_update_to_models(
                    current_client_model,
                    current_server_model,
                    -aggregate_grad,
                    spec,
                    alpha=global_step_size,
                )
                current_client_model = updated_client_model.to(device)
                current_server_model = updated_server_model.to(device)

                anchor_norm = float(torch.norm(anchor_vector).item()) if anchor_vector is not None else 0.0
                aggregate_norm = float(torch.norm(aggregate_grad).item())
                print(
                    f"  FedOSD recovery round {round_idx}/{not_rounds} | "
                    f"||g_bar||={aggregate_norm:.6f} | ||anchor||={anchor_norm:.6f}"
                )
        else:
            local_client_models, local_server_models = sfl_global_train_once_with_mode(
                current_client_model,
                current_server_model,
                client_data_loaders,
                val_loader,
                FL_params,
                mode=mode,
                skip_forget_client=True,
                client_weights=client_weights,
            )

            if local_client_models and mode_unlearns_client(recovery_training_mode):
                current_client_model = sfl_fedavg(local_client_models, client_weights).to(device)
            if local_server_models and mode_unlearns_server(recovery_training_mode):
                current_server_model = sfl_fedavg(local_server_models, client_weights).to(device)

        should_record = (round_idx % eval_interval == 0) or (round_idx == not_rounds)
        if should_record:
            display_client_model = safe_model_copy(current_client_model)
            display_server_model = safe_model_copy(current_server_model)
            val_loss, val_acc = SFL_test(display_client_model, display_server_model, val_loader, FL_params)
            test_loss, test_acc = SFL_test(display_client_model, display_server_model, test_loader, FL_params)

            unlearn_global_client_models.append(display_client_model.cpu())
            unlearn_global_server_models.append(display_server_model.cpu())
            delta_t_epochs.append(round_idx)

            print(
                f"  Round {round_idx}/{not_rounds} | Val Acc = {val_acc:.2f}% | "
                f"Test Acc = {test_acc:.2f}%"
            )

        if hasattr(torch.cuda, 'empty_cache'):
            torch.cuda.empty_cache()

    if recovery_mode == 'forget_data_avoidance' and fda_post_rounds > 0:
        print(
            f"  Starting FDA-R post retain-only recovery: "
            f"{fda_post_rounds} round(s), update mode={retain_R_recovery_update_mode}"
        )
        for post_idx in range(1, fda_post_rounds + 1):
            local_client_models, local_server_models = sfl_global_train_once_with_mode(
                current_client_model,
                current_server_model,
                client_data_loaders,
                val_loader,
                FL_params,
                mode=retain_R_recovery_update_mode,
                skip_forget_client=True,
                client_weights=client_weights,
            )

            if local_client_models:
                current_client_model = sfl_fedavg(local_client_models, client_weights).to(device)
            if local_server_models:
                current_server_model = sfl_fedavg(local_server_models, client_weights).to(device)

            total_round_idx = not_rounds + post_idx
            should_record = (total_round_idx % eval_interval == 0) or (post_idx == fda_post_rounds)
            if should_record:
                display_client_model = safe_model_copy(current_client_model)
                display_server_model = safe_model_copy(current_server_model)
                val_loss, val_acc = SFL_test(display_client_model, display_server_model, val_loader, FL_params)
                test_loss, test_acc = SFL_test(display_client_model, display_server_model, test_loader, FL_params)

                unlearn_global_client_models.append(display_client_model.cpu())
                unlearn_global_server_models.append(display_server_model.cpu())
                delta_t_epochs.append(total_round_idx)

                print(
                    f"  FDA-R post recovery round {post_idx}/{fda_post_rounds} "
                    f"(total {total_round_idx}) | Val Acc = {val_acc:.2f}% | "
                    f"Test Acc = {test_acc:.2f}%"
                )
            else:
                print(
                    f"  FDA-R post recovery round {post_idx}/{fda_post_rounds} "
                    f"(total {total_round_idx}) | retain-only update completed"
                )

            if hasattr(torch.cuda, 'empty_cache'):
                torch.cuda.empty_cache()


    FL_params.if_unlearning = original_if_unlearning
    FL_params.local_epoch = original_local_epoch
    FL_params.local_lr = original_local_lr

    return unlearn_global_client_models, unlearn_global_server_models, delta_t_epochs


def compute_epoch_historical_gradients(global_client_model, global_server_model, client_data_loaders, device):
    """Reconstruct all client gradients at a single historical checkpoint."""
    criterion = nn.CrossEntropyLoss()
    client_grad_history = []
    server_grad_history = []

    for client_loader in client_data_loaders:
        client_grads, server_grads = compute_split_client_gradients(
            global_client_model,
            global_server_model,
            client_loader,
            device,
            criterion=criterion,
        )
        client_grad_history.append(move_update_dict(client_grads, device='cpu'))
        server_grad_history.append(move_update_dict(server_grads, device='cpu'))

        if hasattr(torch.cuda, 'empty_cache'):
            torch.cuda.empty_cache()

    return client_grad_history, server_grad_history


def aggregate_client_gradient_history(gradient_history, weights):
    """Aggregate historical client gradients using the given weights."""
    if not gradient_history:
        return None
    if not weights:
        weights = [1.0 / len(gradient_history)] * len(gradient_history)
    return weighted_sum_update_dicts(gradient_history, normalize_weight_list(weights))


def _get_training_update_history(FL_params):
    """Read the parameter update history recorded during training."""
    return (
        getattr(FL_params, 'training_update_history', None)
        or getattr(FL_params, 'role_history', None)
        or getattr(FL_params, 'update_history', None)
    )


def _get_update_entries_from_history(update_history):
    """Extract aggregated client and server deltas from SFL training history."""
    if not update_history:
        return [], []

    fa_hist = update_history.get('federated_aggregation_server', {})
    ss_hist = update_history.get('split_server', {})
    client_entries = fa_hist.get('aggregated_client_update_history', [])
    server_entries = ss_hist.get('aggregated_server_update_history', [])
    return client_entries or [], server_entries or []


def _max_epoch_from_update_entries(*entry_lists):
    max_epoch = 0
    for entries in entry_lists:
        for idx, entry in enumerate(entries):
            max_epoch = max(max_epoch, int(entry.get('epoch', idx + 1)))
    return max_epoch


def _sum_epoch_updates(update_entries, field_name, start_epoch, end_epoch, device='cpu'):
    """Sum saved deltas for epochs in (start_epoch, end_epoch].
    ;; Each delta is after minus before. Summing them gives the interval
    update without subtracting historical model checkpoints."""
    selected_updates = []
    for idx, entry in enumerate(update_entries):
        epoch = int(entry.get('epoch', idx + 1))
        if start_epoch < epoch <= end_epoch:
            update = entry.get(field_name)
            if update is not None:
                selected_updates.append(move_update_dict(update, device=device))

    if not selected_updates:
        return None

    weights = [1.0] * len(selected_updates)
    return weighted_sum_update_dicts(selected_updates, weights)


def _get_initial_models_for_update_history(all_global_client_models, all_global_server_models, FL_params):
    """Get the initial model pair for replaying parameter updates."""
    init_client = getattr(FL_params, 'initial_client_model_for_update_history', None)
    init_server = getattr(FL_params, 'initial_server_model_for_update_history', None)

    if init_client is None and all_global_client_models:
        init_client = all_global_client_models[0]
    if init_server is None and all_global_server_models:
        init_server = all_global_server_models[0]

    return init_client, init_server


def _has_usable_federaser_update_history(FL_params):
    update_history = _get_training_update_history(FL_params)
    client_entries, server_entries = _get_update_entries_from_history(update_history)
    return bool(update_history and client_entries and server_entries)


def _history_epoch_boundaries(total_epochs, FL_params):
    budget = getattr(FL_params, 'history_unlearn_rounds', None)
    if budget is None:
        budget = getattr(FL_params, 'unlearning_round_budget', 40)
    if int(budget) < 1:
        raise ValueError('history_unlearn_rounds must be positive')
    return np.linspace(
        0, total_epochs, min(int(budget), total_epochs) + 1, dtype=int
    ).tolist()


def sfl_federaser_unlearning_with_mode(all_global_client_models, all_global_server_models,
                             client_data_loaders, val_loader, test_loader, FL_params):
    """Run the FedEraser adaptation from saved parameter deltas when possible.
    ;; Read old_update from update_history and sum across each interval.
    Only fall back to checkpoint differences for older runs without
    the saved update history."""
    if not FL_params.if_unlearning:
        raise ValueError('FL_params.if_unlearning should be True for unlearning')

    forget_client = FL_params.forget_client_idx
    save_interval = max(1, int(getattr(FL_params, 'save_interval', 1)))
    mode = normalize_unlearning_mode(FL_params.unlearning_mode)

    update_history = _get_training_update_history(FL_params)
    client_update_entries, server_update_entries = _get_update_entries_from_history(update_history)
    use_update_history = bool(client_update_entries and server_update_entries)

    init_client_model, init_server_model = _get_initial_models_for_update_history(
        all_global_client_models, all_global_server_models, FL_params
    )

    if use_update_history:
        total_epochs = min(
            _max_epoch_from_update_entries(client_update_entries),
            _max_epoch_from_update_entries(server_update_entries),
        )
    else:
        total_epochs = len(all_global_client_models) - 1

    if total_epochs <= 0:
        raise ValueError(
            'FedEraser needs either training_update_history or saved global model history. '
            'Please keep FL_params.save_unlearning_update_history=True for original training.'
        )

    if init_client_model is None or init_server_model is None:
        raise ValueError(
            'FedEraser with update_history needs initial_client_model_for_update_history and '
            'initial_server_model_for_update_history. They should be saved before SFL_Train starts.'
        )

    print("\n" + "=" * 60)
    print("SFLEraser / FedEraser UNLEARNING")
    print(f"{'=' * 60}")
    print(f"Mode: {mode}")
    print(f"Forget Client: {forget_client}")
    print(f"Historical source: {'parameter update_history' if use_update_history else 'saved model checkpoints (fallback)'}")

    delta_t_epochs = _history_epoch_boundaries(total_epochs, FL_params)
    print(f"Selected Δt epochs: {delta_t_epochs}")

    # Keep unlearning candidates here for validation-based model selection.
    # The Original training stage does not save a model at every epoch.
    unlearn_global_client_models = [safe_model_copy(init_client_model).cpu()]
    unlearn_global_server_models = [safe_model_copy(init_server_model).cpu()]
    output_epochs = [0]

    CONST_local_epoch = copy.deepcopy(FL_params.local_epoch)
    FL_params.local_epoch = max(1, int(FL_params.local_epoch * FL_params.forget_local_epoch_ratio))
    original_if_unlearning = FL_params.if_unlearning
    device = torch.device("cuda" if FL_params.use_gpu * FL_params.cuda_state else "cpu")
    print(f"Using device: {device}")

    # Advance historical reference models on demand to supply the other
    # endpoint in single-side modes. These are not saved training snapshots.
    historical_client_model = safe_model_copy(init_client_model).to(device)
    historical_server_model = safe_model_copy(init_server_model).to(device)

    for idx in range(1, len(delta_t_epochs)):
        epoch = delta_t_epochs[idx]
        prev_epoch = delta_t_epochs[idx - 1]
        print(f"\nProcessing Δt point {idx}/{len(delta_t_epochs) - 1} (Epoch {prev_epoch} -> {epoch})")

        current_client_model = unlearn_global_client_models[-1].to(device)
        current_server_model = unlearn_global_server_models[-1].to(device)
        FL_params.if_unlearning = True

        if use_update_history:
            old_update_client = _sum_epoch_updates(
                client_update_entries, 'aggregated_client_update', prev_epoch, epoch, device=device
            )
            old_update_server = _sum_epoch_updates(
                server_update_entries, 'aggregated_server_update', prev_epoch, epoch, device=device
            )
            if old_update_client is None or old_update_server is None:
                raise ValueError(f'Missing aggregated update history for epoch interval ({prev_epoch}, {epoch}].')

            old_global_client = apply_additive_update_to_model(historical_client_model, old_update_client, alpha=1.0).to(device)
            old_global_server = apply_additive_update_to_model(historical_server_model, old_update_server, alpha=1.0).to(device)
        else:
            old_global_client = all_global_client_models[epoch].to(device)
            old_global_server = all_global_server_models[epoch].to(device)
            prev_global_client = all_global_client_models[prev_epoch].to(device)
            prev_global_server = all_global_server_models[prev_epoch].to(device)
            old_update_client = compute_update_from_aggregated_models(prev_global_client, old_global_client, 'client')
            old_update_server = compute_update_from_aggregated_models(prev_global_server, old_global_server, 'server')

        active_client_indices = [i for i in range(len(client_data_loaders)) if i != forget_client]
        active_loaders = [client_data_loaders[i] for i in active_client_indices]
        if hasattr(FL_params, 'use_custom_weights') and FL_params.use_custom_weights:
            try:
                client_weights = calculate_client_weights(
                    FL_params, active_loaders,
                    strategy=FL_params.weight_strategy,
                    is_training_phase='unlearning'
                )
                print(f"Calibration weights: {[round(w, 3) for w in client_weights]}")
            except Exception as exc:
                print(f"Warning: could not compute calibration weights; using uniform weights: {exc}")
                client_weights = None
        else:
            client_weights = None

        print("  1. Performing calibration training without the forgotten client...")
        strict_fixed = bool(getattr(FL_params, 'batch_strict_fixed_side', False))
        fixed_client = getattr(FL_params, 'final_original_client_model_for_unlearning', old_global_client)
        fixed_server = getattr(FL_params, 'final_original_server_model_for_unlearning', old_global_server)
        if mode == 'client_only':
            if strict_fixed:
                ref_client_models, _ = sfl_global_train_once_with_mode(
                    current_client_model, fixed_server, client_data_loaders, None,
                    FL_params, mode=mode, client_weights=client_weights)
            else:
                ref_client_models, _ = SFL_global_train_once(
                current_client_model, old_global_server,
                client_data_loaders, val_loader, FL_params,
                client_weights=client_weights
            )
            ref_avg_client = sfl_fedavg(ref_client_models, client_weights).to(device) if ref_client_models else safe_model_copy(current_client_model).to(device)
            ref_update = compute_update_between_models(current_client_model, ref_avg_client, 'client')
            new_client_model = apply_correction_with_update(current_client_model, old_update_client, ref_update)
            new_server_model = safe_model_copy(fixed_server if strict_fixed else old_global_server)
        elif mode == 'server_only':
            if strict_fixed:
                _, ref_server_models = sfl_global_train_once_with_mode(
                    fixed_client, current_server_model, client_data_loaders, None,
                    FL_params, mode=mode, client_weights=client_weights)
            else:
                _, ref_server_models = SFL_global_train_once(
                old_global_client, current_server_model,
                client_data_loaders, val_loader, FL_params,
                client_weights=client_weights
            )
            ref_avg_server = sfl_fedavg(ref_server_models, client_weights).to(device) if ref_server_models else safe_model_copy(current_server_model).to(device)
            ref_update = compute_update_between_models(current_server_model, ref_avg_server, 'server')
            new_client_model = safe_model_copy(fixed_client if strict_fixed else old_global_client)
            new_server_model = apply_correction_with_update(current_server_model, old_update_server, ref_update)
        else:
            ref_client_models, ref_server_models = SFL_global_train_once(
                current_client_model, current_server_model,
                client_data_loaders, val_loader, FL_params,
                client_weights=client_weights
            )
            ref_avg_client = sfl_fedavg(ref_client_models, client_weights).to(device) if ref_client_models else safe_model_copy(current_client_model).to(device)
            ref_update_client = compute_update_between_models(current_client_model, ref_avg_client, 'client')
            new_client_model = apply_correction_with_update(current_client_model, old_update_client, ref_update_client)

            ref_avg_server = sfl_fedavg(ref_server_models, client_weights).to(device) if ref_server_models else safe_model_copy(current_server_model).to(device)
            ref_update_server = compute_update_between_models(current_server_model, ref_avg_server, 'server')
            new_server_model = apply_correction_with_update(current_server_model, old_update_server, ref_update_server)

        # Advance both the unlearning candidate and the historical reference.
        unlearn_global_client_models.append(new_client_model.cpu())
        unlearn_global_server_models.append(new_server_model.cpu())
        output_epochs.append(epoch)
        historical_client_model = old_global_client
        historical_server_model = old_global_server

        val_start = time.time()
        val_loss, val_acc = SFL_test(new_client_model, new_server_model, val_loader, FL_params)
        val_time = time.time() - val_start
        test_start = time.time()
        test_loss, test_acc = SFL_test(new_client_model, new_server_model, test_loader, FL_params)
        test_time = time.time() - test_start
        print(f"  Validation Accuracy: {val_acc:.2f}% (time {val_time:.2f}s)")
        print(f"  Test Accuracy: {test_acc:.2f}% (time {test_time:.2f}s)")

        if hasattr(torch.cuda, 'empty_cache'):
            torch.cuda.empty_cache()

    FL_params.local_epoch = CONST_local_epoch
    FL_params.if_unlearning = original_if_unlearning

    print("\n" + "=" * 60)
    print("SFLEraser / FedEraser UNLEARNING COMPLETED")
    print(f"{'=' * 60}")

    return unlearn_global_client_models, unlearn_global_server_models, output_epochs


def sfl_fedrecovery_unlearning_with_mode(all_global_client_models, all_global_server_models,
                                         client_data_loaders, val_loader, test_loader, FL_params,
                                         retrain_global_client_models=None, retrain_global_server_models=None):
    """Apply FedRecovery residuals in reverse training order.
    ;; Compute weighted residuals from the final model, subtract them in
    reverse blocks of save_interval, and evaluate after each block."""
    if not FL_params.if_unlearning:
        raise ValueError('FL_params.if_unlearning should be True for unlearning')

    forget_client = FL_params.forget_client_idx
    mode = normalize_unlearning_mode(FL_params.unlearning_mode)
    total_epochs = len(all_global_client_models) - 1
    save_interval = max(1, int(getattr(FL_params, 'save_interval', 1)))
    residual_scale = float(max(getattr(FL_params, 'fedrecovery_residual_scale', 1.0), 0.0))

    print("\n" + "=" * 60)
    print('FEDRECOVERY UNLEARNING (SEQUENTIAL FROM FINAL MODEL)')
    print(f"{'=' * 60}")
    print(f"Mode: {mode}")
    print(f"Forget Client: {forget_client}")
    print('Strategy: start from the final global model and sequentially subtract weighted historical residuals from the tail')
    print(f"save_interval (subtraction chunk size): {save_interval}")
    print(f"Noise enabled: {getattr(FL_params, 'fedrecovery_enable_noise', False)}")

    original_if_unlearning = FL_params.if_unlearning
    FL_params.if_unlearning = True

    device = torch.device("cuda" if FL_params.use_gpu * FL_params.cuda_state else "cpu")
    full_training_weights = build_training_phase_weights(FL_params, client_data_loaders)
    remaining_training_weights = filter_and_normalize_weights(full_training_weights, forget_client)
    effective_lr = float(max(getattr(FL_params, 'local_lr', 0.0), 0.0)) * float(max(getattr(FL_params, 'local_epoch', 1), 1))

    print(f"Using device: {device}")
    print(f"Effective gradient residual scale (eta): {effective_lr:.6f}")
    print(f"FedRecovery residual scale: {residual_scale:.6f}")
    if full_training_weights:
        print(f"Training weights (all clients): {[round(w, 4) for w in full_training_weights]}")
        print(f"Training weights (without forget client): {[round(w, 4) for w in remaining_training_weights]}")

    # Reconstruct the residuals across the training history.
    # The paper uses a residual of the form eta * (remaining_grad - full_grad).
    # Subtract the weighted residuals from the final model, as in the paper.
    paper_client_residual_history = []
    paper_server_residual_history = []
    update_score_history = []
    historical_lrs = getattr(FL_params, 'historical_learning_rates', None)
    if historical_lrs is not None and len(historical_lrs) != total_epochs:
        raise ValueError('Historical learning-rate count must match Original history')

    for epoch in range(1, total_epochs + 1):
        epoch_effective_lr = (float(historical_lrs[epoch - 1]) * max(int(FL_params.local_epoch), 1)
                              if historical_lrs is not None else effective_lr)
        checkpoint_client = safe_model_copy(all_global_client_models[epoch - 1]).to(device)
        checkpoint_server = safe_model_copy(all_global_server_models[epoch - 1]).to(device)

        client_grad_history, server_grad_history = compute_epoch_historical_gradients(
            checkpoint_client,
            checkpoint_server,
            client_data_loaders,
            device,
        )

        full_client_grad = aggregate_client_gradient_history(client_grad_history, full_training_weights)
        full_server_grad = aggregate_client_gradient_history(server_grad_history, full_training_weights)

        remaining_client_history = [grad for idx, grad in enumerate(client_grad_history) if idx != forget_client]
        remaining_server_history = [grad for idx, grad in enumerate(server_grad_history) if idx != forget_client]
        remaining_client_grad = aggregate_client_gradient_history(remaining_client_history, remaining_training_weights)
        remaining_server_grad = aggregate_client_gradient_history(remaining_server_history, remaining_training_weights)

        paper_client_residual = None
        paper_server_residual = None

        if mode_unlearns_client(mode) and full_client_grad is not None and remaining_client_grad is not None:
            # Use remaining minus full gradient; the model update subtracts this residual.
            paper_client_residual = scale_update_dict(
                subtract_update_dicts(remaining_client_grad, full_client_grad),
                epoch_effective_lr
            )
            paper_client_residual = move_update_dict(paper_client_residual, device='cpu')

        if mode_unlearns_server(mode) and full_server_grad is not None and remaining_server_grad is not None:
            paper_server_residual = scale_update_dict(
                subtract_update_dicts(remaining_server_grad, full_server_grad),
                epoch_effective_lr
            )
            paper_server_residual = move_update_dict(paper_server_residual, device='cpu')

        paper_client_residual_history.append(paper_client_residual)
        paper_server_residual_history.append(paper_server_residual)
        update_score_history.append(joint_update_score(full_client_grad, full_server_grad, mode))

        if hasattr(torch.cuda, 'empty_cache'):
            torch.cuda.empty_cache()

    score_sum = float(sum(update_score_history))
    if score_sum <= 0.0:
        residual_weights = [1.0 / len(update_score_history)] * len(update_score_history)
    else:
        residual_weights = [score / score_sum for score in update_score_history]

    # Weighted epoch residual p_i * delta_i.
    weighted_client_terms = []
    weighted_server_terms = []
    for idx in range(total_epochs):
        weight = residual_weights[idx]
        weighted_client_terms.append(
            scale_update_dict(paper_client_residual_history[idx], weight)
            if paper_client_residual_history[idx] is not None else None
        )
        weighted_server_terms.append(
            scale_update_dict(paper_server_residual_history[idx], weight)
            if paper_server_residual_history[idx] is not None else None
        )

    # Subtract residuals from the final model in reverse blocks of save_interval.
    # Example: with 20 epochs and interval 2, process [19,20], [17,18], ..., [1,2].
    chunk_ranges = []
    boundaries = _history_epoch_boundaries(total_epochs, FL_params)
    chunk_ranges = list(reversed([
        (a + 1, b) for a, b in zip(boundaries, boundaries[1:])
    ]))

    print(f"Sequential subtraction chunks (from tail to head): {chunk_ranges}")

    current_client_model = safe_model_copy(all_global_client_models[-1]).to(device)
    current_server_model = safe_model_copy(all_global_server_models[-1]).to(device)

    unlearn_global_client_models = []
    unlearn_global_server_models = []
    delta_t_epochs = []

    cumulative_client_terms = []
    cumulative_server_terms = []

    def _sum_terms(term_list):
        valid_terms = [term for term in term_list if term is not None]
        if not valid_terms:
            return None
        return weighted_sum_update_dicts(valid_terms, [1.0] * len(valid_terms))

    for step_idx, (start_epoch, end_epoch) in enumerate(chunk_ranges, 1):
        chunk_client_residual = _sum_terms(weighted_client_terms[start_epoch - 1:end_epoch])
        chunk_server_residual = _sum_terms(weighted_server_terms[start_epoch - 1:end_epoch])

        cumulative_client_terms.extend(weighted_client_terms[start_epoch - 1:end_epoch])
        cumulative_server_terms.extend(weighted_server_terms[start_epoch - 1:end_epoch])
        cumulative_client_residual = _sum_terms(cumulative_client_terms)
        cumulative_server_residual = _sum_terms(cumulative_server_terms)

        chunk_client_applied = scale_update_dict(chunk_client_residual, residual_scale) if chunk_client_residual is not None else None
        chunk_server_applied = scale_update_dict(chunk_server_residual, residual_scale) if chunk_server_residual is not None else None
        cumulative_client_applied = scale_update_dict(cumulative_client_residual, residual_scale) if cumulative_client_residual is not None else None
        cumulative_server_applied = scale_update_dict(cumulative_server_residual, residual_scale) if cumulative_server_residual is not None else None

        if mode_unlearns_client(mode) and chunk_client_applied is not None:
            current_client_model = apply_additive_update_to_model(
                current_client_model,
                chunk_client_applied,
                alpha=-1.0
            )

        if mode_unlearns_server(mode) and chunk_server_applied is not None:
            current_server_model = apply_additive_update_to_model(
                current_server_model,
                chunk_server_applied,
                alpha=-1.0
            )

        display_client_model = safe_model_copy(current_client_model)
        display_server_model = safe_model_copy(current_server_model)
        display_sigma = 0.0

        if getattr(FL_params, 'fedrecovery_enable_noise', False):
            display_client_model, display_server_model, display_sigma = maybe_add_fedrecovery_noise(
                display_client_model,
                display_server_model,
                cumulative_client_applied,
                cumulative_server_applied,
                FL_params,
            )

        val_loss, val_acc = SFL_test(display_client_model, display_server_model, val_loader, FL_params)
        test_loss, test_acc = SFL_test(display_client_model, display_server_model, test_loader, FL_params)

        chunk_residual_norm = float(np.sqrt(joint_update_score(
            chunk_client_applied, chunk_server_applied, mode
        )))
        cumulative_residual_norm = float(np.sqrt(joint_update_score(
            cumulative_client_applied, cumulative_server_applied, mode
        )))
        distance_to_final_original = joint_model_distance(
            display_client_model, all_global_client_models[-1].to(device),
            display_server_model, all_global_server_models[-1].to(device),
            mode=mode
        )

        delta_t_epochs.append(end_epoch)
        unlearn_global_client_models.append(display_client_model.cpu())
        unlearn_global_server_models.append(display_server_model.cpu())

        print(
            f"  Step {step_idx}/{len(chunk_ranges)} | subtract epochs [{start_epoch}, {end_epoch}] | "
            f"Val Acc = {val_acc:.2f}% | Test Acc = {test_acc:.2f}% | "
            f"Chunk residual norm = {chunk_residual_norm:.6f} | "
            f"Cumulative residual norm = {cumulative_residual_norm:.6f} | "
            f"Residual scale = {residual_scale:.6f} | "
            f"Dist->FinalOriginal = {distance_to_final_original:.6f} | "
            f"Noise std = {display_sigma:.6f}"
        )

        if hasattr(torch.cuda, 'empty_cache'):
            torch.cuda.empty_cache()

    FL_params.if_unlearning = original_if_unlearning
    return unlearn_global_client_models, unlearn_global_server_models, delta_t_epochs




class UnlearningCrossEntropyLoss(nn.Module):
    """Uniform cross-entropy loss used by FedOSD."""

    def __init__(self, divisor=2.0, eps=1e-12):
        super().__init__()
        self.divisor = float(divisor)
        self.eps = float(eps)

    def forward(self, logits, targets):
        if logits.ndim < 2:
            raise ValueError('UCE expects classification logits with shape [batch, num_classes]')
        probs = torch.softmax(logits, dim=1)
        target_probs = probs.gather(1, targets.view(-1, 1)).clamp(min=0.0, max=1.0)
        safe_term = torch.clamp(1.0 - target_probs / self.divisor, min=self.eps)
        return (-torch.log(safe_term)).mean()


def build_joint_parameter_spec(client_model, server_model, mode='joint'):
    """Describe the flattened endpoint parameters for FedOSD."""
    spec = []
    if mode in ['client_only', 'joint']:
        for name, param in client_model.named_parameters():
            if param.requires_grad and param.dtype in _FLOAT_DTYPES:
                spec.append({
                    'part': 'client',
                    'name': name,
                    'shape': tuple(param.shape),
                    'numel': int(param.numel()),
                    'dtype': param.dtype,
                })
    if mode in ['server_only', 'joint']:
        for name, param in server_model.named_parameters():
            if param.requires_grad and param.dtype in _FLOAT_DTYPES:
                spec.append({
                    'part': 'server',
                    'name': name,
                    'shape': tuple(param.shape),
                    'numel': int(param.numel()),
                    'dtype': param.dtype,
                })
    return spec


def flatten_joint_update(client_update, server_update, spec, device):
    """Concatenate client and server deltas into a single projection vector."""
    pieces = []
    for item in spec:
        source = client_update if item['part'] == 'client' else server_update
        tensor = None if source is None else source.get(item['name'])
        if tensor is None:
            pieces.append(torch.zeros(item['numel'], device=device, dtype=torch.float32))
        else:
            pieces.append(tensor.detach().to(device=device, dtype=torch.float32).reshape(-1))
    if not pieces:
        return torch.zeros(0, device=device, dtype=torch.float32)
    return torch.cat(pieces, dim=0)


def unflatten_joint_vector(flat_vector, spec, device='cpu'):
    """Split the combined vector back into endpoint update dictionaries."""
    client_update = {}
    server_update = {}
    offset = 0
    for item in spec:
        numel = item['numel']
        chunk = flat_vector[offset:offset + numel].reshape(item['shape'])
        target_dtype = item['dtype'] if item['dtype'] in _FLOAT_DTYPES else torch.float32
        if item['part'] == 'client':
            client_update[item['name']] = chunk.detach().to(device=device, dtype=target_dtype).clone()
        else:
            server_update[item['name']] = chunk.detach().to(device=device, dtype=target_dtype).clone()
        offset += numel
    return (client_update if client_update else None,
            server_update if server_update else None)


def flatten_joint_model_difference(current_client_model, reference_client_model,
                                   current_server_model, reference_server_model,
                                   spec, device):
    """Compute the combined displacement from the reference model (usually Original)."""
    current_client_state = None if current_client_model is None else current_client_model.state_dict()
    ref_client_state = None if reference_client_model is None else reference_client_model.state_dict()
    current_server_state = None if current_server_model is None else current_server_model.state_dict()
    ref_server_state = None if reference_server_model is None else reference_server_model.state_dict()

    pieces = []
    for item in spec:
        if item['part'] == 'client':
            current_tensor = current_client_state[item['name']]
            ref_tensor = ref_client_state[item['name']]
        else:
            current_tensor = current_server_state[item['name']]
            ref_tensor = ref_server_state[item['name']]
        diff = current_tensor.detach().to(device=device, dtype=torch.float32) - \
               ref_tensor.detach().to(device=device, dtype=torch.float32)
        pieces.append(diff.reshape(-1))
    if not pieces:
        return torch.zeros(0, device=device, dtype=torch.float32)
    return torch.cat(pieces, dim=0)


def compute_fedosd_direction(target_grad, retained_grads, eps=1e-12):
    """Find the direction closest to -g_u in the orthogonal complement of retained gradients."""
    if target_grad is None or target_grad.numel() == 0:
        return None

    target_grad = target_grad.detach().to(dtype=torch.float32)
    target_norm = torch.norm(target_grad)
    if target_norm <= eps:
        return -target_grad

    valid_retained = []
    for grad in retained_grads or []:
        if grad is None or grad.numel() == 0:
            continue
        grad = grad.detach().to(device=target_grad.device, dtype=torch.float32)
        if torch.norm(grad) > eps:
            valid_retained.append(grad)

    if not valid_retained:
        return -target_grad

    G = torch.stack(valid_retained, dim=0)
    GGt = G @ G.t()
    try:
        pinv = torch.linalg.pinv(GGt)
    except RuntimeError:
        pinv = torch.pinverse(GGt)
    projection_on_row_space = G.t() @ (pinv @ (G @ target_grad))
    null_component = -target_grad + projection_on_row_space
    null_norm = torch.norm(null_component)

    if null_norm <= eps:
        return -target_grad

    return null_component / null_norm * target_norm




class FUGASForgettingLoss(nn.Module):
    """Bounded forgetting loss for FUGAS."""

    def __init__(self, tau=1.0):
        super().__init__()
        self.tau = float(max(tau, 1e-8))

    def forward(self, logits, reference_logits):
        if logits.ndim < 2:
            raise ValueError('FUGAS forgetting loss expects logits with shape [batch, num_classes]')
        if logits.shape != reference_logits.shape:
            raise ValueError('Current logits and reference logits must share the same shape')
        similarity = torch.sum(logits * reference_logits.detach(), dim=1)
        return F.softplus(similarity / self.tau).mean()


def compute_fugas_forgetting_gradients(current_client_model, current_server_model,
                                      reference_client_model, reference_server_model,
                                      client_loader, device, tau=1.0):
    """Capture reference outputs at the start of the round and compute the FUGAS forgetting gradient."""
    criterion = FUGASForgettingLoss(tau=tau)

    old_current_client_mode = current_client_model.training
    old_current_server_mode = current_server_model.training
    old_ref_client_mode = reference_client_model.training
    old_ref_server_mode = reference_server_model.training

    current_client_model.eval()
    current_server_model.eval()
    reference_client_model.eval()
    reference_server_model.eval()

    current_client_model.to(device)
    current_server_model.to(device)
    reference_client_model.to(device)
    reference_server_model.to(device)

    client_grad_sums = _initialize_grad_accumulator(current_client_model)
    server_grad_sums = _initialize_grad_accumulator(current_server_model)
    total_samples = 0

    for batch in client_loader:
        inputs, targets = _extract_inputs_targets(batch, device)
        batch_size = int(targets.shape[0]) if hasattr(targets, 'shape') and len(targets.shape) > 0 else 1

        _zero_model_grads(current_client_model)
        _zero_model_grads(current_server_model)
        _zero_model_grads(reference_client_model)
        _zero_model_grads(reference_server_model)

        with torch.no_grad():
            ref_smashed = reference_client_model(inputs)
            ref_outputs = _forward_server_model(reference_server_model, ref_smashed)
            ref_logits = _extract_logits(ref_outputs).detach()

        smashed = current_client_model(inputs)
        outputs = _forward_server_model(current_server_model, smashed)
        logits = _extract_logits(outputs)
        loss = criterion(logits, ref_logits)
        loss.backward()

        for name, param in current_client_model.named_parameters():
            if name in client_grad_sums and param.grad is not None:
                client_grad_sums[name] += param.grad.detach() * batch_size

        for name, param in current_server_model.named_parameters():
            if name in server_grad_sums and param.grad is not None:
                server_grad_sums[name] += param.grad.detach() * batch_size

        total_samples += batch_size

    _zero_model_grads(current_client_model)
    _zero_model_grads(current_server_model)
    _zero_model_grads(reference_client_model)
    _zero_model_grads(reference_server_model)

    if old_current_client_mode:
        current_client_model.train()
    if old_current_server_mode:
        current_server_model.train()
    if old_ref_client_mode:
        reference_client_model.train()
    if old_ref_server_mode:
        reference_server_model.train()

    avg_client_grads = _finalize_average_gradients(client_grad_sums, total_samples)
    avg_server_grads = _finalize_average_gradients(server_grad_sums, total_samples)
    return avg_client_grads, avg_server_grads


def project_gradient_to_compatibility_subspace(target_grad, retained_grads,
                                               max_passes=3, eps=1e-12, tol=1e-8):
    """Approximate the FUGAS compatibility projection.
    ;; Project iteratively onto half-spaces with nonnegative inner product
    against each retained gradient instead of using an exact QP solver."""
    if target_grad is None or target_grad.numel() == 0:
        return None

    projected = target_grad.detach().to(dtype=torch.float32)
    valid_retained = []
    for grad in retained_grads or []:
        if grad is None or grad.numel() == 0:
            continue
        grad = grad.detach().to(device=projected.device, dtype=torch.float32)
        grad_norm = torch.norm(grad)
        if grad_norm > eps:
            valid_retained.append(grad)

    if not valid_retained:
        return projected

    for _ in range(max(1, int(max_passes))):
        max_violation = 0.0
        for retained in valid_retained:
            dot_value = torch.dot(projected, retained)
            if dot_value < 0:
                denom = torch.dot(retained, retained).clamp_min(eps)
                projected = projected - (dot_value / denom) * retained
                max_violation = max(max_violation, float((-dot_value).item()))
        if max_violation <= tol:
            break

    return projected


def sfl_fugas_unlearning_with_mode(all_global_client_models, all_global_server_models,
                                   client_data_loaders, val_loader, test_loader, FL_params,
                                   retrain_global_client_models=None, retrain_global_server_models=None):
    """Adapt FUGAS to SFL with endpoint-constrained updates.
    ;; Concatenate endpoint gradients, evaluate bounded forgetting against the
    round-start reference, and project to avoid conflict with retained gradients.
    Support client_only, server_only, and joint."""
    if not FL_params.if_unlearning:
        raise ValueError('FL_params.if_unlearning should be True for unlearning')

    mode = getattr(FL_params, 'unlearning_mode', 'joint')
    forget_client = int(getattr(FL_params, 'forget_client_idx', 0))
    forget_loader, retained_loaders, target_scope = _resolve_forget_and_retained_loaders(
        client_data_loaders, FL_params
    )
    total_epochs = max(len(all_global_client_models) - 1, 1)
    budget = int(getattr(FL_params, 'unlearning_round_budget', 40))
    unlearn_rounds = int(max(getattr(FL_params, 'fugas_unlearn_rounds', 40), 1))
    tau = float(max(getattr(FL_params, 'fugas_tau', 1.0), 1e-8))
    step_size = float(max(getattr(FL_params, 'fugas_step_size', 1e-4), 0.0))
    posttrain_rounds = int(max(getattr(FL_params, 'fugas_posttrain_rounds', 0), 0))
    projection_passes = int(max(getattr(FL_params, 'fugas_projection_passes', 3), 1))
    eval_interval = max(1, int(getattr(FL_params, 'save_interval', 1)))

    print('\n' + '=' * 60)
    print('FUGAS UNLEARNING (SFL ADAPTATION)')
    print('=' * 60)
    print(f'Mode: {mode}')
    target_description = (f'client {forget_client}' if target_scope == 'client'
                          else f'class {getattr(FL_params, "forget_class", 0)} data')
    print(f'Forget target: {target_description}')
    print(f'Unlearning rounds: {unlearn_rounds}')
    print(f'Post-training rounds: {posttrain_rounds}')
    print(f'Tau: {tau:.6f}')
    print(f'Step size: {step_size:.6f}')
    print(f'Projection passes: {projection_passes}')

    device = torch.device('cuda' if FL_params.use_gpu * FL_params.cuda_state else 'cpu')
    original_if_unlearning = FL_params.if_unlearning
    FL_params.if_unlearning = True

    current_client_model = safe_model_copy(all_global_client_models[-1]).to(device)
    current_server_model = safe_model_copy(all_global_server_models[-1]).to(device)
    original_client_model = safe_model_copy(current_client_model).to(device)
    original_server_model = safe_model_copy(current_server_model).to(device)
    unlearn_rounds = min(unlearn_rounds, budget)
    posttrain_rounds = min(
        posttrain_rounds, max(0, budget - unlearn_rounds)
    )

    spec = build_joint_parameter_spec(current_client_model, current_server_model, mode=mode)
    if not spec:
        print('Warning: FUGAS found no writable parameters; returning the Original model.')
        return [safe_model_copy(current_client_model).cpu()], [safe_model_copy(current_server_model).cpu()], [0]

    ce_criterion = nn.CrossEntropyLoss()
    unlearn_global_client_models = []
    unlearn_global_server_models = []
    delta_t_epochs = []

    def _record_model(step_id, stage_name):
        display_client_model = safe_model_copy(current_client_model)
        display_server_model = safe_model_copy(current_server_model)
        val_loss, val_acc = SFL_test(display_client_model, display_server_model, val_loader, FL_params)
        test_loss, test_acc = SFL_test(display_client_model, display_server_model, test_loader, FL_params)
        unlearn_global_client_models.append(display_client_model.cpu())
        unlearn_global_server_models.append(display_server_model.cpu())
        delta_t_epochs.append(int(step_id))
        print(f'  [{stage_name}] step {step_id} | Val Acc = {val_acc:.2f}% | Test Acc = {test_acc:.2f}%')
        return val_acc

    for round_idx in range(1, unlearn_rounds + 1):
        effective_step_size = unlearning_learning_rate(round_idx, budget, step_size)
        reference_client_model = safe_model_copy(current_client_model).to(device)
        reference_server_model = safe_model_copy(current_server_model).to(device)

        forget_joint_grad = None
        retained_joint_grads = []
        compatibility_after = []

        client_grad, server_grad = compute_fugas_forgetting_gradients(
            current_client_model,
            current_server_model,
            reference_client_model,
            reference_server_model,
            forget_loader,
            device,
            tau=tau,
        )
        forget_joint_grad = flatten_joint_update(
            client_grad, server_grad, spec, device=device
        )
        for retained_loader in retained_loaders:
            client_grad, server_grad = compute_split_client_gradients(
                current_client_model,
                current_server_model,
                retained_loader,
                device,
                criterion=ce_criterion,
            )
            retained_joint_grads.append(
                flatten_joint_update(client_grad, server_grad, spec, device=device)
            )

        if forget_joint_grad is None:
            print(f'  ⚠️ FUGAS round {round_idx}: forget_joint_grad is None, skip update')
            continue

        projected_grad = project_gradient_to_compatibility_subspace(
            forget_joint_grad,
            retained_joint_grads,
            max_passes=projection_passes,
        )
        if projected_grad is None:
            print(f'  ⚠️ FUGAS round {round_idx}: projected_grad is None, skip update')
            continue

        conflict_before = 0
        conflict_after = 0
        for retained_grad in retained_joint_grads:
            if retained_grad is None:
                continue
            dot_before = float(torch.dot(forget_joint_grad, retained_grad).item()) if forget_joint_grad is not None else 0.0
            dot_after = float(torch.dot(projected_grad, retained_grad).item())
            if dot_before < 0:
                conflict_before += 1
            if dot_after < 0:
                conflict_after += 1
            compatibility_after.append(dot_after)

        updated_client_model, updated_server_model = apply_joint_vector_update_to_models(
            current_client_model,
            current_server_model,
            projected_grad,
            spec,
            alpha=-effective_step_size,
        )
        current_client_model = updated_client_model.to(device)
        current_server_model = updated_server_model.to(device)

        grad_norm = float(torch.norm(projected_grad).item())
        forget_norm = float(torch.norm(forget_joint_grad).item()) if forget_joint_grad is not None else 0.0
        avg_after = float(np.mean(compatibility_after)) if compatibility_after else 0.0
        print(
            f'  [unlearn] round {round_idx}/{unlearn_rounds} | '
            f'||g_u||={forget_norm:.6f} | ||g_proj||={grad_norm:.6f} | '
            f'conflicts before={conflict_before} after={conflict_after} | '
            f'avg dot after={avg_after:.6f}'
        )

        if (round_idx % eval_interval == 0) or (round_idx == unlearn_rounds):
            _record_model(round_idx, 'unlearn')

        if hasattr(torch.cuda, 'empty_cache'):
            torch.cuda.empty_cache()

    # Optional retained-client fine-tuning, disabled by default.
    active_loaders = retained_loaders
    if posttrain_rounds > 0 and active_loaders:
        _batch_recovery_started(FL_params)
        if getattr(FL_params, 'use_custom_weights', False):
            try:
                posttrain_weights = calculate_client_weights(
                    FL_params,
                    active_loaders,
                    strategy=getattr(FL_params, 'weight_strategy', 'uniform'),
                    is_training_phase='unlearning'
                )
                posttrain_weights = normalize_weight_list(posttrain_weights)
            except Exception as exc:
                print(f'Warning: could not compute FUGAS fine-tuning weights; using uniform weights: {exc}')
                posttrain_weights = None
        else:
            posttrain_weights = None

        for post_idx in range(1, posttrain_rounds + 1):
            step_id = unlearn_rounds + post_idx
            effective_step_size = unlearning_learning_rate(step_id, budget, step_size)
            anchor_vector = flatten_joint_model_difference(
                current_client_model,
                original_client_model,
                current_server_model,
                original_server_model,
                spec,
                device=device,
            )
            projected_joint_grads = []
            for client_loader in active_loaders:
                client_grad, server_grad = compute_split_client_gradients(
                    current_client_model,
                    current_server_model,
                    client_loader,
                    device,
                    criterion=ce_criterion,
                )
                joint_grad = flatten_joint_update(client_grad, server_grad, spec, device=device)
                projected_joint_grads.append(project_gradient_away_from_anchor(joint_grad, anchor_vector))

            aggregate_grad = aggregate_joint_vectors(projected_joint_grads, weights=posttrain_weights)
            if aggregate_grad is None:
                continue

            updated_client_model, updated_server_model = apply_joint_vector_update_to_models(
                current_client_model,
                current_server_model,
                aggregate_grad,
                spec,
                alpha=-effective_step_size,
            )
            current_client_model = updated_client_model.to(device)
            current_server_model = updated_server_model.to(device)

            print(f'  [post-train] round {post_idx}/{posttrain_rounds}')
            if (post_idx % eval_interval == 0) or (post_idx == posttrain_rounds):
                _record_model(step_id, 'post-train')

            if hasattr(torch.cuda, 'empty_cache'):
                torch.cuda.empty_cache()

    FL_params.if_unlearning = original_if_unlearning
    return unlearn_global_client_models, unlearn_global_server_models, delta_t_epochs


def project_gradient_away_from_anchor(grad_vector, anchor_vector, eps=1e-12, projection_strength=1.0):
    """Project and rescale gradients during FedOSD fine-tuning."""
    if grad_vector is None or grad_vector.numel() == 0:
        return grad_vector
    if anchor_vector is None or anchor_vector.numel() == 0:
        return grad_vector

    projection_strength = min(max(float(projection_strength), 0.0), 1.0)
    if projection_strength <= 0.0:
        return grad_vector

    grad_vector = grad_vector.detach().to(dtype=torch.float32)
    anchor_vector = anchor_vector.detach().to(device=grad_vector.device, dtype=torch.float32)

    anchor_norm_sq = torch.dot(anchor_vector, anchor_vector)
    if anchor_norm_sq <= eps:
        return grad_vector

    dot_value = torch.dot(grad_vector, anchor_vector)
    if dot_value <= 0:
        return grad_vector

    projected = grad_vector - (dot_value / anchor_norm_sq) * anchor_vector
    projected_norm = torch.norm(projected)
    grad_norm = torch.norm(grad_vector)

    if projected_norm > eps and grad_norm > eps:
        projected = projected / projected_norm * grad_norm
    if projection_strength >= 1.0:
        return projected

    blended = grad_vector + projection_strength * (projected - grad_vector)
    blended_norm = torch.norm(blended)
    if blended_norm > eps and grad_norm > eps:
        blended = blended / blended_norm * grad_norm
    return blended


def aggregate_joint_vectors(joint_vectors, weights=None):
    """Compute a weighted average of flattened update vectors."""
    valid_vectors = [vec for vec in joint_vectors if vec is not None]
    if not valid_vectors:
        return None

    if weights is None or len(weights) != len(joint_vectors):
        norm_weights = [1.0 / len(valid_vectors)] * len(valid_vectors)
        valid_weights = norm_weights
    else:
        valid_weights = [float(w) for vec, w in zip(joint_vectors, weights) if vec is not None]
        valid_weights = normalize_weight_list(valid_weights)

    aggregated = torch.zeros_like(valid_vectors[0], dtype=torch.float32)
    for vec, weight in zip(valid_vectors, valid_weights):
        aggregated += vec.detach().to(device=aggregated.device, dtype=torch.float32) * float(weight)
    return aggregated


def apply_joint_vector_update_to_models(client_model, server_model, joint_vector, spec, alpha=1.0):
    """Apply the flattened update to the two split endpoints."""
    if joint_vector is None:
        return safe_model_copy(client_model), safe_model_copy(server_model)

    client_update, server_update = unflatten_joint_vector(joint_vector, spec, device='cpu')

    new_client_model = safe_model_copy(client_model)
    new_server_model = safe_model_copy(server_model)

    if client_update:
        new_client_model = apply_additive_update_to_model(new_client_model, client_update, alpha=float(alpha))
    if server_update:
        new_server_model = apply_additive_update_to_model(new_server_model, server_update, alpha=float(alpha))

    return new_client_model, new_server_model


def sfl_fedosd_unlearning_with_mode(all_global_client_models, all_global_server_models,
                                    client_data_loaders, val_loader, test_loader, FL_params,
                                    retrain_global_client_models=None, retrain_global_server_models=None):
    """Adapt FedOSD to SFL with endpoint-constrained updates.
    ;; Concatenate endpoint gradients for orthogonal steepest descent. Use
    a projection away from Original during retained-data training to
    limit reversion. Support client_only, server_only, and joint."""
    if not FL_params.if_unlearning:
        raise ValueError('FL_params.if_unlearning should be True for unlearning')

    mode = getattr(FL_params, 'unlearning_mode', 'joint')
    forget_client = int(getattr(FL_params, 'forget_client_idx', 0))
    forget_loader, retained_loaders, target_scope = _resolve_forget_and_retained_loaders(
        client_data_loaders, FL_params
    )
    total_epochs = max(len(all_global_client_models) - 1, 1)
    budget = int(getattr(FL_params, 'unlearning_round_budget', 40))
    unlearn_rounds = getattr(FL_params, 'fedosd_unlearn_rounds', None)
    posttrain_rounds = getattr(FL_params, 'fedosd_posttrain_rounds', None)
    uce_divisor = float(max(getattr(FL_params, 'fedosd_uce_divisor', 2.0), 1e-6))
    eval_interval = max(1, int(getattr(FL_params, 'save_interval', 1)))
    global_step_size = float(max(getattr(FL_params, 'local_lr', 0.0), 0.0))

    if unlearn_rounds is None:
        unlearn_rounds = 20
    if posttrain_rounds is None:
        posttrain_rounds = 20
    unlearn_rounds = max(1, int(unlearn_rounds))
    posttrain_rounds = max(0, int(posttrain_rounds))

    print('\n' + '=' * 60)
    print('FEDOSD UNLEARNING (SFL ADAPTATION)')
    print(f"{'=' * 60}")
    print(f'Mode: {mode}')
    target_description = (f'client {forget_client}' if target_scope == 'client'
                          else f'class {getattr(FL_params, "forget_class", 0)} data')
    print(f'Forget target: {target_description}')
    print(f'Unlearning rounds: {unlearn_rounds}')
    print(f'Post-training rounds: {posttrain_rounds}')
    print(f'Evaluation interval: {eval_interval}')
    print(f'Global step size: {global_step_size:.6f}')
    print(f'UCE divisor: {uce_divisor:.6f}')

    device = torch.device('cuda' if FL_params.use_gpu * FL_params.cuda_state else 'cpu')
    original_if_unlearning = FL_params.if_unlearning
    FL_params.if_unlearning = True

    original_client_model = safe_model_copy(all_global_client_models[-1]).to(device)
    original_server_model = safe_model_copy(all_global_server_models[-1]).to(device)
    current_client_model = safe_model_copy(original_client_model).to(device)
    current_server_model = safe_model_copy(original_server_model).to(device)
    unlearn_rounds = min(unlearn_rounds, budget)
    posttrain_rounds = min(
        posttrain_rounds, max(0, budget - unlearn_rounds)
    )

    spec = build_joint_parameter_spec(current_client_model, current_server_model, mode=mode)
    if not spec:
        print('Warning: FedOSD found no writable parameters; returning the Original model.')
        return [safe_model_copy(current_client_model).cpu()], [safe_model_copy(current_server_model).cpu()], [0]

    uce_criterion = UnlearningCrossEntropyLoss(divisor=uce_divisor)
    ce_criterion = nn.CrossEntropyLoss()

    unlearn_global_client_models = []
    unlearn_global_server_models = []
    delta_t_epochs = []

    def _record_model(step_id, stage_name):
        display_client_model = safe_model_copy(current_client_model)
        display_server_model = safe_model_copy(current_server_model)
        val_loss, val_acc = SFL_test(display_client_model, display_server_model, val_loader, FL_params)
        test_loss, test_acc = SFL_test(display_client_model, display_server_model, test_loader, FL_params)
        unlearn_global_client_models.append(display_client_model.cpu())
        unlearn_global_server_models.append(display_server_model.cpu())
        delta_t_epochs.append(int(step_id))
        print(f'  [{stage_name}] step {step_id} | Val Acc = {val_acc:.2f}% | Test Acc = {test_acc:.2f}%')
        return val_acc

    # Stage 1: UCE and orthogonal steepest descent.
    for round_idx in range(1, unlearn_rounds + 1):
        effective_step_size = unlearning_learning_rate(round_idx, budget, global_step_size)
        forget_joint_grad = None
        retained_joint_grads = []

        client_grad, server_grad = compute_split_client_gradients(
            current_client_model,
            current_server_model,
            forget_loader,
            device,
            criterion=uce_criterion,
        )
        forget_joint_grad = flatten_joint_update(
            client_grad, server_grad, spec, device=device
        )
        for retained_loader in retained_loaders:
            client_grad, server_grad = compute_split_client_gradients(
                current_client_model,
                current_server_model,
                retained_loader,
                device,
                criterion=ce_criterion,
            )
            retained_joint_grads.append(
                flatten_joint_update(client_grad, server_grad, spec, device=device)
            )

        direction = compute_fedosd_direction(forget_joint_grad, retained_joint_grads)
        if direction is None:
            print(f'  ⚠️ FedOSD round {round_idx}: direction is None, skip update')
            continue

        conflict_count = 0
        for retained_grad in retained_joint_grads:
            if retained_grad is not None and torch.dot(retained_grad, direction).item() < 0:
                conflict_count += 1

        updated_client_model, updated_server_model = apply_joint_vector_update_to_models(
            current_client_model,
            current_server_model,
            direction,
            spec,
            alpha=effective_step_size,
        )
        current_client_model = updated_client_model.to(device)
        current_server_model = updated_server_model.to(device)

        direction_norm = float(torch.norm(direction).item())
        forget_norm = float(torch.norm(forget_joint_grad).item()) if forget_joint_grad is not None else 0.0
        print(
            f'  [unlearn] round {round_idx}/{unlearn_rounds} | '
            f'||d||={direction_norm:.6f} | ||g_u||={forget_norm:.6f} | conflicts={conflict_count}'
        )

        if (round_idx % eval_interval == 0) or (round_idx == unlearn_rounds):
            _record_model(round_idx, 'unlearn')

        if hasattr(torch.cuda, 'empty_cache'):
            torch.cuda.empty_cache()

    # Stage 2: retained-client fine-tuning with a projection away from Original.
    active_loaders = retained_loaders
    if getattr(FL_params, 'use_custom_weights', False) and active_loaders:
        try:
            posttrain_weights = calculate_client_weights(
                FL_params,
                active_loaders,
                strategy=getattr(FL_params, 'weight_strategy', 'uniform'),
                is_training_phase='unlearning'
            )
            posttrain_weights = normalize_weight_list(posttrain_weights)
        except Exception as exc:
            print(f'Warning: could not compute FedOSD fine-tuning weights; using uniform weights: {exc}')
            posttrain_weights = None
    else:
        posttrain_weights = None

    _batch_recovery_started(FL_params)
    for post_idx in range(1, posttrain_rounds + 1):
        step_id = unlearn_rounds + post_idx
        effective_step_size = unlearning_learning_rate(step_id, budget, global_step_size)
        anchor_vector = flatten_joint_model_difference(
            current_client_model,
            original_client_model,
            current_server_model,
            original_server_model,
            spec,
            device=device,
        )

        projected_joint_grads = []
        for client_loader in active_loaders:
            client_grad, server_grad = compute_split_client_gradients(
                current_client_model,
                current_server_model,
                client_loader,
                device,
                criterion=ce_criterion,
            )
            joint_grad = flatten_joint_update(client_grad, server_grad, spec, device=device)
            projected_joint_grads.append(project_gradient_away_from_anchor(joint_grad, anchor_vector))

        aggregate_grad = aggregate_joint_vectors(projected_joint_grads, weights=posttrain_weights)
        if aggregate_grad is None:
            print(f'  ⚠️ FedOSD post-train round {post_idx}: aggregate gradient is None, skip update')
            continue

        updated_client_model, updated_server_model = apply_joint_vector_update_to_models(
            current_client_model,
            current_server_model,
            -aggregate_grad,
            spec,
            alpha=effective_step_size,
        )
        current_client_model = updated_client_model.to(device)
        current_server_model = updated_server_model.to(device)

        anchor_norm = float(torch.norm(anchor_vector).item()) if anchor_vector is not None else 0.0
        aggregate_norm = float(torch.norm(aggregate_grad).item())
        print(
            f'  [post-train] round {post_idx}/{posttrain_rounds} | '
            f'||g_bar||={aggregate_norm:.6f} | ||anchor||={anchor_norm:.6f}'
        )

        if (post_idx % eval_interval == 0) or (post_idx == posttrain_rounds):
            _record_model(step_id, 'post-train')

        if hasattr(torch.cuda, 'empty_cache'):
            torch.cuda.empty_cache()

    FL_params.if_unlearning = original_if_unlearning
    return unlearn_global_client_models, unlearn_global_server_models, delta_t_epochs




def _mode_train_retained_round(global_client_model, global_server_model, client_data_loaders, val_loader, FL_params, mode, client_weights=None):
    """Train and aggregate one round on retained clients."""
    local_client_models, local_server_models = sfl_global_train_once_with_mode(
        global_client_model,
        global_server_model,
        client_data_loaders,
        val_loader,
        FL_params,
        mode=mode,
        skip_forget_client=True,
        client_weights=client_weights,
    )

    device = torch.device("cuda" if FL_params.use_gpu * FL_params.cuda_state else "cpu")
    next_client_model = safe_model_copy(global_client_model).to(device)
    next_server_model = safe_model_copy(global_server_model).to(device)

    if local_client_models and mode_unlearns_client(mode):
        next_client_model = sfl_fedavg(local_client_models, client_weights).to(device)
    if local_server_models and mode_unlearns_server(mode):
        next_server_model = sfl_fedavg(local_server_models, client_weights).to(device)
    return next_client_model, next_server_model


def _mode_momentum_blend(current_model, degradation_model, lam):
    """Blend W with the degradation model: W <- lam * W + (1-lam) * W_de."""
    current_state = current_model.state_dict()
    degradation_state = degradation_model.state_dict()
    blended_state = {}
    for name, tensor in current_state.items():
        de_tensor = degradation_state[name].to(tensor.device)
        if tensor.dtype in _FLOAT_DTYPES:
            blended_state[name] = lam * tensor + (1.0 - lam) * de_tensor.to(tensor.dtype)
        else:
            blended_state[name] = tensor.detach().clone()
    new_model = safe_model_copy(current_model)
    new_model.load_state_dict(blended_state)
    return new_model


def _mode_local_guidance_once(client_model, server_model, teacher_client_model, teacher_server_model,
                              data_loader, FL_params, device, mode='joint', forget_class=-1, target_scope='client'):
    """Apply one pseudo-label guidance update to the target data."""
    update_client = mode in ['client_only', 'joint']
    update_server = mode in ['server_only', 'joint']

    client_model.train(update_client)
    server_model.train(update_server)
    teacher_client_model.eval()
    teacher_server_model.eval()

    client_model.to(device)
    server_model.to(device)
    teacher_client_model.to(device)
    teacher_server_model.to(device)

    original_client_requires_grad = {name: param.requires_grad for name, param in client_model.named_parameters()}
    original_server_requires_grad = {name: param.requires_grad for name, param in server_model.named_parameters()}
    for _, param in client_model.named_parameters():
        param.requires_grad_(bool(update_client))
    for _, param in server_model.named_parameters():
        param.requires_grad_(bool(update_server))

    client_optimizer = None
    server_optimizer = None
    lr = float(getattr(FL_params, 'mode_main_lr', FL_params.local_lr))
    if update_client:
        client_optimizer = optim.SGD(client_model.parameters(), lr=lr, momentum=getattr(FL_params, 'optimizer_momentum', 0.9), weight_decay=getattr(FL_params, 'optimizer_weight_decay', 1e-4))
    if update_server:
        server_optimizer = optim.SGD(server_model.parameters(), lr=lr, momentum=getattr(FL_params, 'optimizer_momentum', 0.9), weight_decay=getattr(FL_params, 'optimizer_weight_decay', 1e-4))

    for _ in range(max(1, int(getattr(FL_params, 'local_epoch', 1)))):
        for data, target in data_loader:
            data, target = data.to(device), target.to(device)
            if target_scope == 'class' and forget_class >= 0:
                mask = (target == int(forget_class))
                if torch.sum(mask).item() <= 0:
                    continue
                data = data[mask]
                target = target[mask]

            if client_optimizer is not None:
                client_optimizer.zero_grad(set_to_none=True)
            if server_optimizer is not None:
                server_optimizer.zero_grad(set_to_none=True)

            with torch.no_grad():
                teacher_activations = teacher_client_model(data)
                teacher_outputs = teacher_server_model(teacher_activations)
                teacher_logits = teacher_outputs.detach()
                pseudo_targets = torch.argmax(teacher_logits, dim=1)

            activations = client_model(data)
            activations = activations.detach().requires_grad_(True)
            outputs = server_model(activations)
            loss = F.cross_entropy(outputs, pseudo_targets)
            loss.backward()

            grad_activations = activations.grad.detach().clone() if update_client else None

            if server_optimizer is not None:
                server_optimizer.step()

            if update_client and client_optimizer is not None and grad_activations is not None:
                client_optimizer.zero_grad(set_to_none=True)
                client_forward = client_model(data)
                client_forward.backward(grad_activations)
                client_optimizer.step()

    for name, param in client_model.named_parameters():
        param.requires_grad_(original_client_requires_grad[name])
    for name, param in server_model.named_parameters():
        param.requires_grad_(original_server_requires_grad[name])

    if hasattr(torch.cuda, 'empty_cache'):
        torch.cuda.empty_cache()


def sfl_mode_unlearning_with_mode(all_global_client_models, all_global_server_models,
                                  client_data_loaders, val_loader, test_loader, FL_params,
                                  retrain_global_client_models=None, retrain_global_server_models=None):
    """Adapt MoDe to SFL using degradation, momentum blending, and memory guidance.
    ;; Train the degradation model on retained clients, blend the current model
    toward it using lambda, then apply memory guidance using retained data and
    pseudo-labels for target data."""
    if not FL_params.if_unlearning:
        raise ValueError('FL_params.if_unlearning should be True for unlearning')

    mode = getattr(FL_params, 'unlearning_mode', 'joint')
    budget = int(getattr(FL_params, 'unlearning_round_budget', 40))
    total_rounds = max(1, int(getattr(FL_params, 'mode_total_rounds', 40)))
    degrade_rounds = max(1, int(getattr(FL_params, 'mode_degrade_rounds', 5)))
    eval_interval = max(1, int(getattr(FL_params, 'save_interval', 1)))
    lam = float(getattr(FL_params, 'mode_lambda', 0.95))
    lam = min(max(lam, 0.0), 1.0)
    target_scope = str(getattr(FL_params, 'mode_target_scope', 'client')).strip().lower()
    forget_class = int(getattr(FL_params, 'forget_class', -1))

    print("\n" + "=" * 60)
    print('MODE UNLEARNING (SFL ADAPTATION)')
    print(f"{'=' * 60}")
    print(f"Mode: {mode}")
    print(f"Forget client: {getattr(FL_params, 'forget_client_idx', -1)}")
    print(f"Target scope: {target_scope}")
    print(f"mode_lambda: {lam}")
    print(f"mode_degrade_rounds: {degrade_rounds}")
    print(f"mode_total_rounds: {total_rounds}")
    print(f"mode_main_lr: {getattr(FL_params, 'mode_main_lr', FL_params.local_lr)}")
    print(f"mode_degradation_lr: {getattr(FL_params, 'mode_degradation_lr', FL_params.local_lr)}")

    original_if_unlearning = FL_params.if_unlearning
    original_local_lr = FL_params.local_lr
    FL_params.if_unlearning = True

    device = torch.device("cuda" if FL_params.use_gpu * FL_params.cuda_state else "cpu")
    current_client_model = safe_model_copy(all_global_client_models[-1]).to(device)
    current_server_model = safe_model_copy(all_global_server_models[-1]).to(device)
    total_rounds = min(total_rounds, budget)
    base_main_lr = float(getattr(FL_params, 'mode_main_lr', original_local_lr))
    base_degradation_lr = float(getattr(FL_params, 'mode_degradation_lr', original_local_lr))

    # Preserve the loaded architecture (including GroupNorm and split names).
    degradation_client_model = safe_model_copy(current_client_model).to(device)
    degradation_server_model = safe_model_copy(current_server_model).to(device)
    for root in (degradation_client_model, degradation_server_model):
        for module in root.modules():
            if isinstance(module, (nn.modules.batchnorm._BatchNorm, nn.GroupNorm, nn.LayerNorm)):
                module.reset_parameters()

    def _init_weights(m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    degradation_client_model.apply(_init_weights)
    degradation_server_model.apply(_init_weights)
    if getattr(FL_params, 'batch_strict_fixed_side', False):
        if not mode_unlearns_client(mode):
            degradation_client_model.load_state_dict(current_client_model.state_dict())
        if not mode_unlearns_server(mode):
            degradation_server_model.load_state_dict(current_server_model.state_dict())

    active_loaders = [loader for idx, loader in enumerate(client_data_loaders) if idx != FL_params.forget_client_idx]
    if getattr(FL_params, 'use_custom_weights', False) and active_loaders:
        try:
            client_weights = calculate_client_weights(
                FL_params,
                active_loaders,
                strategy=getattr(FL_params, 'weight_strategy', 'uniform'),
                is_training_phase='unlearning'
            )
        except Exception as exc:
            print(f"Warning: could not compute MoDe fine-tuning weights; using uniform weights: {exc}")
            client_weights = None
    else:
        client_weights = None

    unlearn_global_client_models = [safe_model_copy(current_client_model).cpu()]
    unlearn_global_server_models = [safe_model_copy(current_server_model).cpu()]
    delta_t_epochs = [0]

    target_loader = getattr(FL_params, 'class_forget_loader', None)
    if 0 <= getattr(FL_params, 'forget_client_idx', -1) < len(client_data_loaders):
        target_loader = client_data_loaders[FL_params.forget_client_idx]

    def check_mode_state(pair, stage):
        for side, model in zip(('client', 'server'), pair):
            for name, value in model.state_dict().items():
                if not torch.isfinite(value).all():
                    raise FloatingPointError(f'MoDe round {round_idx} {stage}: non-finite {side}.{name}')

    for round_idx in range(1, total_rounds + 1):
        # Stage A: train degradation model on retained clients
        FL_params.local_lr = unlearning_learning_rate(round_idx, budget, base_degradation_lr)
        degradation_client_model, degradation_server_model = _mode_train_retained_round(
            degradation_client_model, degradation_server_model, client_data_loaders, val_loader, FL_params, mode, client_weights
        )

        check_mode_state((degradation_client_model, degradation_server_model), 'degradation')

        # Stage B: momentum degradation for the main model
        if mode_unlearns_client(mode):
            current_client_model = _mode_momentum_blend(current_client_model, degradation_client_model, lam).to(device)
        if mode_unlearns_server(mode):
            current_server_model = _mode_momentum_blend(current_server_model, degradation_server_model, lam).to(device)

        # Stage C: memory guidance with retained clients
        FL_params.local_lr = unlearning_learning_rate(round_idx, budget, base_main_lr)
        current_client_model, current_server_model = _mode_train_retained_round(
            current_client_model, current_server_model, client_data_loaders, val_loader, FL_params, mode, client_weights
        )

        check_mode_state((current_client_model, current_server_model), 'retained guidance')

        # Additional pseudo-label guidance on target data, especially useful for client/category removal
        if round_idx <= degrade_rounds and target_loader is not None:
            _mode_local_guidance_once(
                current_client_model,
                current_server_model,
                degradation_client_model,
                degradation_server_model,
                target_loader,
                FL_params,
                device,
                mode=mode,
                forget_class=forget_class,
                target_scope=target_scope,
            )

        check_mode_state((current_client_model, current_server_model), 'target guidance')
        if (round_idx % eval_interval == 0) or (round_idx == total_rounds):
            display_client = safe_model_copy(current_client_model)
            display_server = safe_model_copy(current_server_model)
            val_loss, val_acc = SFL_test(display_client, display_server, val_loader, FL_params)
            test_loss, test_acc = SFL_test(display_client, display_server, test_loader, FL_params)
            unlearn_global_client_models.append(display_client.cpu())
            unlearn_global_server_models.append(display_server.cpu())
            delta_t_epochs.append(round_idx)
            print(
                f"  Round {round_idx}/{total_rounds} | Val Acc = {val_acc:.2f}% | Test Acc = {test_acc:.2f}%"
            )

        if hasattr(torch.cuda, 'empty_cache'):
            torch.cuda.empty_cache()

    FL_params.local_lr = original_local_lr
    FL_params.if_unlearning = original_if_unlearning
    return unlearn_global_client_models, unlearn_global_server_models, delta_t_epochs



def _reconstruct_histories_from_update_history_if_needed(all_global_client_models, all_global_server_models, FL_params):
    """Reconstruct checkpoints from aggregated deltas when full history is missing.
    ;; Replay FL_params.training_update_history on demand. This is a fallback
    for legacy FedEraser and FedRecovery paths, not saved model history."""
    if all_global_client_models and all_global_server_models:
        return all_global_client_models, all_global_server_models

    update_history = getattr(FL_params, 'training_update_history', None) or getattr(FL_params, 'role_history', None)
    init_client_model = getattr(FL_params, 'initial_client_model_for_update_history', None)
    init_server_model = getattr(FL_params, 'initial_server_model_for_update_history', None)

    if not update_history or init_client_model is None or init_server_model is None:
        return all_global_client_models, all_global_server_models

    fa_hist = update_history.get('federated_aggregation_server', {})
    ss_hist = update_history.get('split_server', {})
    client_update_entries = fa_hist.get('aggregated_client_update_history', [])
    server_update_entries = ss_hist.get('aggregated_server_update_history', [])

    if not client_update_entries or not server_update_entries:
        return all_global_client_models, all_global_server_models

    print('[UpdateHistory] Reconstructing global model checkpoints from aggregated update history...')
    client_models = [safe_model_copy(init_client_model)]
    server_models = [safe_model_copy(init_server_model)]

    current_client = safe_model_copy(init_client_model)
    current_server = safe_model_copy(init_server_model)

    total = min(len(client_update_entries), len(server_update_entries))
    for idx in range(total):
        client_update = client_update_entries[idx].get('aggregated_client_update')
        server_update = server_update_entries[idx].get('aggregated_server_update')
        current_client = apply_additive_update_to_model(current_client, client_update, alpha=1.0)
        current_server = apply_additive_update_to_model(current_server, server_update, alpha=1.0)
        client_models.append(safe_model_copy(current_client).cpu())
        server_models.append(safe_model_copy(current_server).cpu())

    print(f'[UpdateHistory] Reconstructed {len(client_models)} checkpoints from update history.')
    return client_models, server_models

def _fallback_histories_from_final_model_if_needed(all_global_client_models, all_global_server_models, FL_params):
    """Build a minimal history from the final Original model for methods that
    only require that checkpoint, such as NoT, FedOSD, FUGAS, and MoDe.
    FedEraser and FedRecovery use the stored update history when available."""
    if all_global_client_models and all_global_server_models:
        return all_global_client_models, all_global_server_models

    final_client = (
        getattr(FL_params, 'final_original_client_model_for_unlearning', None)
        or getattr(FL_params, 'final_original_client_model', None)
        or getattr(FL_params, 'best_original_client_model', None)
    )
    final_server = (
        getattr(FL_params, 'final_original_server_model_for_unlearning', None)
        or getattr(FL_params, 'final_original_server_model', None)
        or getattr(FL_params, 'best_original_server_model', None)
    )
    if final_client is not None and final_server is not None:
        print('[ModelHistory] Using final original model from FL_params as minimal checkpoint history.')
        return [safe_model_copy(final_client)], [safe_model_copy(final_server)]
    return all_global_client_models, all_global_server_models


def _resolve_forget_and_retained_loaders(client_data_loaders, FL_params):
    """Resolve client- and class-level unlearning data without conflating them."""
    class_scope = (
        bool(getattr(FL_params, 'class_unlearning', False))
        or str(getattr(FL_params, 'mode_target_scope', 'client')).strip().lower() == 'class'
    )
    if class_scope:
        forget_loader = getattr(FL_params, 'class_forget_loader', None)
        if forget_loader is None:
            raise ValueError('Class unlearning requires FL_params.class_forget_loader')
        return forget_loader, list(client_data_loaders), 'class'

    forget_client = int(getattr(FL_params, 'forget_client_idx', 0))
    if forget_client < 0 or forget_client >= len(client_data_loaders):
        raise ValueError(
            f'Client unlearning requires a valid forget_client_idx; got {forget_client}'
        )
    retained = [loader for idx, loader in enumerate(client_data_loaders)
                if idx != forget_client]
    return client_data_loaders[forget_client], retained, 'client'


def compute_salun_saliency_mask(client_model, server_model, forget_loader,
                                FL_params, mode, device, mask_ratio=0.5):
    """Build SalUn's global top-gradient mask over the writable SFL endpoint(s).

    This follows the official classification implementation: accumulate the
    forgetting-loss gradients, take their absolute values, and retain one
    global top fraction across all writable parameters.
    """
    mask_ratio = float(mask_ratio)
    if not 0.0 < mask_ratio <= 1.0:
        raise ValueError(f'SalUn mask_ratio must be in (0,1], got {mask_ratio}')

    update_client = mode_unlearns_client(mode)
    update_server = mode_unlearns_server(mode)
    models = {'client': client_model, 'server': server_model}
    writable = {'client': update_client, 'server': update_server}
    old_modes = {side: model.training for side, model in models.items()}
    old_requires_grad = {
        side: {name: param.requires_grad for name, param in model.named_parameters()}
        for side, model in models.items()
    }
    gradient_sums = {'client': {}, 'server': {}}

    for side, model in models.items():
        model.to(device)
        model.eval()
        for name, param in model.named_parameters():
            enabled = bool(writable[side] and param.is_floating_point())
            param.requires_grad_(enabled)
            if enabled:
                gradient_sums[side][name] = torch.zeros_like(param, device=device)

    total_batches = 0
    try:
        for batch in forget_loader:
            inputs, targets = _extract_inputs_targets(batch, device)
            _zero_model_grads(client_model)
            _zero_model_grads(server_model)
            smashed = client_model(inputs)
            logits = _extract_logits(_forward_server_model(server_model, smashed))
            loss = -F.cross_entropy(logits, targets)
            loss.backward()
            for side, model in models.items():
                for name, param in model.named_parameters():
                    if name in gradient_sums[side] and param.grad is not None:
                        gradient_sums[side][name].add_(param.grad.detach())
            total_batches += 1
    finally:
        _zero_model_grads(client_model)
        _zero_model_grads(server_model)
        for side, model in models.items():
            for name, param in model.named_parameters():
                param.requires_grad_(old_requires_grad[side][name])
            model.train(old_modes[side])

    if total_batches == 0:
        raise ValueError('SalUn cannot build a saliency mask from an empty forget loader')

    entries = []
    for side in ('client', 'server'):
        for name, tensor in gradient_sums[side].items():
            entries.append((side, name, tensor.abs()))
    if not entries:
        raise ValueError(f'SalUn found no writable parameters for mode={mode}')

    flat_scores = torch.cat([tensor.reshape(-1) for _, _, tensor in entries])
    selected_count = max(1, min(flat_scores.numel(), int(flat_scores.numel() * mask_ratio)))
    selected_indices = torch.topk(flat_scores, k=selected_count, largest=True, sorted=False).indices
    flat_mask = torch.zeros(flat_scores.numel(), dtype=torch.bool, device=flat_scores.device)
    flat_mask[selected_indices] = True

    masks = {'client': {}, 'server': {}}
    offset = 0
    for side, name, tensor in entries:
        size = tensor.numel()
        masks[side][name] = flat_mask[offset:offset + size].reshape(tensor.shape)
        offset += size

    selected_scores = flat_scores[selected_indices]
    diagnostics = {
        'protocol': 'official_salun_global_top_absolute_forget_gradient',
        'reference_paper': 'SalUn: Empowering Machine Unlearning via Gradient-based Weight Saliency in Both Image Classification and Generation',
        'reference_repository': 'https://github.com/OPTML-Group/Unlearn-Saliency',
        'sfl_adaptation': 'apply the shared saliency mask only to writable split endpoint parameters',
        'target_scope': ('class' if bool(getattr(FL_params, 'class_unlearning', False))
                         else 'client'),
        'mask_ratio_requested': mask_ratio,
        'total_writable_parameters': int(flat_scores.numel()),
        'selected_parameters': int(selected_count),
        'mask_ratio_actual': float(selected_count / flat_scores.numel()),
        'minimum_selected_saliency': float(selected_scores.min().item()),
        'maximum_saliency': float(flat_scores.max().item()),
        'forget_batches': int(total_batches),
        'selected_by_endpoint': {
            side: int(sum(mask.sum().item() for mask in masks[side].values()))
            for side in ('client', 'server')
        },
    }
    return masks, diagnostics


def _salun_restore_masked_parameters(model, masks, anchor, optimizer):
    """Keep non-salient coordinates fixed and clear their momentum."""
    with torch.no_grad():
        for name, param in model.named_parameters():
            mask = masks.get(name)
            if mask is None:
                continue
            mask = mask.to(device=param.device, dtype=torch.bool)
            param.data.copy_(torch.where(mask, param.data, anchor[name].to(param.device)))
            state = optimizer.state.get(param)
            if state is not None and 'momentum_buffer' in state:
                state['momentum_buffer'].mul_(mask.to(state['momentum_buffer'].dtype))


def sfl_salun_unlearning_with_mode(all_global_client_models, all_global_server_models,
                                   client_data_loaders, val_loader, test_loader, FL_params,
                                   retrain_global_client_models=None,
                                   retrain_global_server_models=None):
    """SalUn adapted to writable endpoints in split federated learning.

    The update order mirrors the official CIFAR-10 code: random-label training
    on the forget set followed by true-label training on retained data, with
    every optimizer step restricted to a global top-gradient saliency mask.
    """
    if not FL_params.if_unlearning:
        raise ValueError('FL_params.if_unlearning should be True for unlearning')

    mode = normalize_unlearning_mode(getattr(FL_params, 'unlearning_mode', 'joint'))
    budget = int(getattr(FL_params, 'unlearning_round_budget', 40))
    rounds = max(1, int(getattr(FL_params, 'salun_unlearn_rounds', 40)))
    lr = float(getattr(FL_params, 'salun_lr', 0.013))
    mask_ratio = float(getattr(FL_params, 'salun_mask_ratio', 0.5))
    if lr <= 0.0:
        raise ValueError(f'SalUn learning rate must be positive, got {lr}')

    forget_loader, retained_loaders, target_scope = _resolve_forget_and_retained_loaders(
        client_data_loaders, FL_params
    )
    device = torch.device('cuda' if FL_params.use_gpu * FL_params.cuda_state else 'cpu')
    current_client = safe_model_copy(all_global_client_models[-1]).to(device)
    current_server = safe_model_copy(all_global_server_models[-1]).to(device)
    rounds = min(rounds, budget)
    update_client = mode_unlearns_client(mode)
    update_server = mode_unlearns_server(mode)

    masks, diagnostics = compute_salun_saliency_mask(
        current_client, current_server, forget_loader, FL_params, mode, device,
        mask_ratio=mask_ratio,
    )
    FL_params.salun_mask_state = {
        side: {name: mask.detach().cpu() for name, mask in side_masks.items()}
        for side, side_masks in masks.items()
    }
    FL_params.salun_mask_diagnostics = diagnostics

    models = {'client': current_client, 'server': current_server}
    writable = {'client': update_client, 'server': update_server}
    old_requires_grad = {
        side: {name: param.requires_grad for name, param in model.named_parameters()}
        for side, model in models.items()
    }
    anchors = {
        side: {name: param.detach().clone() for name, param in model.named_parameters()
               if name in masks[side]}
        for side, model in models.items()
    }
    optimizers = {}
    for side, model in models.items():
        for name, param in model.named_parameters():
            param.requires_grad_(bool(writable[side] and name in masks[side]))
        if writable[side]:
            optimizers[side] = optim.SGD(
                [param for param in model.parameters() if param.requires_grad],
                lr=lr,
                momentum=float(getattr(FL_params, 'optimizer_momentum', 0.9)),
                weight_decay=float(getattr(FL_params, 'optimizer_weight_decay', 5e-4)),
            )

    def train_loader(data_loader, random_labels):
        current_client.train(update_client)
        current_server.train(update_server)
        for batch in data_loader:
            inputs, targets = _extract_inputs_targets(batch, device)
            for optimizer in optimizers.values():
                optimizer.zero_grad(set_to_none=True)
            logits = _extract_logits(_forward_server_model(current_server, current_client(inputs)))
            if random_labels:
                targets = torch.randint(0, logits.shape[1], targets.shape, device=device)
            loss = F.cross_entropy(logits, targets)
            loss.backward()
            for side, model in models.items():
                if not writable[side]:
                    continue
                for name, param in model.named_parameters():
                    mask = masks[side].get(name)
                    if param.grad is not None and mask is not None:
                        param.grad.mul_(mask.to(param.grad.device, param.grad.dtype))
                optimizers[side].step()
                _salun_restore_masked_parameters(
                    model, masks[side], anchors[side], optimizers[side]
                )

    saved_clients, saved_servers, epochs = [], [], []
    try:
        for epoch in range(1, rounds + 1):
            effective_lr = unlearning_learning_rate(epoch, budget, lr)
            for optimizer in optimizers.values():
                for group in optimizer.param_groups:
                    group['lr'] = effective_lr
            train_loader(forget_loader, random_labels=True)
            for retained_loader in retained_loaders:
                train_loader(retained_loader, random_labels=False)

            display_client = safe_model_copy(current_client)
            display_server = safe_model_copy(current_server)
            val_loss, val_acc = SFL_test(display_client, display_server, val_loader, FL_params)
            test_loss, test_acc = SFL_test(display_client, display_server, test_loader, FL_params)
            saved_clients.append(display_client.cpu())
            saved_servers.append(display_server.cpu())
            epochs.append(epoch)
            print(
                f'  [SalUn:{target_scope}] epoch {epoch}/{rounds} | '
                f'Val Acc = {val_acc:.2f}% | Test Acc = {test_acc:.2f}%'
            )
    finally:
        for side, model in models.items():
            for name, param in model.named_parameters():
                param.requires_grad_(old_requires_grad[side][name])

    return saved_clients, saved_servers, epochs


def sfl_unlearning_with_mode(all_global_client_models, all_global_server_models,
                             client_data_loaders, val_loader, test_loader, FL_params,
                             retrain_global_client_models=None, retrain_global_server_models=None):
    """Dispatch to an unlearning method under the requested endpoint constraints."""
    algorithm = str(getattr(FL_params, 'unlearning_algorithm', 'federaser')).strip().lower()
    requested_mode = normalize_unlearning_mode(getattr(FL_params, 'unlearning_mode', 'joint'))
    if requested_mode == CLIENT_ONLY_RECOVERY_JOINT_MODE and algorithm not in ('not', 'sure'):
        raise ValueError(
            f"{CLIENT_ONLY_RECOVERY_JOINT_MODE} is supported only for SURE and NoT."
        )

    if algorithm == 'fedrecovery':
        all_global_client_models, all_global_server_models = _reconstruct_histories_from_update_history_if_needed(
            all_global_client_models, all_global_server_models, FL_params
        )
    elif algorithm == 'federaser':
        # FedEraser reads update_history directly and does not require full model history.
        pass
    else:
        all_global_client_models, all_global_server_models = _fallback_histories_from_final_model_if_needed(
            all_global_client_models, all_global_server_models, FL_params
        )

    if algorithm == 'federaser':
        init_client, init_server = _get_initial_models_for_update_history(
            all_global_client_models, all_global_server_models, FL_params
        )
        if not ((init_client is not None and init_server is not None and _has_usable_federaser_update_history(FL_params))
                or (all_global_client_models and all_global_server_models)):
            raise ValueError(
                'FedEraser needs training_update_history + initial models, or saved global model checkpoints as fallback.'
            )
    elif not all_global_client_models or not all_global_server_models:
        raise ValueError(
            'No global model checkpoints are available for unlearning. '
            'For FedRecovery, provide training_update_history + initial models; '
            'for other algorithms, provide final_original_client/server_model_for_unlearning.'
        )

    if algorithm == 'fedrecovery':
        return sfl_fedrecovery_unlearning_with_mode(
            all_global_client_models,
            all_global_server_models,
            client_data_loaders,
            val_loader,
            test_loader,
            FL_params,
            retrain_global_client_models=retrain_global_client_models,
            retrain_global_server_models=retrain_global_server_models,
        )
    if algorithm in ('not', 'sure'):
        return sfl_weight_negation_unlearning_with_mode(
            all_global_client_models,
            all_global_server_models,
            client_data_loaders,
            val_loader,
            test_loader,
            FL_params,
            retrain_global_client_models=retrain_global_client_models,
            retrain_global_server_models=retrain_global_server_models,
        )
    if algorithm == 'fedosd':
        return sfl_fedosd_unlearning_with_mode(
            all_global_client_models,
            all_global_server_models,
            client_data_loaders,
            val_loader,
            test_loader,
            FL_params,
            retrain_global_client_models=retrain_global_client_models,
            retrain_global_server_models=retrain_global_server_models,
        )
    if algorithm == 'fugas':
        return sfl_fugas_unlearning_with_mode(
            all_global_client_models,
            all_global_server_models,
            client_data_loaders,
            val_loader,
            test_loader,
            FL_params,
            retrain_global_client_models=retrain_global_client_models,
            retrain_global_server_models=retrain_global_server_models,
        )
    if algorithm == 'mode':
        return sfl_mode_unlearning_with_mode(
            all_global_client_models,
            all_global_server_models,
            client_data_loaders,
            val_loader,
            test_loader,
            FL_params,
            retrain_global_client_models=retrain_global_client_models,
            retrain_global_server_models=retrain_global_server_models,
        )
    if algorithm == 'salun':
        return sfl_salun_unlearning_with_mode(
            all_global_client_models,
            all_global_server_models,
            client_data_loaders,
            val_loader,
            test_loader,
            FL_params,
            retrain_global_client_models=retrain_global_client_models,
            retrain_global_server_models=retrain_global_server_models,
        )
    if algorithm == 'fedcare':
        from .fedcare_sfl import sfl_fedcare_unlearning_with_mode
        return sfl_fedcare_unlearning_with_mode(
            all_global_client_models,
            all_global_server_models,
            client_data_loaders,
            val_loader,
            test_loader,
            FL_params,
            retrain_global_client_models=retrain_global_client_models,
            retrain_global_server_models=retrain_global_server_models,
        )
    if algorithm == 'fedmemprune':
        from .fedmemprune_sfl import sfl_fedmemprune_unlearning_with_mode
        return sfl_fedmemprune_unlearning_with_mode(
            all_global_client_models,
            all_global_server_models,
            client_data_loaders,
            val_loader,
            test_loader,
            FL_params,
            retrain_global_client_models=retrain_global_client_models,
            retrain_global_server_models=retrain_global_server_models,
        )
    return sfl_federaser_unlearning_with_mode(
        all_global_client_models,
        all_global_server_models,
        client_data_loaders,
        val_loader,
        test_loader,
        FL_params,
    )

def calculate_client_weights(FL_params, client_loaders, strategy='uniform', forget_class=None,
                             is_training_phase='original'):
    """Compute aggregation weights for the current training phase.
    ;; strategy can be uniform, data_size, class_balanced, boost_forget, or custom.
    class_balanced is intended to upweight rare classes. boost_forget upweights
    the forgotten client in Original training. is_training_phase selects
    original, retrain, or unlearning."""
    num_clients = len(client_loaders)

    if strategy == 'uniform':
        # Uniform aggregation weights.
        weights = [1.0 / num_clients] * num_clients

    elif strategy == 'data_size':
        # Weight by client sample count.
        data_sizes = [len(loader.dataset) for loader in client_loaders]
        total_size = sum(data_sizes)
        weights = [size / total_size for size in data_sizes]

    elif strategy == 'class_balanced':
        # Class-balanced weighting.
        # This would require class counts per client.
        weights = [1.0 / num_clients] * num_clients  # Not implemented.

    elif strategy == 'boost_forget':
        if is_training_phase == 'original':
            # Upweight the forgotten client during Original training.
            weights = [1.0 / num_clients] * num_clients
            if hasattr(FL_params, 'forget_client_idx'):
                forget_idx = FL_params.forget_client_idx
                if forget_idx < num_clients:
                    boost_factor = 9.0
                    weights[forget_idx] = weights[forget_idx] * boost_factor
        else:
            # Use uniform weights once the forgotten client is absent.
            print(f"[boost_forget] Phase '{is_training_phase}' has no forgotten client; using uniform weights")
            weights = [1.0 / num_clients] * num_clients

        # Normalize the weights.
        total = sum(weights)
        weights = [w / total for w in weights]

    elif strategy == 'custom' and FL_params.client_weights:
        original_weights = FL_params.client_weights
        original_len = len(original_weights)

        print(f"\n[Custom weights] Original values: {[round(w, 4) for w in original_weights]}")
        print(f"[Custom weights] Training phase: {is_training_phase}")

        # Adapt custom weights to the training phase.
        if is_training_phase == 'original':
            # Match client count and normalize the supplied Original training weights.
            print(f"Original training: using the supplied weights")

            # Pad the list if there are fewer weights than clients.
            if original_len < num_clients:
                print(f"Padding {original_len} weights for {num_clients} clients")
                weights = original_weights.copy()
                need_to_add = num_clients - original_len
                last_weight = original_weights[-1]
                if original_len >= 1:
                    new_last_weight = last_weight / (need_to_add + 1)
                    weights[-1] = new_last_weight
                    for i in range(need_to_add):
                        weights.append(new_last_weight)
            # Truncate the list if there are more weights than clients.
            elif original_len > num_clients:
                print(f"Truncating {original_len} weights for {num_clients} clients")
                weights = original_weights[:num_clients].copy()
            # Use the supplied weights when counts match.
            else:
                print(f"Using supplied weights; weight and client counts match")
                weights = original_weights.copy()

        elif is_training_phase in ['retrain', 'unlearning']:
            # In retrain or unlearning, remove the forgotten client and renormalize.
            print(f"Phase {is_training_phase}: removing the forgotten client's weight")

            if hasattr(FL_params, 'forget_client_idx'):
                forget_idx = FL_params.forget_client_idx

                # Check that the forgotten client index is valid.
                if forget_idx < original_len:
                    # Remove its weight.
                    weights = [w for i, w in enumerate(original_weights) if i != forget_idx]
                    print(f"Removed the weight at index {forget_idx}: {original_weights[forget_idx]:.4f}")
                    print(f"Remaining weights: {[round(w, 4) for w in weights]}")

                    # Adjust the list if weight and client counts differ.
                    if len(weights) != num_clients:
                        print(f"Warning: {len(weights)} weights remain for {num_clients} clients")

                        if len(weights) > num_clients:
                            # Truncate excess weights.
                            weights = weights[:num_clients]
                            print(f"Weights after truncation: {[round(w, 4) for w in weights]}")
                        elif len(weights) < num_clients:
                            # Pad with the final weight if the list is too short.
                            need_to_add = num_clients - len(weights)
                            last_weight = weights[-1] if weights else 1.0 / num_clients
                            for i in range(need_to_add):
                                weights.append(last_weight)
                            print(f"Weights after padding: {[round(w, 4) for w in weights]}")
                else:
                    print(f"Warning: forgotten client index {forget_idx} is out of range; using uniform weights")
                    weights = [1.0 / num_clients] * num_clients
            else:
                print(f"Warning: forgotten client index is missing; using uniform weights")
                weights = [1.0 / num_clients] * num_clients
        else:
            # Fall back to uniform weights for unknown phases.
            print(f"Unknown phase '{is_training_phase}'; using uniform weights")
            weights = [1.0 / num_clients] * num_clients
        # =============================================

        # Ensure all weights are positive.
        weights = [max(w, 1e-6) for w in weights]

        # Normalize the weights to sum to one.
        total = sum(weights)
        if abs(total - 1.0) > 1e-6:
            print(f"Weight sum is {total:.4f}; normalizing")
            weights = [w / total for w in weights]

    else:
        # Fallback: use uniform weights.
        weights = [1.0 / num_clients] * num_clients

    print(f"\nWeighting strategy: {strategy}")
    print(f"Client weights: {[round(w, 4) for w in weights]}")
    print(f"Weight sum: {sum(weights):.4f}")

    return weights
