"""FedMemPrune adapted to endpoint-constrained split federated learning.

The implementation follows Algorithm 1 and the released KDD 2026 code:
remaining clients first expose low-update (redundant) parameters, those
parameters are re-initialized, and the model is fine-tuned on retained data.
All trainable parameters except BatchNorm-related state on writable SFL
endpoints are eligible for ranking and reset, matching the released code.
"""

import copy
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


PAPER_URL = "https://doi.org/10.1145/3770855.3817785"
SOURCE_URL = (
    "https://github.com/JWei1999/"
    "Rethinking-Federated-Unlearning-via-the-Lens-of-Memorization"
)


def _class_scope(params):
    return (
        bool(getattr(params, "class_unlearning", False))
        or str(getattr(params, "mode_target_scope", "client")).strip().lower() == "class"
    )


def _retained_loaders(client_data_loaders, params):
    if _class_scope(params):
        retained = list(client_data_loaders)
        target_scope = "class"
    else:
        forget_client = int(getattr(params, "forget_client_idx", 0))
        if forget_client < 0 or forget_client >= len(client_data_loaders):
            raise ValueError(
                "FedMemPrune client unlearning requires a valid forget_client_idx; "
                f"got {forget_client}"
            )
        retained = [loader for index, loader in enumerate(client_data_loaders)
                    if index != forget_client]
        target_scope = "client"
    if not retained or any(len(loader.dataset) == 0 for loader in retained):
        raise ValueError("FedMemPrune requires non-empty retained-client loaders")
    return retained, target_scope


def _eligible_parameter_names(model):
    # The official implementation drops state-dict entries containing "bn",
    # "running", or "batch". named_parameters() already excludes running
    # buffers, so only the BatchNorm-name guard remains relevant here. This
    # intentionally keeps GroupNorm affine parameters used by this project.
    return {
        name for name, parameter in model.named_parameters()
        if parameter.is_floating_point() and "bn" not in name.lower()
    }


def _extract_batch(batch, device):
    if not isinstance(batch, (tuple, list)) or len(batch) < 2:
        raise ValueError("FedMemPrune expects each retained batch to contain inputs and labels")
    return batch[0].to(device), batch[1].to(device)


def _extract_logits(output):
    if isinstance(output, (tuple, list)):
        output = output[0]
    if not torch.is_tensor(output) or output.ndim != 2:
        raise ValueError("FedMemPrune expects server output logits with shape [N, C]")
    return output


def _train_local_pair(global_client, global_server, data_loader, mode, device,
                      learning_rate, local_epochs):
    from .SFL_Unlearn_base import mode_unlearns_client, mode_unlearns_server

    local_client = copy.deepcopy(global_client).to(device)
    local_server = copy.deepcopy(global_server).to(device)
    update_client = mode_unlearns_client(mode)
    update_server = mode_unlearns_server(mode)

    local_client.train(update_client)
    local_server.train(update_server)
    trainable = []
    for writable, model in ((update_client, local_client), (update_server, local_server)):
        for parameter in model.parameters():
            enabled = bool(writable and parameter.is_floating_point())
            parameter.requires_grad_(enabled)
            if enabled:
                trainable.append(parameter)
    if not trainable:
        raise ValueError(f"FedMemPrune found no writable parameters for mode={mode}")

    optimizer = torch.optim.Adam(trainable, lr=float(learning_rate))
    sample_count = 0
    for _ in range(int(local_epochs)):
        for batch in data_loader:
            inputs, targets = _extract_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            logits = _extract_logits(local_server(local_client(inputs)))
            loss = F.cross_entropy(logits, targets)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite FedMemPrune retained-data loss")
            loss.backward()
            optimizer.step()
            sample_count += int(targets.numel())
    if sample_count == 0:
        raise ValueError("FedMemPrune encountered an empty retained-data pass")
    return local_client, local_server


def _average_update_scores(global_models, local_pairs, writable):
    scores = {}
    side_models = {
        "client": (global_models[0], [pair[0] for pair in local_pairs]),
        "server": (global_models[1], [pair[1] for pair in local_pairs]),
    }
    for side, (global_model, local_models) in side_models.items():
        if not writable[side]:
            continue
        eligible = _eligible_parameter_names(global_model)
        global_parameters = dict(global_model.named_parameters())
        local_parameters = [dict(model.named_parameters()) for model in local_models]
        for name in sorted(eligible):
            reference = global_parameters[name].detach()
            average_update = torch.zeros_like(reference)
            for parameters in local_parameters:
                average_update.add_(parameters[name].detach() - reference)
            average_update.div_(len(local_parameters))
            scores[(side, name)] = average_update.abs()
    if not scores:
        raise ValueError("FedMemPrune found no eligible non-BatchNorm parameters")
    return scores


def _select_redundant_masks(scores, drop_ratio):
    drop_ratio = float(drop_ratio)
    if not 0.0 < drop_ratio <= 1.0:
        raise ValueError(f"FedMemPrune drop ratio must be in (0, 1], got {drop_ratio}")
    entries = list(scores.items())
    flat_scores = torch.cat([score.reshape(-1) for _, score in entries])
    selected_count = max(1, min(flat_scores.numel(), int(flat_scores.numel() * drop_ratio)))
    selected_indices = torch.topk(
        flat_scores, k=selected_count, largest=False, sorted=False
    ).indices
    flat_mask = torch.zeros(flat_scores.numel(), dtype=torch.bool, device=flat_scores.device)
    flat_mask[selected_indices] = True

    masks = {}
    offset = 0
    for key, score in entries:
        size = score.numel()
        masks[key] = flat_mask[offset:offset + size].reshape(score.shape).cpu()
        offset += size
    selected_scores = flat_scores[selected_indices]
    return masks, {
        "eligible_parameters": int(flat_scores.numel()),
        "reset_parameters": int(selected_count),
        "drop_ratio_requested": drop_ratio,
        "drop_ratio_actual": float(selected_count / flat_scores.numel()),
        "selection_threshold_max": float(selected_scores.max().item()),
        "eligible_update_abs_mean": float(flat_scores.mean().item()),
    }


def _reinitialize_selected(models, masks):
    selected_by_side = {"client": 0, "server": 0}
    with torch.no_grad():
        for side, model in (("client", models[0]), ("server", models[1])):
            parameters = dict(model.named_parameters())
            for (mask_side, name), cpu_mask in masks.items():
                if mask_side != side:
                    continue
                parameter = parameters[name]
                mask = cpu_mask.to(parameter.device)
                replacement = torch.empty_like(parameter)
                if parameter.ndim > 1:
                    nn.init.kaiming_uniform_(replacement, nonlinearity="relu")
                else:
                    nn.init.uniform_(replacement, a=-0.1, b=0.1)
                parameter[mask] = replacement[mask]
                selected_by_side[side] += int(mask.sum().item())
    return selected_by_side


def _aggregate_local_pairs(local_pairs, current, mode):
    from .SFL_Unlearn_base import mode_unlearns_client, mode_unlearns_server, sfl_fedavg

    uniform = [1.0 / len(local_pairs)] * len(local_pairs)
    next_client = (
        sfl_fedavg([pair[0] for pair in local_pairs], uniform)
        if mode_unlearns_client(mode) else copy.deepcopy(current[0])
    )
    next_server = (
        sfl_fedavg([pair[1] for pair in local_pairs], uniform)
        if mode_unlearns_server(mode) else copy.deepcopy(current[1])
    )
    return next_client, next_server


def sfl_fedmemprune_unlearning_with_mode(
        all_global_client_models, all_global_server_models, client_data_loaders,
        val_loader, test_loader, FL_params, retrain_global_client_models=None,
        retrain_global_server_models=None):
    """Run a source-aligned FedMemPrune adaptation under SFL constraints."""
    from .SFL_Unlearn_base import (
        SFL_test, mode_unlearns_client,
        mode_unlearns_server, normalize_unlearning_mode, unlearning_learning_rate,
    )

    del test_loader, retrain_global_client_models, retrain_global_server_models
    if not all_global_client_models or not all_global_server_models:
        raise ValueError("FedMemPrune requires a trained Original model")

    mode = normalize_unlearning_mode(getattr(FL_params, "unlearning_mode", "joint"))
    retained_loaders, target_scope = _retained_loaders(client_data_loaders, FL_params)
    device = torch.device(
        "cuda" if bool(getattr(FL_params, "use_gpu", False))
        and bool(getattr(FL_params, "cuda_state", False)) else "cpu"
    )
    current = (
        copy.deepcopy(all_global_client_models[-1]).to(device),
        copy.deepcopy(all_global_server_models[-1]).to(device),
    )
    rounds = max(1, int(getattr(FL_params, "fedmemprune_rounds", 40)))
    local_epochs = max(1, int(getattr(FL_params, "fedmemprune_local_epochs", 3)))
    base_lr = float(getattr(FL_params, "fedmemprune_lr", 1e-4))
    if base_lr <= 0.0:
        raise ValueError(f"FedMemPrune learning rate must be positive, got {base_lr}")

    distribution = str(getattr(
        FL_params, "batch_data_distribution",
        getattr(FL_params, "data_distribution", "iid")
    )).strip().lower()
    if target_scope == "class":
        drop_ratio = float(getattr(FL_params, "fedmemprune_class_drop_ratio", 0.2))
    elif distribution == "iid":
        drop_ratio = float(getattr(FL_params, "fedmemprune_iid_drop_ratio", 0.3))
    else:
        drop_ratio = float(getattr(FL_params, "fedmemprune_noniid_drop_ratio", 0.4))

    writable = {
        "client": mode_unlearns_client(mode),
        "server": mode_unlearns_server(mode),
    }
    saved_clients, saved_servers, epochs = [], [], []
    masks = None
    selection = None
    selected_by_side = None
    started = time.perf_counter()
    location_and_reset_seconds = None

    for round_index in range(1, rounds + 1):
        learning_rate = unlearning_learning_rate(round_index, rounds, base_lr)
        local_pairs = [
            _train_local_pair(
                current[0], current[1], data_loader, mode, device,
                learning_rate, local_epochs,
            )
            for data_loader in retained_loaders
        ]
        if round_index == 1:
            scores = _average_update_scores(current, local_pairs, writable)
        current = tuple(model.to(device) for model in _aggregate_local_pairs(
            local_pairs, current, mode
        ))

        if round_index == 1:
            masks, selection = _select_redundant_masks(scores, drop_ratio)
            selected_by_side = _reinitialize_selected(current, masks)
            location_and_reset_seconds = time.perf_counter() - started
            timer = getattr(FL_params, "batch_stage_timer", None)
            if timer is not None:
                timer.switch("recovery")

        _, val_accuracy = SFL_test(current[0], current[1], val_loader, FL_params)
        saved_clients.append(copy.deepcopy(current[0]).cpu())
        saved_servers.append(copy.deepcopy(current[1]).cpu())
        epochs.append(round_index)
        print(
            f"  [FedMemPrune:{target_scope}] round {round_index}/{rounds} | "
            f"lr={learning_rate:.6g} | Val Acc={val_accuracy:.2f}%",
            flush=True,
        )

    FL_params.fedmemprune_mask_state = {
        f"{side}.{name}": mask for (side, name), mask in (masks or {}).items()
    }
    FL_params.fedmemprune_unlearning_checkpoint_count = 1
    FL_params.fedmemprune_diagnostics = {
        "protocol": "official_fedmemprune_redundant_update_reset_then_retained_finetune",
        "reference_paper": PAPER_URL,
        "reference_repository": SOURCE_URL,
        "target_scope": target_scope,
        "sfl_adaptation": (
            "rank and reset non-BatchNorm parameters jointly across writable "
            "split endpoints; frozen endpoint parameters and buffers remain unchanged"
        ),
        "distribution": distribution,
        "drop_ratio_rule": (
            "client CIFAR10 IID=0.3/non-IID=0.4 from the official notebook; "
            "class-level SFL adaptation=0.2 from the released function default"
        ),
        "optimizer": "Adam",
        "learning_rate": base_lr,
        "local_epochs": local_epochs,
        "configured_rounds": rounds,
        "official_cifar10_rounds": 30,
        "experiment_round_protocol": "fixed requested round budget (default 40)",
        "retained_client_count": len(retained_loaders),
        "selected_by_side": selected_by_side,
        "location_and_reset_seconds": float(location_and_reset_seconds or 0.0),
        **(selection or {}),
    }
    return saved_clients, saved_servers, epochs
