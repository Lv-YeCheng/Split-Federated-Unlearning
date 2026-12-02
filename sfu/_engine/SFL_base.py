# SFL_base.py
# -*- coding: utf-8 -*-
"""SplitFedV1 training and evaluation.
;; Clients train the front endpoint. The split server trains one back endpoint
per client and aggregates those replicas at the end of the round. The
federated aggregation server aggregates only the uploaded front endpoints.
;; The client keeps its activation graph while the split server works with a
detached activation and returns the cut gradient for client backpropagation.
;; Full model histories are off by default. FedEraser and FedRecovery can
store local and aggregated parameter deltas (after minus before) instead.
Set FL_params.save_global_model_history to retain full epoch checkpoints."""

import copy
import os
import pickle
import time
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.optim as optim


def safe_model_copy(model):
    """Copy a model while preserving its device when possible."""
    if model is None:
        return None
    if hasattr(torch.cuda, 'empty_cache'):
        torch.cuda.empty_cache()

    device = torch.device('cpu')
    try:
        for param in model.parameters():
            device = param.device
            break
    except Exception:
        pass

    # A deep copy preserves the configured dynamic split.
    new_model = copy.deepcopy(model)

    if device.type == 'cuda':
        new_model = new_model.to(device)

    if hasattr(torch.cuda, 'empty_cache'):
        torch.cuda.empty_cache()
    return new_model


def _get_device(FL_params):
    use_gpu = bool(getattr(FL_params, 'use_gpu', True))
    cuda_state = bool(getattr(FL_params, 'cuda_state', torch.cuda.is_available()))
    return torch.device('cuda' if use_gpu and cuda_state and torch.cuda.is_available() else 'cpu')


def _normalize_weights(weights: Optional[Sequence[float]], n: int) -> List[float]:
    if n <= 0:
        return []
    if weights is None:
        return [1.0 / n] * n
    weights = [float(w) for w in weights]
    if len(weights) != n:
        raise ValueError(f'Expected one weight per aggregated model; got {len(weights)} weights for {n} models')
    weight_sum = sum(weights)
    if abs(weight_sum) < 1e-12:
        return [1.0 / n] * n
    if abs(weight_sum - 1.0) > 1e-6:
        weights = [w / weight_sum for w in weights]
    return weights


def _select_weights_for_active_clients(client_weights, active_client_ids):
    """Select weights for the active clients and renormalize them."""
    if client_weights is None:
        return None
    active_client_ids = list(active_client_ids)
    if len(client_weights) == len(active_client_ids):
        return _normalize_weights(client_weights, len(active_client_ids))
    if active_client_ids and max(active_client_ids) < len(client_weights):
        return _normalize_weights([client_weights[i] for i in active_client_ids], len(active_client_ids))
    raise ValueError(f'Cannot match {len(client_weights)} client weights to active clients {active_client_ids}')


def _get_client_weights(FL_params, client_loaders, active_client_ids, phase='original'):
    """Read or compute aggregation weights for participating clients."""
    if getattr(FL_params, 'use_custom_weights', False):
        from .SFL_Unlearn_base import calculate_client_weights
        active_loaders = [client_loaders[i] for i in active_client_ids]
        weights = calculate_client_weights(
            FL_params,
            active_loaders,
            strategy=getattr(FL_params, 'weight_strategy', 'uniform'),
            is_training_phase=phase,
        )
        return _normalize_weights(weights, len(active_client_ids))

    if getattr(FL_params, 'client_weights', None) is not None:
        return _select_weights_for_active_clients(FL_params.client_weights, active_client_ids)

    return None


def _state_update_dict(before_model, after_model, device='cpu'):
    """Compute deltas for parameters and floating-point buffers: after minus before."""
    before_state = before_model.state_dict()
    after_state = after_model.state_dict()
    update = {}
    for key in before_state.keys():
        before_tensor = before_state[key].detach()
        after_tensor = after_state[key].detach()
        if torch.is_floating_point(before_tensor) or torch.is_floating_point(after_tensor):
            update[key] = (after_tensor.to(before_tensor.device, dtype=before_tensor.dtype) - before_tensor).to(device)
    return update


def _aggregate_update_dict(update_dicts, weights=None, device='cpu'):
    """Compute the weighted average of multiple update dictionaries."""
    if not update_dicts:
        return {}
    weights = _normalize_weights(weights, len(update_dicts))
    keys = update_dicts[0].keys()
    aggregated = {}
    for key in keys:
        base = update_dicts[0][key]
        acc = torch.zeros_like(base, dtype=base.dtype, device=base.device)
        for idx, update in enumerate(update_dicts):
            if key in update:
                acc += update[key].to(acc.device, dtype=acc.dtype) * weights[idx]
        aggregated[key] = acc.to(device)
    return aggregated


class SFLClient:
    """Client endpoint that trains only the front of the split model."""

    def __init__(self, client_id: int, client_model: nn.Module, data_loader, FL_params, device):
        self.client_id = int(client_id)
        self.model = client_model.to(device)
        self.data_loader = data_loader
        self.FL_params = FL_params
        self.device = device
        self.optimizer = optim.SGD(
            self.model.parameters(),
            lr=FL_params.local_lr,
            momentum=getattr(FL_params, 'optimizer_momentum', 0.9),
            weight_decay=getattr(FL_params, 'optimizer_weight_decay', 1e-4),
        )
        self.loss_sum = 0.0
        self.batch_count = 0

    def _client_proximal_loss(self, global_client_params=None, mu_client=0.0):
        if mu_client <= 0 or not global_client_params:
            return None
        loss = 0.0
        for name, param in self.model.named_parameters():
            if name in global_client_params:
                diff = param - global_client_params[name]
                loss = loss + torch.norm(diff, p=2) ** 2
        return (mu_client / 2.0) * loss

    def update_front_model(self, client_activations, grad_from_split_server,
                           global_client_params=None, mu_client=0.0,
                           sample_count=1):
        """Update the client endpoint with the cut gradient from the split server.
        ;; client_activations must retain the original client forward graph. The
        server computes grad_from_split_server on the detached activation."""
        self.optimizer.zero_grad(set_to_none=True)
        client_activations.backward(grad_from_split_server)

        proximal_loss = self._client_proximal_loss(global_client_params, mu_client)
        if proximal_loss is not None:
            proximal_loss.backward()

        self.optimizer.step()

    def local_train_with_split_server(self, split_server, global_client_params=None, mu_client=0.0,
                                      record_local_epoch_updates=False, global_epoch=None,
                                      local_epoch_update_recorder=None):
        """
        Run this client's local training against the split server.

        When record_local_epoch_updates=True, every local epoch produces one
        lightweight update group for this client:
            client_update = client_model_after_local_epoch - client_model_before_local_epoch
            server_update = server_model_after_local_epoch - server_model_before_local_epoch

        This is the granularity needed by SURE when alpha should be computed
        from each client's own local epochs instead of only the final local model
        after a global epoch.
        """
        self.model.train()
        total_local_epochs = int(getattr(self.FL_params, 'local_epoch', 1))
        total_local_epochs = max(1, total_local_epochs)

        for local_epoch_idx in range(total_local_epochs):
            client_before_model = None
            server_before_model = None

            if record_local_epoch_updates and local_epoch_update_recorder is not None:
                client_before_model = safe_model_copy(self.model)
                server_model_before = getattr(split_server, 'local_server_models', {}).get(self.client_id, None)
                if server_model_before is not None:
                    server_before_model = safe_model_copy(server_model_before)

            for data, target in self.data_loader:
                data = data.to(self.device)
                target = target.to(self.device)

                # Keep the client forward graph for backpropagation.
                client_activations = self.model(data)

                # Train the server endpoint and receive its cut gradient.
                task_loss, grad_for_client = split_server.train_one_batch(
                    self.client_id,
                    client_activations,
                    target,
                )

                # Backpropagate the returned gradient through the client endpoint.
                self.update_front_model(
                    client_activations,
                    grad_for_client,
                    global_client_params=global_client_params,
                    mu_client=mu_client,
                    sample_count=int(target.shape[0]),
                )

                self.loss_sum += float(task_loss)
                self.batch_count += 1

                del data, target, client_activations, grad_for_client

            if record_local_epoch_updates and local_epoch_update_recorder is not None:
                try:
                    client_update = _state_update_dict(client_before_model, self.model, device='cpu')
                    server_after_model = getattr(split_server, 'local_server_models', {}).get(self.client_id, None)
                    server_update = (
                        _state_update_dict(server_before_model, server_after_model, device='cpu')
                        if server_before_model is not None and server_after_model is not None
                        else {}
                    )
                    local_epoch_update_recorder(
                        global_epoch=int(global_epoch) if global_epoch is not None else 0,
                        local_epoch=int(local_epoch_idx + 1),
                        client_id=int(self.client_id),
                        client_update=client_update,
                        server_update=server_update,
                    )
                finally:
                    del client_before_model, server_before_model
                    if hasattr(torch.cuda, 'empty_cache'):
                        torch.cuda.empty_cache()

    def avg_loss(self):
        return self.loss_sum / self.batch_count if self.batch_count else 0.0

    def get_model_copy(self):
        return safe_model_copy(self.model)

    def cleanup(self):
        try:
            del self.optimizer
        except Exception:
            pass


class SplitServer:
    """Train and aggregate the server-side replica for each active client."""

    def __init__(self, init_global_server_model: nn.Module, active_client_ids: Sequence[int], FL_params, device,
                 global_server_model_for_prox: Optional[nn.Module] = None):
        self.active_client_ids = list(active_client_ids)
        self.FL_params = FL_params
        self.device = device
        self.criterion = nn.CrossEntropyLoss()
        self.local_server_models: Dict[int, nn.Module] = {
            client_id: safe_model_copy(init_global_server_model).to(device)
            for client_id in self.active_client_ids
        }
        self.optimizers: Dict[int, optim.Optimizer] = {
            client_id: optim.SGD(
                self.local_server_models[client_id].parameters(),
                lr=FL_params.local_lr,
                momentum=getattr(FL_params, 'optimizer_momentum', 0.9),
                weight_decay=getattr(FL_params, 'optimizer_weight_decay', 1e-4),
            )
            for client_id in self.active_client_ids
        }
        self.mu_server = float(getattr(FL_params, 'proximal_mu_server', 0.0))
        self.global_server_params = {}
        if self.mu_server > 0 and global_server_model_for_prox is not None:
            for name, param in global_server_model_for_prox.named_parameters():
                self.global_server_params[name] = param.clone().detach().to(device)
        self.loss_sum = {client_id: 0.0 for client_id in self.active_client_ids}
        self.batch_count = {client_id: 0 for client_id in self.active_client_ids}

    def _server_proximal_loss(self, server_model):
        if self.mu_server <= 0 or not self.global_server_params:
            return None
        loss = 0.0
        for name, param in server_model.named_parameters():
            if name in self.global_server_params:
                diff = param - self.global_server_params[name]
                loss = loss + torch.norm(diff, p=2) ** 2
        return (self.mu_server / 2.0) * loss

    def train_one_batch(self, client_id: int, client_activations, target):
        """Train the corresponding server replica and return the cut gradient."""
        if client_id not in self.local_server_models:
            raise KeyError(f'Client {client_id} is not active on this split server')

        server_model = self.local_server_models[client_id]
        optimizer = self.optimizers[client_id]
        server_model.train()
        optimizer.zero_grad(set_to_none=True)

        # Use a leaf tensor to compute the gradient with respect to the activation.
        server_input = client_activations.detach().requires_grad_(True)
        outputs = server_model(server_input)
        task_loss = self.criterion(outputs, target)
        proximal_loss = self._server_proximal_loss(server_model)
        task_loss.backward()

        if proximal_loss is not None:
            proximal_loss.backward()
        grad_for_client = server_input.grad.detach().clone()
        optimizer.step()

        self.loss_sum[client_id] += float(task_loss.item())
        self.batch_count[client_id] += 1
        return task_loss.item(), grad_for_client

    def get_local_server_models(self, active_client_ids: Optional[Sequence[int]] = None):
        ids = list(active_client_ids) if active_client_ids is not None else self.active_client_ids
        return [safe_model_copy(self.local_server_models[i]) for i in ids]

    def aggregate_server_models(self, client_weights=None, active_client_ids: Optional[Sequence[int]] = None):
        ids = list(active_client_ids) if active_client_ids is not None else self.active_client_ids
        local_models = [self.local_server_models[i] for i in ids]
        weights = _select_weights_for_active_clients(client_weights, ids) if client_weights is not None else None
        return _sfl_fedavg_impl(local_models, weights)

    def avg_loss(self):
        losses = []
        for client_id in self.active_client_ids:
            if self.batch_count[client_id] > 0:
                losses.append(self.loss_sum[client_id] / self.batch_count[client_id])
        return float(sum(losses) / len(losses)) if losses else 0.0

    def cleanup(self):
        try:
            for opt in self.optimizers.values():
                del opt
        except Exception:
            pass


class FederatedAggregationServer:
    """Aggregate only the client-side models uploaded by clients."""

    def aggregate_client_models(self, client_models: Sequence[nn.Module], client_weights=None): 
        return _sfl_fedavg_impl(client_models, client_weights)


def _sfl_fedavg_impl(local_models, client_weights=None):
    """Implement federated averaging."""
    if not local_models:
        return None
    weights = _normalize_weights(client_weights, len(local_models))
    avg_model = safe_model_copy(local_models[0])
    avg_state_dict = avg_model.state_dict()
    local_state_dicts = [model.state_dict() for model in local_models]

    for layer in avg_state_dict.keys():
        if torch.is_floating_point(avg_state_dict[layer]):
            avg_tensor = torch.zeros_like(avg_state_dict[layer])
            for model_idx in range(len(local_models)):
                avg_tensor += local_state_dicts[model_idx][layer].to(avg_tensor.device, dtype=avg_tensor.dtype) * weights[model_idx]
            avg_state_dict[layer] = avg_tensor
        else:
            # Do not average integer buffers such as num_batches_tracked.
            avg_state_dict[layer] = local_state_dicts[0][layer].clone()

    avg_model.load_state_dict(avg_state_dict)
    return avg_model


def sfl_fedavg(local_models, client_weights=None):
    """Expose FedAvg for older callers."""
    return _sfl_fedavg_impl(local_models, client_weights)


def _should_save_global_model_history(FL_params):
    return bool(getattr(FL_params, 'save_global_model_history', False))



def _infer_num_classes(FL_params):
    """Infer class count from the dataset, defaulting to 10."""
    if hasattr(FL_params, 'num_classes'):
        try:
            return int(getattr(FL_params, 'num_classes'))
        except (TypeError, ValueError):
            pass
    data_name = str(getattr(FL_params, 'data_name', '')).lower()
    num_classes_map = {
        'adult': 2,
        'purchase': 2,
        'mnist': 10,
        'fashion_mnist': 10,
        'cifar10': 10,
    }
    return num_classes_map.get(data_name, 10)


def _normalize_class_accuracy_dict(class_accuracies, num_classes=10):
    """Normalize class accuracies to a mapping from integer class IDs to floats."""
    normalized = {}
    if not isinstance(class_accuracies, dict):
        return normalized
    for key, value in class_accuracies.items():
        try:
            class_idx = int(key)
        except (TypeError, ValueError):
            continue
        if not (0 <= class_idx < int(num_classes)):
            continue
        try:
            normalized[class_idx] = float(value)
        except (TypeError, ValueError):
            normalized[class_idx] = 0.0
    return normalized


def _evaluate_with_class_metrics(client_model, server_model, loader, FL_params):
    """Evaluate aggregate metrics and optionally include per-class accuracy."""
    if bool(getattr(FL_params, 'show_class_acc', True)):
        num_classes = _infer_num_classes(FL_params)
        loss, acc, class_accuracies = SFL_test_per_class(
            client_model, server_model, loader, FL_params, num_classes=num_classes
        )
        return loss, acc, _normalize_class_accuracy_dict(class_accuracies, num_classes)

    loss, acc = SFL_test(client_model, server_model, loader, FL_params)
    return loss, acc, {}


def _get_forget_class_accuracy(class_accuracies, FL_params):
    """Return forgotten-class accuracy, or zero when there is no forgotten class."""
    try:
        forget_class = int(getattr(FL_params, 'forget_class', -1))
    except (TypeError, ValueError):
        forget_class = -1
    if forget_class < 0:
        return 0.0
    return float(class_accuracies.get(forget_class, 0.0))


def _should_evaluate_epoch_security_metrics(FL_params, phase):
    """Decide whether to evaluate privacy metrics after each epoch.
    ;; By default Original skips per-epoch evaluation because it precedes
    MIA fitting. Retrained evaluates per epoch using the fitted MIA model.
    Only numeric metrics are recorded, not historical models."""
    attack_model = getattr(FL_params, 'epoch_attack_model', None)
    if attack_model is None:
        return False

    phase = str(phase).lower()
    if phase == 'retrain':
        return bool(getattr(FL_params, 'eval_retrain_mia_each_epoch', True))
    if phase == 'original':
        return bool(getattr(FL_params, 'eval_original_mia_each_epoch', False))
    return bool(getattr(FL_params, 'eval_epoch_mia_each_epoch', False))


def _evaluate_epoch_security_metrics(client_model, server_model, client_loaders, eval_loader, FL_params, phase='retrain'):
    """Compute per-epoch privacy metrics without keeping model history.
    ;; Merge precision, recall, accuracy, F1, ROC-AUC, information leakage,
    and output entropy into epoch_metrics."""
    metrics = {
        'MIA_Precision': 0.0,
        'MIA_Recall': 0.0,
        'MIA_Accuracy': 0.0,
        'MIA_F1_Score': 0.0,
        'MIA_AUC_ROC': 0.0,
        'Info_Leakage_Risk': 0.0,
        'Output_Entropy': 0.0,
    }

    if not _should_evaluate_epoch_security_metrics(FL_params, phase):
        return metrics

    attack_model = getattr(FL_params, 'epoch_attack_model', None)

    try:
        from .membership_inference import sfl_attack, evaluate_sfl_privacy
    except Exception as import_error:
        print(f"Warning: could not import privacy metrics; recording zeros for this epoch: {import_error}")
        return metrics

    try:
        mia_precision, mia_recall, mia_accuracy, mia_f1, mia_auc = sfl_attack(
            client_model, server_model, attack_model,
            client_loaders, eval_loader, FL_params
        )
        metrics.update({
            'MIA_Precision': float(mia_precision),
            'MIA_Recall': float(mia_recall),
            'MIA_Accuracy': float(mia_accuracy),
            'MIA_F1_Score': float(mia_f1),
            'MIA_AUC_ROC': float(mia_auc),
        })
    except Exception as mia_error:
        print(f"Warning: MIA evaluation failed; recording zeros for this epoch: {mia_error}")

    try:
        privacy_metrics = evaluate_sfl_privacy(
            client_model, server_model,
            client_loaders, eval_loader, FL_params
        )
        metrics['Info_Leakage_Risk'] = float(privacy_metrics.get('info_leakage_risk', 0.0))
        metrics['Output_Entropy'] = float(privacy_metrics.get('output_entropy', 0.0))
    except Exception as privacy_error:
        print(f"Warning: privacy evaluation failed; recording zeros for this epoch: {privacy_error}")

    return metrics


def _should_record_update_history(FL_params):
    """
    Whether to keep lightweight per-epoch parameter update history.

    FedEraser/FedRecovery still require persistent history. SURE can instead
    consume each local epoch online and retain only causal feature states plus R;
    the legacy offline path remains available when sure_online_alpha=False.
    """
    algorithm = str(getattr(FL_params, 'unlearning_algorithm', '')).lower()
    online_sure = (
        algorithm in ('not', 'sure')
        and bool(getattr(FL_params, 'use_history_alpha', False))
        and bool(getattr(FL_params, 'sure_online_alpha', False))
    )
    if online_sure and not bool(getattr(FL_params, 'sure_keep_update_history', False)):
        # Online SURE retains per-client feature state and R, not raw updates from earlier rounds.
        return False

    if hasattr(FL_params, 'save_unlearning_update_history'):
        return bool(FL_params.save_unlearning_update_history)

    if algorithm in {'federaser', 'fedrecovery'}:
        return True

    alpha_source = str(getattr(FL_params, 'sure_alpha_source', 'temporal_beta_local_epoch_update_history')).strip().lower()
    if algorithm in ('not', 'sure') and bool(getattr(FL_params, 'use_history_alpha', False)):
        return alpha_source in {
            'temporal_beta_local_epoch_update_history',
            'forget_client_temporal_beta_local_epoch_update_history',
            'client_temporal_beta_local_epoch_update_history',
            'temporal_local_epoch_update_history',
            'client_temporal_update_history',
            'forget_client_local_epoch_update_history',
            'client_local_epoch_update_history',
            'local_epoch_update_history',
            'local_epoch',
            'forget_client_update_history',
            'client_update_history',
            'forget_client',
        }

    return False


def _empty_update_history():
    return {
        'federated_aggregation_server': {
            # One entry per global epoch; each item contains all clients' final local update in that global epoch.
            'client_update_history': [],
            # One entry per client per local epoch; used by SURE per-client local-epoch alpha.
            'client_local_epoch_update_history': [],
            'aggregated_client_update_history': [],
            'aggregation_weight_history': [],
            # Keep compatibility keys without holding on to model objects.
            'local_client_models_history': [],
            'global_client_model_history': [],
        },
        'split_server': {
            # One entry per global epoch; each item contains all clients' final server-side update in that global epoch.
            'server_update_history': [],
            # One entry per client per local epoch; used by SURE per-client local-epoch alpha.
            'server_local_epoch_update_history': [],
            'aggregated_server_update_history': [],
            # Keep compatibility keys without holding on to model objects.
            'local_server_models_history': [],
            'global_server_model_history': [],
        },
    }


def _append_epoch_update_history(update_history, epoch, active_client_ids, selected_weights,
                                 reference_global_client_model, reference_global_server_model,
                                 local_client_models, local_server_models,
                                 aggregated_client_model, aggregated_server_model):
    client_updates = [
        _state_update_dict(reference_global_client_model, model, device='cpu')
        for model in local_client_models
    ]
    server_updates = [
        _state_update_dict(reference_global_server_model, model, device='cpu')
        for model in local_server_models
    ]
    aggregated_client_update = _state_update_dict(reference_global_client_model, aggregated_client_model, device='cpu')
    aggregated_server_update = _state_update_dict(reference_global_server_model, aggregated_server_model, device='cpu')

    fa = update_history['federated_aggregation_server']
    ss = update_history['split_server']

    common = {
        'epoch': int(epoch),
        'active_client_ids': list(active_client_ids),
        'client_weights': list(selected_weights) if selected_weights is not None else None,
    }
    fa['client_update_history'].append({**common, 'client_updates': client_updates})
    fa['aggregated_client_update_history'].append({**common, 'aggregated_client_update': aggregated_client_update})
    fa['aggregation_weight_history'].append(common.copy())

    ss['server_update_history'].append({**common, 'server_updates': server_updates})
    ss['aggregated_server_update_history'].append({**common, 'aggregated_server_update': aggregated_server_update})


def _append_local_epoch_update_history(update_history, epoch, local_epoch, client_id,
                                       active_client_ids, selected_weights,
                                       client_update=None, server_update=None):
    """Append one client's one-local-epoch update to the lightweight history.

    This records the true local-epoch granularity: for every global epoch, every
    participating client contributes local_epoch=1..FL_params.local_epoch update
    groups for both the client-side and the corresponding split-server-side model.
    """
    if not update_history:
        return

    common = {
        'epoch': int(epoch),
        'local_epoch': int(local_epoch),
        'client_id': int(client_id),
        'active_client_ids': list(active_client_ids),
        'client_weights': list(selected_weights) if selected_weights is not None else None,
    }

    fa = update_history['federated_aggregation_server']
    ss = update_history['split_server']

    if client_update is not None:
        fa.setdefault('client_local_epoch_update_history', []).append({
            **common,
            'client_update': copy.deepcopy(client_update),
        })

    if server_update is not None:
        ss.setdefault('server_local_epoch_update_history', []).append({
            **common,
            'server_update': copy.deepcopy(server_update),
        })


def _run_sfl_one_global_epoch(global_client_model, global_server_model,
                              client_loaders, FL_params, active_client_ids,
                              client_weights=None, phase='original',
                               record_update_history=False, epoch=None,
                               collect_local_epoch_updates=False,
                               sure_online_update_consumer=None):
    """Run one global SFL training round."""
    device = _get_device(FL_params)
    active_client_ids = list(active_client_ids)
    selected_weights = _select_weights_for_active_clients(client_weights, active_client_ids) if client_weights is not None else None

    # Client reference parameters for FedProx.
    mu_client = float(getattr(FL_params, 'proximal_mu_client', 0.0))
    global_client_params = {}
    global_client_for_prox = safe_model_copy(global_client_model).to(device)
    global_server_for_prox = safe_model_copy(global_server_model).to(device)
    if mu_client > 0:
        for name, param in global_client_for_prox.named_parameters():
            global_client_params[name] = param.clone().detach().to(device)

    # Initialize the protocol roles.
    split_server = SplitServer(
        init_global_server_model=global_server_model,
        active_client_ids=active_client_ids,
        FL_params=FL_params,
        device=device,
        global_server_model_for_prox=global_server_for_prox,
    )
    clients = [
        SFLClient(
            client_id=client_id,
            client_model=safe_model_copy(global_client_model),
            data_loader=client_loaders[client_id],
            FL_params=FL_params,
            device=device,
        )
        for client_id in active_client_ids
    ]

    # Train each endpoint locally and pass cut gradients back to clients.
    local_train_start = time.time()
    local_epoch_update_records = []

    def _record_local_epoch_update(global_epoch, local_epoch, client_id, client_update, server_update):
        local_epoch_update_records.append({
            'global_epoch': int(global_epoch),
            'local_epoch': int(local_epoch),
            'client_id': int(client_id),
            'client_update': client_update,
            'server_update': server_update,
        })

    should_collect_local_updates = bool(record_update_history or collect_local_epoch_updates)
    for client in clients:
        record_start = len(local_epoch_update_records)
        client.local_train_with_split_server(
            split_server,
            global_client_params=global_client_params,
            mu_client=mu_client,
            record_local_epoch_updates=should_collect_local_updates,
            global_epoch=epoch if epoch is not None else 0,
            local_epoch_update_recorder=_record_local_epoch_update if should_collect_local_updates else None,
        )
        if callable(sure_online_update_consumer):
            # Consume one client's complete local-epoch sequence immediately.
            # The client's exact final local models are still available here,
            # so theta-/theta+ can be reconstructed without retaining history.
            client_records = local_epoch_update_records[record_start:]
            local_server_model = split_server.local_server_models.get(client.client_id)
            sure_online_update_consumer(
                FL_params,
                client_records,
                client.model,
                local_server_model,
                epoch if epoch is not None else 0,
            )
            if not record_update_history:
                del local_epoch_update_records[record_start:]
    local_train_time = time.time() - local_train_start

    # Aggregate the client and server endpoints separately.
    aggregation_start = time.time()
    fed_agg_server = FederatedAggregationServer()
    local_client_models = [client.get_model_copy() for client in clients]
    local_server_models = split_server.get_local_server_models(active_client_ids)
    aggregated_client_model = fed_agg_server.aggregate_client_models(local_client_models, selected_weights)
    aggregated_server_model = split_server.aggregate_server_models(selected_weights, active_client_ids)
    aggregation_time = time.time() - aggregation_start

    update_history = None
    if record_update_history:
        update_history = _empty_update_history()
        _append_epoch_update_history(
            update_history=update_history,
            epoch=epoch if epoch is not None else 0,
            active_client_ids=active_client_ids,
            selected_weights=selected_weights,
            reference_global_client_model=global_client_model,
            reference_global_server_model=global_server_model,
            local_client_models=local_client_models,
            local_server_models=local_server_models,
            aggregated_client_model=aggregated_client_model,
            aggregated_server_model=aggregated_server_model,
        )
        for rec in local_epoch_update_records:
            _append_local_epoch_update_history(
                update_history=update_history,
                epoch=rec.get('global_epoch', epoch if epoch is not None else 0),
                local_epoch=rec.get('local_epoch', 0),
                client_id=rec.get('client_id', -1),
                active_client_ids=active_client_ids,
                selected_weights=selected_weights,
                client_update=rec.get('client_update'),
                server_update=rec.get('server_update'),
            )

    avg_client_loss = float(sum(client.avg_loss() for client in clients) / len(clients)) if clients else 0.0
    avg_server_loss = split_server.avg_loss()

    for client in clients:
        client.cleanup()
    split_server.cleanup()
    del global_client_for_prox, global_server_for_prox
    if hasattr(torch.cuda, 'empty_cache'):
        torch.cuda.empty_cache()

    return {
        'global_client_model': aggregated_client_model,
        'global_server_model': aggregated_server_model,
        'local_client_models': local_client_models,
        'local_server_models': local_server_models,
        'active_client_ids': active_client_ids,
        'client_weights': selected_weights,
        'update_history': update_history,
        # Release these records after updating the server state for the round.
        'local_epoch_update_records': local_epoch_update_records,
        'avg_client_loss': avg_client_loss,
        'avg_server_loss': avg_server_loss,
        'timing': {
            'local_train_time': local_train_time,
            'aggregation_time': aggregation_time,
        },
    }


def _merge_update_histories(target, source):
    if not source:
        return target
    if not target:
        target = _empty_update_history()
    for role_name, role_data in source.items():
        target.setdefault(role_name, {})
        for key, value in role_data.items():
            target[role_name].setdefault(key, [])
            target[role_name][key].extend(value)
    return target


def sfl_local_train_once(client_model, server_model, data_loader, FL_params, device,
                         global_client_model=None, global_server_model=None):
    """Run legacy single-client training with cut-gradient backpropagation.
    ;; Backpropagate through the original client activation graph so the
    client model parameters are updated."""
    if hasattr(torch.cuda, 'empty_cache'):
        torch.cuda.empty_cache()

    client_model.train()
    server_model.train()
    client_model.to(device)
    server_model.to(device)

    client_optimizer = optim.SGD(client_model.parameters(), lr=FL_params.local_lr, momentum=getattr(FL_params, 'optimizer_momentum', 0.9), weight_decay=getattr(FL_params, 'optimizer_weight_decay', 1e-4))
    server_optimizer = optim.SGD(server_model.parameters(), lr=FL_params.local_lr, momentum=getattr(FL_params, 'optimizer_momentum', 0.9), weight_decay=getattr(FL_params, 'optimizer_weight_decay', 1e-4))
    criterion = nn.CrossEntropyLoss()

    mu_client = float(getattr(FL_params, 'proximal_mu_client', 0.0))
    mu_server = float(getattr(FL_params, 'proximal_mu_server', 0.0))
    global_client_params = {}
    global_server_params = {}

    if mu_client > 0 and global_client_model is not None:
        for name, param in global_client_model.named_parameters():
            global_client_params[name] = param.clone().detach().to(device)
    if mu_server > 0 and global_server_model is not None:
        for name, param in global_server_model.named_parameters():
            global_server_params[name] = param.clone().detach().to(device)

    total_loss_value = 0.0
    batch_count = 0

    for _ in range(FL_params.local_epoch):
        for data, target in data_loader:
            data, target = data.to(device), target.to(device)

            client_optimizer.zero_grad(set_to_none=True)
            server_optimizer.zero_grad(set_to_none=True)

            # Run the client forward pass without detaching its graph.
            client_activations = client_model(data)

            # Run the server on the received activation values.
            server_input = client_activations.detach().requires_grad_(True)
            outputs = server_model(server_input)
            task_loss = criterion(outputs, target)
            server_loss = task_loss

            if mu_server > 0 and global_server_params:
                server_reg = 0.0
                for name, param in server_model.named_parameters():
                    if name in global_server_params:
                        diff = param - global_server_params[name]
                        server_reg = server_reg + torch.norm(diff, p=2) ** 2
                server_loss = server_loss + (mu_server / 2.0) * server_reg

            server_loss.backward()
            grad_to_client = server_input.grad.detach().clone()
            server_optimizer.step()

            # Update the client with the gradient returned by the server.
            client_activations.backward(grad_to_client)
            if mu_client > 0 and global_client_params:
                client_reg = 0.0
                for name, param in client_model.named_parameters():
                    if name in global_client_params:
                        diff = param - global_client_params[name]
                        client_reg = client_reg + torch.norm(diff, p=2) ** 2
                ((mu_client / 2.0) * client_reg).backward()
            client_optimizer.step()

            total_loss_value += float(task_loss.item())
            batch_count += 1

            del data, target, client_activations, server_input, outputs, grad_to_client

    avg_loss = total_loss_value / batch_count if batch_count else 0.0
    del client_optimizer, server_optimizer
    if hasattr(torch.cuda, 'empty_cache'):
        torch.cuda.empty_cache()
    return avg_loss, avg_loss


def SFL_test(client_model, server_model, test_loader, FL_params):
    timer = getattr(FL_params, 'batch_stage_timer', None)
    if timer is not None:
        with timer.exclude():
            return _sfl_test_impl(client_model, server_model, test_loader, FL_params)
    return _sfl_test_impl(client_model, server_model, test_loader, FL_params)


def _sfl_test_impl(client_model, server_model, test_loader, FL_params):
    """Evaluate the split model."""
    device = _get_device(FL_params)
    client_model.eval()
    server_model.eval()
    client_model.to(device)
    server_model.to(device)

    criterion = nn.CrossEntropyLoss()
    test_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            activations = client_model(data)
            outputs = server_model(activations)
            test_loss += criterion(outputs, target).item()
            _, predicted = outputs.max(1)
            correct += predicted.eq(target).sum().item()
            total += target.size(0)

    test_loss = test_loss / len(test_loader) if len(test_loader) > 0 else 0.0
    test_acc = 100.0 * correct / total if total > 0 else 0.0
    return test_loss, test_acc


def _train_loop_common(init_global_client_model, init_global_server_model,
                       client_loaders, val_loader, test_loader, FL_params,
                       save_best_model=True, model_save_dir='./saved_models',
                       time_logger=None, phase='original', exclude_forget_client=False,
                       sure_online_callbacks=None):
    if save_best_model and model_save_dir:
        os.makedirs(model_save_dir, exist_ok=True)

    save_history = _should_save_global_model_history(FL_params)
    record_update_history = _should_record_update_history(FL_params) and phase == 'original'
    sure_online_callbacks = sure_online_callbacks or {}
    online_sure = (
        phase == 'original'
        and bool(getattr(FL_params, 'use_history_alpha', False))
        and bool(getattr(FL_params, 'sure_online_alpha', False))
        and callable(sure_online_callbacks.get('initialize'))
        and callable(sure_online_callbacks.get('update'))
        and callable(sure_online_callbacks.get('finalize'))
    )
    sure_importance_method = str(
        getattr(FL_params, 'sure_importance_method', 'legacy_temporal_features')
    ).strip().lower().replace('-', '_')
    fisher_enabled = (
        online_sure
        and sure_importance_method in {'online_fisher', 'fisher'}
    )
    if fisher_enabled:
        from .SFL_Unlearn_base import _sure_fisher_importance_mode
        _sure_fisher_importance_mode(FL_params)
    final_model_fisher = fisher_enabled

    global_client_model = safe_model_copy(init_global_client_model)
    global_server_model = safe_model_copy(init_global_server_model)

    all_global_client_models = [safe_model_copy(global_client_model)] if save_history else []
    all_global_server_models = [safe_model_copy(global_server_model)] if save_history else []
    update_history = _empty_update_history() if record_update_history else None

    if online_sure:
        planned_client_ids = []
        for client_id in range(FL_params.N_client):
            if exclude_forget_client and client_id == getattr(FL_params, 'forget_client_idx', -1):
                continue
            if getattr(FL_params, 'if_unlearning', False) and client_id == getattr(FL_params, 'forget_client_idx', -1):
                continue
            planned_client_ids.append(client_id)
        # Original training uses the same clients each round, so each Tc is known in advance.
        planned_rounds_by_client = {
            int(client_id): int(FL_params.global_epoch) for client_id in planned_client_ids
        }
        sure_online_callbacks['initialize'](FL_params, planned_rounds_by_client)
        if final_model_fisher:
            print(
                'SURE final-model R: Fisher accumulation is deferred until the '
                'best Original model has been selected.'
            )
        else:
            print(
                'SURE online R: enabled; using the legacy temporal-feature path '
                'and releasing each client\'s raw local updates immediately.'
            )

    validation_accuracies = []
    epoch_metrics = []

    # Time the initial validation and test passes separately.
    # Collect per-class accuracy now so reports can include it
    # even without saving historical Original or Retrained models.
    initial_validation_start = time.time()
    init_val_loss, init_val_acc, init_val_class_accuracies = _evaluate_with_class_metrics(
        global_client_model, global_server_model, val_loader, FL_params
    )
    initial_validation_time = time.time() - initial_validation_start

    initial_test_start = time.time()
    init_test_loss, init_test_acc, init_test_class_accuracies = _evaluate_with_class_metrics(
        global_client_model, global_server_model, test_loader, FL_params
    )
    initial_test_time = time.time() - initial_test_start

    init_security_metrics = _evaluate_epoch_security_metrics(
        global_client_model, global_server_model, client_loaders, val_loader, FL_params, phase=phase
    )

    validation_accuracies.append((0, init_val_acc))
    epoch_metrics.append({
        'epoch': 0,
        'val_loss': init_val_loss,
        'val_acc': init_val_acc,
        'test_loss': init_test_loss,
        'test_acc': init_test_acc,
        'val_class_accuracies': init_val_class_accuracies,
        'test_class_accuracies': init_test_class_accuracies,
        'forget_class_acc': _get_forget_class_accuracy(init_val_class_accuracies, FL_params),
        'test_forget_class_acc': _get_forget_class_accuracy(init_test_class_accuracies, FL_params),
        'local_train_time': 0.0,
        'aggregation_time': 0.0,
        'validation_time': initial_validation_time,
        'test_time': initial_test_time,
        'avg_client_loss': 0.0,
        'avg_server_loss': 0.0,
        **init_security_metrics,
    })

    best_val_acc = init_val_acc
    best_epoch = 0
    best_test_acc = init_test_acc
    best_client_model = safe_model_copy(global_client_model)
    best_server_model = safe_model_copy(global_server_model)

    print(f'Initial Model - Validation Acc: {init_val_acc:.2f}%, Test Acc: {init_test_acc:.2f}%')

    train_start_time = time.time()
    epoch_times = []
    local_train_times = []
    aggregation_times = []
    validation_times = [initial_validation_time]
    test_times = [initial_test_time]

    for epoch in range(FL_params.global_epoch):
        epoch_no = epoch + 1
        epoch_start = time.time()
        title = 'SFL Global Training Epoch' if phase == 'original' else 'SFL Retrain Global Epoch'
        print(f'\n{title} {epoch_no}/{FL_params.global_epoch}')

        active_client_ids = []
        for i in range(FL_params.N_client):
            if exclude_forget_client and i == getattr(FL_params, 'forget_client_idx', -1):
                continue
            if getattr(FL_params, 'if_unlearning', False) and phase == 'original' and i == getattr(FL_params, 'forget_client_idx', -1):
                continue
            active_client_ids.append(i)

        client_weights = _get_client_weights(FL_params, client_loaders, active_client_ids, phase=phase)
        epoch_result = _run_sfl_one_global_epoch(
            global_client_model=global_client_model,
            global_server_model=global_server_model,
            client_loaders=client_loaders,
            FL_params=FL_params,
            active_client_ids=active_client_ids,
            client_weights=client_weights,
            phase=phase,
            record_update_history=record_update_history,
            epoch=epoch_no,
            collect_local_epoch_updates=online_sure and not fisher_enabled,
            sure_online_update_consumer=(
                sure_online_callbacks.get('update')
                if online_sure and not fisher_enabled else None
            ),
        )

        global_client_model = epoch_result['global_client_model']
        global_server_model = epoch_result['global_server_model']

        if online_sure:
            # Each client was consumed immediately after its local epochs; no
            # raw local update survives the global epoch in the online path.
            epoch_result['local_epoch_update_records'] = []

        local_train_time = epoch_result['timing']['local_train_time']
        aggregation_time = epoch_result['timing']['aggregation_time']
        local_train_times.append(local_train_time)
        aggregation_times.append(aggregation_time)

        if record_update_history:
            update_history = _merge_update_histories(update_history, epoch_result.get('update_history'))

        if save_history:
            all_global_client_models.append(safe_model_copy(global_client_model))
            all_global_server_models.append(safe_model_copy(global_server_model))
            if getattr(FL_params, 'history_on_cpu', False):
                all_global_client_models[-1].cpu()
                all_global_server_models[-1].cpu()

        validation_start = time.time()
        val_loss, val_acc, val_class_accuracies = _evaluate_with_class_metrics(
            global_client_model, global_server_model, val_loader, FL_params
        )
        validation_time = time.time() - validation_start
        validation_times.append(validation_time)
        validation_accuracies.append((epoch_no, val_acc))

        test_start = time.time()
        test_loss, test_acc, test_class_accuracies = _evaluate_with_class_metrics(
            global_client_model, global_server_model, test_loader, FL_params
        )
        test_time = time.time() - test_start
        test_times.append(test_time)

        security_start = time.time()
        epoch_security_metrics = _evaluate_epoch_security_metrics(
            global_client_model, global_server_model, client_loaders, val_loader, FL_params, phase=phase
        )
        security_time = time.time() - security_start

        epoch_duration = time.time() - epoch_start
        epoch_times.append(epoch_duration)

        epoch_metrics.append({
            'epoch': epoch_no,
            'val_loss': val_loss,
            'val_acc': val_acc,
            'test_loss': test_loss,
            'test_acc': test_acc,
            'val_class_accuracies': val_class_accuracies,
            'test_class_accuracies': test_class_accuracies,
            'forget_class_acc': _get_forget_class_accuracy(val_class_accuracies, FL_params),
            'test_forget_class_acc': _get_forget_class_accuracy(test_class_accuracies, FL_params),
            'local_train_time': local_train_time,
            'aggregation_time': aggregation_time,
            'validation_time': validation_time,
            'test_time': test_time,
            'epoch_time': epoch_duration,
            'avg_client_loss': epoch_result['avg_client_loss'],
            'avg_server_loss': epoch_result['avg_server_loss'],
            'active_client_ids': list(active_client_ids),
            'security_time': security_time,
            **epoch_security_metrics,
        })

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch_no
            best_test_acc = test_acc
            best_client_model = safe_model_copy(global_client_model)
            best_server_model = safe_model_copy(global_server_model)
            print(f'New best validation accuracy: {best_val_acc:.2f}% (epoch {best_epoch})')

        if time_logger is not None:
            prefix = 'original' if phase == 'original' else 'retrain'
            time_logger.record_duration(f'{prefix}_epoch_{epoch_no}_local_train', local_train_time)
            time_logger.record_duration(f'{prefix}_epoch_{epoch_no}_aggregation', aggregation_time)
            time_logger.record_duration(f'{prefix}_epoch_{epoch_no}_validation', validation_time)
            time_logger.record_duration(f'{prefix}_epoch_{epoch_no}_test', test_time)
            time_logger.record_duration(f'{prefix}_epoch_{epoch_no}_security', security_time)
            time_logger.record_duration(f'{prefix}_epoch_{epoch_no}_total', epoch_duration)

        print(f'  Validation Loss: {val_loss:.4f}, Validation Acc: {val_acc:.2f}%')
        print(f'  Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%')
        if _should_evaluate_epoch_security_metrics(FL_params, phase):
            print(f"  MIA Precision: {epoch_security_metrics.get('MIA_Precision', 0.0):.4f}, "
                  f"MIA Recall: {epoch_security_metrics.get('MIA_Recall', 0.0):.4f}, "
                  f"Output Entropy: {epoch_security_metrics.get('Output_Entropy', 0.0):.4f}")
        print(f"  Avg Client Loss: {epoch_result['avg_client_loss']:.4f}, Avg SplitServer Loss: {epoch_result['avg_server_loss']:.4f}")
        print(f'Timing: local training {local_train_time:.2f}s, aggregation {aggregation_time:.2f}s, '
              f'validation {validation_time:.2f}s, test {test_time:.2f}s, total {epoch_duration:.2f}s')

    wall_clock_time = time.time() - train_start_time

    sure_online_R = None
    if online_sure:
        if final_model_fisher:
            sure_online_R = sure_online_callbacks['finalize'](
                FL_params,
                best_client_model,
                best_server_model,
                client_loaders=client_loaders,
            )
        else:
            sure_online_R = sure_online_callbacks['finalize'](
                FL_params,
                best_client_model,
                best_server_model,
            )

    model_save_start = time.time()
    if save_best_model and best_client_model is not None and best_server_model is not None:
        model_info = {
            'epoch': best_epoch,
            'val_accuracy': best_val_acc,
            'test_accuracy': best_test_acc,
            'client_model': best_client_model,
            'server_model': best_server_model,
            'validation_accuracies': validation_accuracies,
            'epoch_metrics': epoch_metrics,
            'sure_online_R': sure_online_R,
            'config': {
                'dataset': getattr(FL_params, 'data_name', 'unknown'),
                'global_epochs': getattr(FL_params, 'global_epoch', None),
                'num_clients': getattr(FL_params, 'N_client', None),
                'phase': phase,
            },
        }
        timestamp = time.strftime('%Y%m%d_%H%M%S')
        model_filename = f"best_{'original' if phase == 'original' else 'retrained'}_model_{timestamp}.pkl"
        model_path = os.path.join(model_save_dir, model_filename)
        with open(model_path, 'wb') as f:
            pickle.dump(model_info, f)
        model_save_time = time.time() - model_save_start
        print(f'\nSaved the best validation checkpoint to: {model_path}')
        print(f'Best epoch: {best_epoch}, validation: {best_val_acc:.2f}%, test: {best_test_acc:.2f}%')
    else:
        model_save_time = 0.0

    final_client_model = safe_model_copy(global_client_model)
    final_server_model = safe_model_copy(global_server_model)

    pure_training_time = sum(local_train_times) + sum(aggregation_times)
    validation_total_time = sum(validation_times)
    test_total_time = sum(test_times)
    avg_epoch_time = sum(epoch_times) / len(epoch_times) if epoch_times else 0.0
    avg_local_train_time = sum(local_train_times) / len(local_train_times) if local_train_times else 0.0
    avg_aggregation_time = sum(aggregation_times) / len(aggregation_times) if aggregation_times else 0.0
    avg_validation_time = sum(validation_times[1:]) / max(len(validation_times) - 1, 1) if len(validation_times) > 1 else validation_times[0]
    avg_test_time = sum(test_times[1:]) / max(len(test_times) - 1, 1) if len(test_times) > 1 else test_times[0]
    avg_training_epoch_time = pure_training_time / len(epoch_times) if epoch_times else 0.0

    print(f'\n{phase} training complete.')
    print(f'Best validation epoch: {best_epoch}, validation accuracy: {best_val_acc:.2f}%, test accuracy: {best_test_acc:.2f}%')
    print(f'Model history: {"enabled" if save_history else "disabled"}')
    print('Epoch metrics: enabled (retained even without model history)')
    print(f'Parameter update history: {"enabled" if record_update_history else "disabled"}')

    common_result = {
        'all_global_client_models': all_global_client_models,
        'all_global_server_models': all_global_server_models,
        'best_model': {
            'epoch': best_epoch,
            'val_accuracy': best_val_acc,
            'test_accuracy': best_test_acc,
            'client': best_client_model,
            'server': best_server_model,
        },
        'final_model': {
            'client': final_client_model,
            'server': final_server_model,
        },
        'validation_accuracies': validation_accuracies,
        'epoch_metrics': epoch_metrics,
        'update_history': update_history,
        'role_history': update_history,
        'sure_online_R': sure_online_R,
        'training_time': pure_training_time,
        'training_wall_clock_time': wall_clock_time,
        'avg_epoch_time': avg_epoch_time,
        'avg_training_epoch_time': avg_training_epoch_time,
        'time_breakdown': {
            'epoch_times': epoch_times,
            'local_train_times': local_train_times,
            'aggregation_times': aggregation_times,
            'validation_times': validation_times,
            'test_times': test_times,
            'initial_validation_time': initial_validation_time,
            'initial_test_time': initial_test_time,
            'training_total_time': sum(local_train_times),
            'aggregation_total_time': sum(aggregation_times),
            'validation_total_time': validation_total_time,
            'test_total_time': test_total_time,
            'model_save_time': model_save_time,
            'final_test_time': 0.0,
            'pure_training_time': pure_training_time,
            'wall_clock_time': wall_clock_time,
        },
        'avg_times': {
            'local_train': avg_local_train_time,
            'aggregation': avg_aggregation_time,
            'validation': avg_validation_time,
            'test': avg_test_time,
            'epoch': avg_epoch_time,
            'training_epoch': avg_training_epoch_time,
        },
    }
    return common_result


def SFL_Train(init_global_client_model, init_global_server_model,
              client_loaders, val_loader, test_loader, FL_params,
              save_best_model=True, model_save_dir='./saved_models',
              time_logger=None, sure_online_callbacks=None):
    print('\n' + '#' * 5 + '  SFL Initial Training Start  ' + '#' * 5)
    print('Clients train the front endpoint; the split server trains and aggregates the back endpoint; the federated server aggregates only the front endpoints.')
    return _train_loop_common(
        init_global_client_model, init_global_server_model,
        client_loaders, val_loader, test_loader, FL_params,
        save_best_model=save_best_model,
        model_save_dir=model_save_dir,
        time_logger=time_logger,
        phase='original',
        exclude_forget_client=False,
        sure_online_callbacks=sure_online_callbacks,
    )


def SFL_Retrain(init_global_client_model, init_global_server_model,
                client_loaders, val_loader, test_loader, FL_params,
                save_best_model=True, model_save_dir='./saved_models'):
    print('\n' + '#' * 5 + '  SFL Retraining Start  ' + '#' * 5)
    print(f'Retraining from scratch without client {FL_params.forget_client_idx}')
    result = _train_loop_common(
        init_global_client_model, init_global_server_model,
        client_loaders, val_loader, test_loader, FL_params,
        save_best_model=save_best_model,
        model_save_dir=model_save_dir,
        time_logger=None,
        phase='retrain',
        exclude_forget_client=True,
    )
    # Preserve fields for legacy callers.
    result['all_models'] = {
        'client': result.get('all_global_client_models', []),
        'server': result.get('all_global_server_models', []),
    }
    result['retrain_time'] = result.get('training_time', 0.0)
    result['retrain_wall_clock_time'] = result.get('training_wall_clock_time', 0.0)
    return result


def SFL_global_train_once(global_client_model, global_server_model,
                          client_loaders, val_loader, FL_params,
                          skip_forget_client=True, client_weights=None):
    """Run a legacy global SFL round and return the local client and server models."""
    active_client_ids = []
    for client_idx in range(FL_params.N_client):
        if skip_forget_client and getattr(FL_params, 'forget_client_idx', -1) == client_idx:
            continue
        active_client_ids.append(client_idx)

    if client_weights is None:
        client_weights = _get_client_weights(FL_params, client_loaders, active_client_ids, phase='global_train_once')

    result = _run_sfl_one_global_epoch(
        global_client_model=global_client_model,
        global_server_model=global_server_model,
        client_loaders=client_loaders,
        FL_params=FL_params,
        active_client_ids=active_client_ids,
        client_weights=client_weights,
        phase='global_train_once',
        record_update_history=False,
        epoch=None,
    )

    if val_loader is not None:
        val_loss, val_acc = SFL_test(result['global_client_model'], result['global_server_model'], val_loader, FL_params)
        print(f'  Global model validation acc: {val_acc:.2f}%')

    return result['local_client_models'], result['local_server_models']


def SFL_test_per_class(client_model, server_model, test_loader, FL_params, num_classes=10):
    """Evaluate the split model by class."""
    device = _get_device(FL_params)
    client_model.eval()
    server_model.eval()
    client_model.to(device)
    server_model.to(device)

    criterion = nn.CrossEntropyLoss()
    test_loss = 0.0
    correct = 0
    total = 0
    class_correct = [0] * num_classes
    class_total = [0] * num_classes

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            activations = client_model(data)
            outputs = server_model(activations)
            test_loss += criterion(outputs, target).item()
            _, predicted = outputs.max(1)
            correct += predicted.eq(target).sum().item()
            total += target.size(0)
            for i in range(len(target)):
                label = int(target[i].item())
                if 0 <= label < num_classes:
                    class_total[label] += 1
                    if predicted[i] == target[i]:
                        class_correct[label] += 1

    test_loss = test_loss / len(test_loader) if len(test_loader) > 0 else 0.0
    test_acc = 100.0 * correct / total if total > 0 else 0.0
    class_accuracies = {}
    for i in range(num_classes):
        class_accuracies[i] = 100.0 * class_correct[i] / class_total[i] if class_total[i] > 0 else 0.0
    return test_loss, test_acc, class_accuracies
