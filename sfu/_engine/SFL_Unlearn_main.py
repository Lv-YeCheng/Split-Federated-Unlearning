# SFL_Unlearn_main.py
# -*- coding: utf-8 -*-
"""
Created on Mon Sep 14 15:35:11 2020
Split Federated Unlearning Main Program for SFLEraser
"""
import os
import pickle
import torch
import torch.nn as nn
import numpy as np
import time
import copy
import random
import pandas as pd
import gc


from .model_initiation import get_model_split_description, model_init, resolve_client_model_layers
from .data_preprocess import data_init, data_init_non_iid, data_init_semi_iid
from .SFL_base import SFL_Train, SFL_test, sfl_fedavg, SFL_Retrain, SFL_global_train_once, SFL_test_per_class
from .SFL_Unlearn_base import (
    CLIENT_ONLY_RECOVERY_JOINT_MODE,
    calculate_client_weights,
    finalize_sure_online_state,
    initialize_sure_online_state,
    mode_unlearns_client,
    mode_unlearns_server,
    normalize_unlearning_mode,
    sfl_federated_learning_unlearning,
    sfl_unlearning_with_mode,
    update_sure_online_state,
)
from .excel_saver import ExperimentExcelSaver
from .membership_inference import sfl_train_attack_model, sfl_attack, evaluate_sfl_privacy
from .memory_manager import MemoryManager, create_lightweight_results
from .time_logger import TimeLogger
from .model_cache_manager import get_cache_manager, safe_model_copy_for_cache
from .excel_reuse_manager import excel_reuse_manager
from .SFL_Unlearn_SURE import SURENegationController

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


def restore_sure_online_R_caches(FL_params, training_result):
    """Restore final online R states when Original training is reused."""
    online_R = (training_result or {}).get('sure_online_R')
    if not isinstance(online_R, dict):
        return False
    restored = False
    for side in ('client', 'server'):
        side_data = online_R.get(side, {}) or {}
        R_cache = side_data.get('R_cache', {}) or {}
        infos = side_data.get('infos', {}) or {}
        if R_cache:
            setattr(FL_params, f'sure_temporal_{side}_R_cache', R_cache)
            setattr(FL_params, f'sure_temporal_{side}_alpha_cache', {})
            setattr(FL_params, f'sure_temporal_{side}_alpha_info', infos)
            restored = True
    if restored:
        print('✓ Restored SURE online R caches; alpha will be mapped at unlearning time.')
    return restored

def set_all_seeds(seed):
    """Seed all random number generators for reproducibility."""
    # Seed the Python random module.
    random.seed(seed)

    # NumPy
    np.random.seed(seed)

    # PyTorch
    torch.manual_seed(seed)

    # Seed the CUDA generator if available.
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # Seed all CUDA devices.

        # Request deterministic kernels, which may reduce performance.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    # Seed data-loader workers.
    def seed_worker(worker_id):
        worker_seed = torch.initial_seed() % 2 ** 32
        np.random.seed(worker_seed)
        random.seed(worker_seed)

    return seed_worker


def release_completed_experiment_group(
        cache_manager,
        reusable_training_states,
        excel_files_by_training_signature,
        training_signature,
        group_label):
    """Release one three-experiment group's RAM/VRAM while keeping disk caches."""
    reusable_state = reusable_training_states.pop(training_signature, None)
    if isinstance(reusable_state, dict):
        reusable_state.clear()
    reusable_state = None

    excel_files_by_training_signature.pop(training_signature, None)
    removed = cache_manager.release_training_signature_from_memory(
        training_signature
    )

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except (AttributeError, RuntimeError):
            pass

    MemoryManager.safe_deep_cleanup()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        allocated = torch.cuda.memory_allocated() / 1024 ** 2
        reserved = torch.cuda.memory_reserved() / 1024 ** 2
    else:
        allocated = 0.0
        reserved = 0.0

    print(
        f"\n[Group cleanup] {group_label}: "
        f"removed model caches={removed['models']}, "
        f"MIA caches={removed['mia']}, "
        f"GPU allocated={allocated:.2f} MB, "
        f"reserved={reserved:.2f} MB"
    )


"""Step 0. Initialize Split Federated Unlearning parameters"""


class SFL_Arguments():
    def __init__(self, **kwargs):
        # Federated Learning Settings
        self.N_total_client = 100
        self.N_client = 10
        self.data_name = 'mnist'
        self.global_epoch = 20
        self.local_epoch = 10

        # Model Training Settings
        self.local_batch_size = 64
        self.local_lr = 0.005
        self.test_batch_size = 64
        self.seed = 1
        self.cuda_state = torch.cuda.is_available()
        self.use_gpu = True
        self.train_with_test = False

        # Federated Unlearning Settings
        self.unlearn_interval = 1
        self.forget_client_idx = 2
        self.if_retrain = False
        self.if_unlearning = False
        self.forget_local_epoch_ratio = 0.5
        self.save_all_model = False
        # Record validation and test metrics per epoch without saving model history.
        # The Main_Results sheet reads epoch_metrics directly.
        self.save_global_model_history = False
        self.save_epoch_metrics = True
        # Evaluate MIA once for Original and, by default, each epoch for Retrained.
        # Use the trained MIA model during retraining instead of keeping checkpoints.
        self.eval_original_mia_each_epoch = False
        self.eval_retrain_mia_each_epoch = True
        self.eval_epoch_mia_each_epoch = False
        self.save_interval = 1
        self.unlearning_algorithm = 'federaser'
        self.unlearn_model_selection_strategy = 'forget_acc_min_then_val'  # 'other_class_acc_max', 'val_acc', 'forget_acc_min_then_val'
        self.unlearn_forget_acc_threshold = 5.0

        # FedRecovery specific settings
        self.fedrecovery_enable_noise = False
        self.fedrecovery_epsilon = 3.0
        self.fedrecovery_beta = 1e-3
        self.fedrecovery_noise_scale = 1.0
        self.fedrecovery_local_epoch_ratio = 1.0
        self.fedrecovery_residual_scale = 1.0

        # NoT / SURE specific settings
        self.not_finetune_rounds = 40
        self.unlearning_round_budget = 40
        self.not_recovery_mode = 'fedavg'  # 'retain_R' enables direct dual-R recovery
        self.not_fedosd_projection_strength = 0.1
        self.not_fedosd_recovery_lr_multiplier = 10.0
        self.not_retain_R_beta = 0.25
        self.not_retain_R_lambda = 0.01
        self.not_retain_R_epsilon = 1e-8
        self.not_forget_R_beta = 0.99
        self.not_forget_R_lambda = 0.01
        # The following selective-recovery fields remain disabled and are kept
        # only for loading historical experiment configurations.
        self.not_retain_R_protect_top_m = 3
        self.not_forget_exclusive_power = 1.0
        self.not_forget_exclusive_ratio = 0.0
        self.not_fda_margin = 0.5
        self.not_fda_lambda_avoid = 0.5
        self.not_fda_lambda_prob = 0.05
        self.not_fda_lambda_entropy = 0.02
        self.not_fda_lambda_retain = 2.0
        self.not_fda_lambda_anchor = 0.01
        self.not_fda_epsilon = 1e-8
        self.not_fda_post_recovery_rounds = 10
        self.use_history_alpha = False
        self.use_alpha_for_layer_selection = True
        self.fixed_negation_alpha = None
        self.lambda_phys = 0.5
        self.lambda_mag = 0.5
        self.negation_strategy = 'single_end_once'
        self.negation_target = 'layer'  # Alpha granularity: one per layer, output channel, or parameter element.
        self.top_k_layer = 1
        self.top_k_channel = 1
        self.top_k_neuron = 1
        self.negation_ratio = 0.0  # A positive fraction overrides the channel/neuron top-k count.
        # SURE uses the continuous dual-R gate directly; GMM remains only for
        # backward-compatible loading of historical experiment configurations.
        self.alpha_negation_gate_mode = 'raw_r'
        self.alpha_gate_posterior_threshold = 0.5
        self.alpha_gate_epsilon = 1e-6
        self.alpha_smooth_beta = 0.9
        self.use_gamma_negation = False
        self.gamma_min_abs = 0.1
        self.gamma_max_abs = 1.0
        self.gamma_kappa = 8.0
        self.gamma_lambda = 1.0
        self.gamma_epsilon = 1e-8
        # SURE alpha source. Default uses each client's own local-epoch updates,
        # merges all local epochs inside a global epoch into one batch signal, and then
        # applies dynamic beta across global epochs.
        self.sure_alpha_source = 'temporal_beta_local_epoch_update_history'
        # Legacy non-temporal merge for fallback path: 'mean', 'max', or 'sum'.
        self.sure_update_group_aggregation = 'max'
        # 0 means use all available non-temporal update groups; >0 means only latest K groups.
        self.sure_max_update_groups = 0
        # Temporal dynamic-beta alpha settings.
        self.sure_compute_all_client_alpha = True
        # Compute R on the selected Original model; derive alpha during unlearning.
        self.sure_online_alpha = True
        self.sure_keep_update_history = False
        self.sure_online_release_state_after_finalize = True
        # R source: post-training Fisher or Wanda, estimated per client/side.
        self.sure_importance_method = 'online_fisher'
        # fisher2: make one full pass on the selected Original model and
        # set R = normalize(F_final).
        # fisher_parameter_magnitude2: use the same pass but
        # set R = normalize(theta_final^2 * F_final).
        self.sure_fisher_importance_mode = 'fisher_parameter_magnitude2'
        self.sure_fisher_log_compression = True
        self.sure_fisher_R_lower_percentile = 1.0
        self.sure_fisher_R_upper_percentile = 99.0
        self.sure_fisher_epsilon = 1e-12
        self.sure_weight_only_importance = True
        # Wanda uses |weight| * RMS(input activation). Conv2d inputs are
        # unfolded so every kernel weight receives its own activation factor.
        self.sure_wanda_log_compression = True
        self.sure_wanda_R_lower_percentile = 1.0
        self.sure_wanda_R_upper_percentile = 99.0
        self.sure_wanda_epsilon = 1e-12
        # Layer selection always uses forgotten-client R. Inside the selected
        # layer, the optional dual-R gate uses D = R_F * (1 - gamma * R_R).
        self.sure_use_dual_R = True
        self.sure_dual_R_gamma = 1.0
        self.sure_feature_formula_version = 'independent_causal_v1'
        self.sure_direction_ema_rho = 0.9
        self.sure_recency_ema_rho = 0.9
        self.sure_temporal_intra_round_aggregation = 'weighted_mean_max'
        self.sure_temporal_intra_round_max_mix = 0.3
        # RUpd may explode when the reference parameter is close to zero.
        # It is percentile-clipped before feature-wise cross-layer normalization.
        self.sure_rupd_clip_percentile = 99.0
        self.sure_grow_clip_percentile = 99.0
        self.sure_temporal_max_rounds = 0
        self.sure_beta_min = 0.50
        self.sure_beta_max = 0.98
        self.sure_beta_early = 0.85
        self.sure_beta_late = 0.97
        self.sure_beta_tau = 3.0
        self.sure_beta_eta = 0.25
        self.sure_beta_response_new = 1.0
        self.sure_beta_response_late = 0.5

        # FedOSD specific settings
        self.fedosd_unlearn_rounds = 20
        self.fedosd_posttrain_rounds = 20
        self.fedosd_uce_divisor = 2.0

        # FUGAS specific settings
        self.fugas_unlearn_rounds = 40
        self.fugas_tau = 1.0
        self.fugas_step_size = 1e-4
        self.fugas_posttrain_rounds = 0
        self.fugas_projection_passes = 3

        # SalUn settings. The CIFAR-10 defaults follow the official ICLR 2024
        # classification implementation (50% global mask, lr=0.013).
        self.salun_unlearn_rounds = 40
        self.salun_lr = 0.013
        self.salun_mask_ratio = 0.5

        # FedCARE (IJCAI 2026) paper-based SFL adapter settings.
        self.fedcare_unlearning_epochs = 1
        self.fedcare_unlearning_lr = 1e-4
        self.fedcare_recovery_rounds = 39
        self.fedcare_recovery_lr = 0.005
        self.fedcare_generator_steps = 100
        self.fedcare_generator_lr = 1e-3
        self.fedcare_reference_batch_size = 32
        self.fedcare_latent_dim = 64
        self.fedcare_tv_gamma = 1e-2
        self.fedcare_diversity_weight = 0.5
        self.fedcare_projection_epsilon = 1e-12

        # FedMemPrune (KDD 2026): official CIFAR-10 optimizer/local schedule
        # with the project-wide fixed 40-round budget.
        self.fedmemprune_rounds = 40
        self.fedmemprune_lr = 1e-4
        self.fedmemprune_local_epochs = 3
        self.fedmemprune_iid_drop_ratio = 0.3
        self.fedmemprune_noniid_drop_ratio = 0.4
        self.fedmemprune_class_drop_ratio = 0.2

        # MoDe specific settings
        self.mode_lambda = 0.95
        self.mode_degrade_rounds = 5
        self.mode_total_rounds = 40
        self.mode_target_scope = 'client'  # 'client' / 'class'
        self.mode_main_lr = 5e-4
        self.mode_degradation_lr = 1e-1

        # New: Unlearning Mode Control
        self.unlearning_mode = 'joint'  # 'client_only', 'server_only', 'joint'
        self.unlearn_client = True
        self.unlearn_server = True

        # SFL Specific Settings
        self.sfl_mode = True
        self.split_layer = 'default'  # Map the legacy numeric value to client_model_layers.
        # Use 1-3 for MNIST or 1-9 for CIFAR-10. The legacy default split is 2.
        self.client_model_layers = 2

        # Data distribution settings.
        self.data_distribution = 'iid'  # 'iid', 'no_iid', 'semi_iid', 'mix_class'
        self.show_class_acc = True

        # Retained-training interval P.
        self.reserve_performance = 0  # Zero disables retained training; a positive P runs it every P unlearning steps.

        # Client aggregation weights.
        self.use_custom_weights = False  # Use custom weights when enabled.
        self.client_weights = None  # One weight per client.
        self.weight_strategy = 'uniform'  # Weighting strategies: uniform, data_size, class_balanced, boost_forget, and custom.

        # FedProx regularization.
        self.proximal_mu_client = 0.0  # Client regularization coefficient; zero disables it.
        self.proximal_mu_server = 0.0  # Server regularization coefficient; zero disables it.

        if 'N_total_client' in kwargs:
            self.N_total_client = kwargs['N_total_client']

        for key, value in kwargs.items():
            if key == 'unlearning_mode':
                self._update_unlearning_flags(value)
                print(f"Initialized unlearning mode: {self.unlearning_mode}")
                print(f"  -> unlearn_client: {self.unlearn_client}")
                print(f"  -> unlearn_server: {self.unlearn_server}")
                continue

            if key == 'unlearning_algorithm':
                self.unlearning_algorithm = self._normalize_unlearning_algorithm(value)
                print(f"Initialized unlearning algorithm: {self.unlearning_algorithm}")
                continue

            if key == 'data_distribution':
                valid_distributions = ['iid', 'no_iid', 'semi_iid', 'mix_class']
                if value not in valid_distributions:
                    raise ValueError(f"Invalid data_distribution: {value}. Valid values: {valid_distributions}")
                self.data_distribution = value
                print(f"  Set data distribution: {value}")
                continue

            if hasattr(self, key):
                old_value = getattr(self, key)
                if old_value != value:
                    setattr(self, key, value)
                    if key != 'data_distribution':
                        print(f"  Updated {key}: {old_value} -> {value}")
            else:
                setattr(self, key, value)
                print(f"  Added new parameter '{key}' with value: {value}")

        if 'client_model_layers' not in kwargs and kwargs.get('split_layer') not in (None, 'default'):
            self.client_model_layers = kwargs['split_layer']
        if self.data_name in ('mnist', 'cifar10'):
            self.client_model_layers = resolve_client_model_layers(
                self.data_name, self.client_model_layers
            )

        self.unlearning_algorithm = self._normalize_unlearning_algorithm(self.unlearning_algorithm)

        print("\nFinal Configuration:")
        print(f"  data_distribution: {self.data_distribution}")
        print(f"  show_class_acc: {self.show_class_acc}")
        print(f"  N_client: {self.N_client}")
        print(f"  global_epoch: {self.global_epoch}")
        print(f"  client_model_layers: {self.client_model_layers}")
        print(f"  unlearning_mode: {self.unlearning_mode}")
        print(f"  unlearning_algorithm: {self.unlearning_algorithm}")
        print(f"  unlearn_model_selection_strategy: {self.unlearn_model_selection_strategy}")
        print(f"  unlearn_forget_acc_threshold: {self.unlearn_forget_acc_threshold}")
        print(f"  use_custom_weights: {self.use_custom_weights}")
        print(f"  weight_strategy: {getattr(self, 'weight_strategy', 'uniform')}")
        if self.client_weights:
            print(f"client_weights: {self.client_weights}")
            print(f"  length: {len(self.client_weights)}")
            print(f"  sum: {sum(self.client_weights):.3f}")
        if self.unlearning_algorithm == 'fedrecovery':
            print(f"  fedrecovery_enable_noise: {self.fedrecovery_enable_noise}")
            print(f"  fedrecovery_epsilon: {self.fedrecovery_epsilon}")
            print(f"  fedrecovery_beta: {self.fedrecovery_beta}")
            print(f"  fedrecovery_noise_scale: {self.fedrecovery_noise_scale}")
            print(f"  fedrecovery_local_epoch_ratio: {self.fedrecovery_local_epoch_ratio}")
            print(f"  fedrecovery_residual_scale: {self.fedrecovery_residual_scale}")
        if self.unlearning_algorithm in ('not', 'sure'):
            print(f"  not_finetune_rounds: {self.not_finetune_rounds}")
            print(f"  not_recovery_mode: {self.not_recovery_mode}")
            print(f"  not_fedosd_projection_strength: {self.not_fedosd_projection_strength}")
            print(f"  not_fedosd_recovery_lr_multiplier: {self.not_fedosd_recovery_lr_multiplier}")
            print(f"  not_retain_R_beta: {self.not_retain_R_beta}")
            print(f"  not_retain_R_lambda: {self.not_retain_R_lambda}")
            print(f"  not_retain_R_epsilon: {self.not_retain_R_epsilon}")
            print(f"  not_forget_R_beta: {self.not_forget_R_beta}")
            print(f"  not_forget_R_lambda: {self.not_forget_R_lambda}")
            print(f"  not_fda_margin: {self.not_fda_margin}")
            print(f"  not_fda_lambda_avoid: {self.not_fda_lambda_avoid}")
            print(f"  not_fda_lambda_prob: {self.not_fda_lambda_prob}")
            print(f"  not_fda_lambda_entropy: {self.not_fda_lambda_entropy}")
            print(f"  not_fda_lambda_retain: {self.not_fda_lambda_retain}")
            print(f"  not_fda_lambda_anchor: {self.not_fda_lambda_anchor}")
            print(f"  not_fda_post_recovery_rounds: {self.not_fda_post_recovery_rounds}")
            print(f"  use_history_alpha: {self.use_history_alpha}")
            print(f"  negation_target: {self.negation_target}")
            print(f"  top_k_layer: {self.top_k_layer}")
            print(f"  top_k_channel: {self.top_k_channel}")
            print(f"  top_k_neuron: {self.top_k_neuron}")
            print(f"  negation_ratio: {self.negation_ratio}")
            print(f"  alpha_negation_gate_mode: {self.alpha_negation_gate_mode}")
            print(f"  alpha_gate_posterior_threshold: {self.alpha_gate_posterior_threshold}")
            print(f"  sure_alpha_source: {self.sure_alpha_source}")
            print(f"  sure_importance_method: {self.sure_importance_method}")
            print(f"  sure_fisher_importance_mode: {self.sure_fisher_importance_mode}")
            print(f"  sure_weight_only_importance: {self.sure_weight_only_importance}")
            print(f"  sure_use_dual_R: {self.sure_use_dual_R}")
            print(f"  sure_dual_R_gamma: {self.sure_dual_R_gamma}")
            print(f"  sure_compute_all_client_alpha: {self.sure_compute_all_client_alpha}")
            print(f"  sure_temporal_intra_round_aggregation: {self.sure_temporal_intra_round_aggregation}")
            print(f"  sure_temporal_intra_round_max_mix: {self.sure_temporal_intra_round_max_mix}")
            print(f"  sure_rupd_clip_percentile: {self.sure_rupd_clip_percentile}")
            print(f"  sure_grow_clip_percentile: {self.sure_grow_clip_percentile}")
            print(f"  sure_feature_formula_version: {self.sure_feature_formula_version}")
            print(f"  sure_direction_ema_rho: {self.sure_direction_ema_rho}")
            print(f"  sure_recency_ema_rho: {self.sure_recency_ema_rho}")
            print(f"  sure_temporal_max_rounds: {self.sure_temporal_max_rounds}")
            print(f"  sure_beta_range: [{self.sure_beta_min}, {self.sure_beta_max}]")
            print(f"  sure_beta_early/late/tau: {self.sure_beta_early}/{self.sure_beta_late}/{self.sure_beta_tau}")
            print(f"  sure_beta_eta: {self.sure_beta_eta}")
            print(f"  sure_beta_response_new/late: {self.sure_beta_response_new}/{self.sure_beta_response_late}")
            print(f"  sure_update_group_aggregation: {self.sure_update_group_aggregation}")
            print(f"  sure_max_update_groups: {self.sure_max_update_groups}")
        if self.unlearning_algorithm == 'fedosd':
            print(f"  fedosd_unlearn_rounds: {self.fedosd_unlearn_rounds}")
            print(f"  fedosd_posttrain_rounds: {self.fedosd_posttrain_rounds}")
            print(f"  fedosd_uce_divisor: {self.fedosd_uce_divisor}")
        if self.unlearning_algorithm == 'fugas':
            print(f"  fugas_unlearn_rounds: {self.fugas_unlearn_rounds}")
            print(f"  fugas_tau: {self.fugas_tau}")
            print(f"  fugas_step_size: {self.fugas_step_size}")
            print(f"  fugas_posttrain_rounds: {self.fugas_posttrain_rounds}")
            print(f"  fugas_projection_passes: {self.fugas_projection_passes}")
        if self.unlearning_algorithm == 'mode':
            print(f"  mode_lambda: {self.mode_lambda}")
            print(f"  mode_degrade_rounds: {self.mode_degrade_rounds}")
            print(f"  mode_total_rounds: {self.mode_total_rounds}")
            print(f"  mode_target_scope: {self.mode_target_scope}")
            print(f"  mode_main_lr: {self.mode_main_lr}")
            print(f"  mode_degradation_lr: {self.mode_degradation_lr}")
        if self.unlearning_algorithm == 'salun':
            print(f"  salun_unlearn_rounds: {self.salun_unlearn_rounds}")
            print(f"  salun_lr: {self.salun_lr}")
            print(f"  salun_mask_ratio: {self.salun_mask_ratio}")
        if self.unlearning_algorithm == 'fedcare':
            print(f"  fedcare_unlearning_epochs: {self.fedcare_unlearning_epochs}")
            print(f"  fedcare_unlearning_lr: {self.fedcare_unlearning_lr}")
            print(f"  fedcare_recovery_rounds: {self.fedcare_recovery_rounds}")
            print(f"  fedcare_recovery_lr: {self.fedcare_recovery_lr}")
            print(f"  fedcare_generator_steps: {self.fedcare_generator_steps}")
        if self.proximal_mu_client > 0 or self.proximal_mu_server > 0:
            print("\n" + "=" * 40)
            print("FEDPROX REGULARIZATION")
            print(f"{'=' * 40}")
            print(f"Client Proximal μ: {self.proximal_mu_client}")
            print(f"Server Proximal μ: {self.proximal_mu_server}")
            print("=" * 40 + "\n")

    def _normalize_unlearning_algorithm(self, algorithm):
        alias_map = {
            'federaser': 'federaser',
            'fed_eraser': 'federaser',
            'fed-eraser': 'federaser',
            'sfl_eraser': 'sfl_eraser',
            'sfleraser': 'sfl_eraser',
            'legacy': 'sfl_eraser',
            'baseline': 'sfl_eraser',
            'calibration': 'sfl_eraser',
            'fedrecovery': 'fedrecovery',
            'fed_recovery': 'fedrecovery',
            'fed-recovery': 'fedrecovery',
            'not': 'not',
            'weight_negation': 'not',
            'weight-negation': 'not',
            'sure': 'sure',
            'fedosd': 'fedosd',
            'fed_osd': 'fedosd',
            'fed-osd': 'fedosd',
            'fugas': 'fugas',
            'gradient_shield': 'fugas',
            'gradient-shield': 'fugas',
            'gradientshield': 'fugas',
            'mode': 'mode',
            'mo-de': 'mode',
            'momentum_degradation': 'mode',
            'momentum-degradation': 'mode',
            'salun': 'salun',
            'saliency_unlearning': 'salun',
            'saliency-unlearning': 'salun',
            'fedcare': 'fedcare',
            'fed_care': 'fedcare',
            'fed-care': 'fedcare',
        }
        algorithm = 'federaser' if algorithm is None else str(algorithm).strip().lower()
        if algorithm not in alias_map:
            valid = sorted(set(alias_map.values()))
            raise ValueError(f"Unknown unlearning algorithm: {algorithm}. Valid values: {valid}")
        return alias_map[algorithm]

    def _update_unlearning_flags(self, mode):
        """Set endpoint update flags for the selected mode."""
        mode = normalize_unlearning_mode(mode)
        if mode not in ['client_only', 'server_only', 'joint', CLIENT_ONLY_RECOVERY_JOINT_MODE]:
            raise ValueError(f"Unknown unlearning mode: {mode}")
        self.unlearn_client = mode_unlearns_client(mode)
        self.unlearn_server = mode_unlearns_server(mode)
        self.unlearning_mode = mode


def resolve_unlearn_model_selection_strategy(FL_params):
    """Resolve the checkpoint selection rule.
    ;; auto selects forget_acc_min_then_val. The selector falls back to
    val_acc if the task has no forgotten-class accuracy."""
    strategy = str(getattr(FL_params, 'unlearn_model_selection_strategy', 'forget_acc_min_then_val')).strip().lower()
    alias_map = {
        'val': 'val_acc',
        'val_acc': 'val_acc',
        'overall_acc': 'val_acc',
        'highest_val_acc': 'val_acc',

        'forget_acc_min_then_val': 'forget_acc_min_then_val',
        'forget_first': 'forget_acc_min_then_val',
        'forget_class_min_then_val': 'forget_acc_min_then_val',
        'forget_min_then_overall_max': 'forget_acc_min_then_val',
        'forget_acc_min_then_overall_acc_max': 'forget_acc_min_then_val',
        'forget_acc_below_threshold_then_other_class_acc_max': 'forget_acc_below_threshold_then_other_class_acc_max',
        'forget_below_threshold_then_other_class': 'forget_acc_below_threshold_then_other_class_acc_max',
        'forget_acc_lt_threshold_then_other_acc': 'forget_acc_below_threshold_then_other_class_acc_max',

        'other_class_acc_max': 'other_class_acc_max',
        'other_class': 'other_class_acc_max',
        'other_acc': 'other_class_acc_max',

    }
    if strategy not in alias_map:
        valid = sorted(set(alias_map.values()))
        raise ValueError(
            f"Unknown unlearn_model_selection_strategy: {strategy}. "
            f"Valid values: {valid}"
        )
    strategy = alias_map[strategy]



    return strategy


def select_best_unlearned_model(unlearn_global_client_models, unlearn_global_server_models,
                                delta_t_epochs, val_loader, FL_params,
                                is_non_iid=False, forget_class=-1):
    """Select the best unlearning checkpoint under the configured rule.
    ;; val_acc maximizes validation accuracy (FedEraser default).
    forget_acc_min_then_val minimizes target-class accuracy, breaking
    ties by higher validation accuracy (FedRecovery default)."""
    strategy = resolve_unlearn_model_selection_strategy(FL_params)
    print("\nSelecting best unlearned model...")
    print(f"  Selection strategy: {strategy}")

    best_client_model = None
    best_server_model = None
    best_epoch = 0
    best_val_acc = -1.0
    best_forget_acc = None
    best_other_class_acc = None
    best_forget_threshold_satisfied = False
    best_score = None
    validation_accuracies = []
    validation_records = []
    forget_acc_threshold = float(getattr(FL_params, 'unlearn_forget_acc_threshold', 5.0))

    for i, epoch_idx in enumerate(delta_t_epochs):
        if i >= len(unlearn_global_client_models):
            print(f"Warning: delta_t_epochs index {i} is out of range")
            break

        client_model = unlearn_global_client_models[i]
        server_model = unlearn_global_server_models[i]

        class_accuracies = {}
        forget_acc = None

        if strategy in ['forget_acc_min_then_val', 'val_acc',
                        'other_class_acc_max',
                        'forget_acc_below_threshold_then_other_class_acc_max'] and is_non_iid and forget_class >= 0:
            val_loss, val_acc, class_accuracies = SFL_test_per_class(
                client_model, server_model, val_loader, FL_params
            )

            forget_acc = float(class_accuracies.get(forget_class, 0.0))
            forget_threshold_satisfied = forget_acc < forget_acc_threshold

            other_class_acc = class_accuracies.get('other_class', None)
            if other_class_acc is None:
                other_values = [
                    float(acc)
                    for cls, acc in class_accuracies.items()
                    if isinstance(cls, int) and cls != forget_class
                ]
                other_class_acc = sum(other_values) / len(other_values) if other_values else float(val_acc)

            other_class_acc = float(other_class_acc)

            if strategy == 'forget_acc_min_then_val':
                # Minimize forgotten-class accuracy first.
                # Break ties by higher overall validation accuracy.
                score = (forget_acc, -float(val_acc))

            elif strategy == 'val_acc':
                # Maximize overall validation accuracy first.
                # Break ties by lower forgotten-class accuracy.
                score = (-float(val_acc), forget_acc)

            elif strategy == 'other_class_acc_max':
                # Maximize average accuracy on the non-target classes.
                # Break ties by lower forgotten-class accuracy.
                # Use overall validation accuracy as the third criterion.
                score = (-other_class_acc, forget_acc, -float(val_acc))

            if strategy == 'forget_acc_below_threshold_then_other_class_acc_max':
                score = (
                    0 if forget_threshold_satisfied else 1,
                    -other_class_acc if forget_threshold_satisfied else forget_acc,
                    forget_acc if forget_threshold_satisfied else -other_class_acc,
                    -float(val_acc),
                )

        else:
            val_loss, val_acc = SFL_test(client_model, server_model, val_loader, FL_params)
            class_accuracies = {}
            forget_acc = None
            other_class_acc = None
            forget_threshold_satisfied = False

            if strategy == 'val_acc':
                score = (-float(val_acc),)
            else:
                raise ValueError(
                    f"Strategy '{strategy}' requires per-class accuracy. "
                    f"Please enable class accuracy evaluation or use a non-IID setting with forget_class."
                )

        validation_accuracies.append((epoch_idx, val_acc))
        validation_records.append({
            'epoch': epoch_idx,
            'val_loss': float(val_loss),
            'val_acc': float(val_acc),
            'forget_acc': forget_acc,
            'other_class_acc': other_class_acc,
            'forget_acc_threshold': forget_acc_threshold if forget_acc is not None else None,
            'forget_threshold_satisfied': forget_threshold_satisfied,
            'class_accuracies': class_accuracies,
        })

        if best_score is None or score < best_score:
            best_score = score
            best_epoch = epoch_idx
            best_val_acc = float(val_acc)
            best_forget_acc = forget_acc
            best_other_class_acc = other_class_acc
            best_forget_threshold_satisfied = forget_threshold_satisfied
            best_client_model = safe_model_copy(client_model)
            best_server_model = safe_model_copy(server_model)

            if forget_acc is not None:
                print(
                    f"New best unlearning checkpoint: epoch {epoch_idx}, "
                    f"forget acc {forget_acc:.2f}%, val acc {val_acc:.2f}%"
                )
            else:
                print(f"New best unlearning checkpoint: epoch {epoch_idx}, validation accuracy {val_acc:.2f}%")

    if best_client_model is None:
        print("Warning: no eligible unlearning checkpoint; using the last one")
        if unlearn_global_client_models:
            best_client_model = safe_model_copy(unlearn_global_client_models[-1])
            best_server_model = safe_model_copy(unlearn_global_server_models[-1])
            best_epoch = delta_t_epochs[-1] if delta_t_epochs else 0
            if validation_accuracies:
                best_val_acc = float(validation_accuracies[-1][1])
        else:
            raise ValueError('No unlearning checkpoint was produced')

    return {
        'strategy': strategy,
        'best_epoch': best_epoch,
        'best_val_acc': best_val_acc,
        'best_forget_acc': best_forget_acc,
        'best_other_class_acc': best_other_class_acc,
        'best_forget_acc_threshold': forget_acc_threshold,
        'best_forget_threshold_satisfied': best_forget_threshold_satisfied,
        'best_client_model': best_client_model,
        'best_server_model': best_server_model,
        'validation_accuracies': validation_accuracies,
        'validation_records': validation_records,
    }


def calculate_summary_statistics_with_non_iid(detailed_metrics, is_non_iid=False, forget_class=-1):
    """Summarize detailed metrics, including non-IID metrics when applicable."""
    if not detailed_metrics:
        return {}

    summary = {}

    try:
        import pandas as pd

        df = pd.DataFrame(detailed_metrics)

        # Number formatting helper.
        def _format_value(value, decimals=2):
            """Format a value to the requested decimal precision."""
            if value is None:
                return 0.0
            try:
                return round(float(value), decimals)
            except (ValueError, TypeError):
                return value

        # Collect final results by model type.
        for model_type in ['Original', 'Retrained', 'Unlearned']:
            model_df = df[df['Model_Type'] == model_type]

            if len(model_df) > 0:
                # Read metrics from the final epoch.
                final_epoch = model_df['Epoch'].max()
                final_row = model_df[model_df['Epoch'] == final_epoch]

                if len(final_row) > 0:
                    final_row = final_row.iloc[0]

                    # Accuracy and loss metrics.
                    summary[f'{model_type}_Final_Accuracy'] = _format_value(final_row.get('Accuracy(%)', 0), 2)
                    summary[f'{model_type}_Final_Loss'] = _format_value(final_row.get('Loss', 0), 4)

                    # Membership inference metrics.
                    for mia_key in ['MIA_Precision', 'MIA_Recall', 'MIA_F1_Score', 'MIA_AUC_ROC']:
                        if mia_key in final_row:
                            summary[f'{model_type}_{mia_key}'] = _format_value(final_row[mia_key], 4)

                    # Privacy metrics.
                    for privacy_key in ['Info_Leakage_Risk', 'Output_Entropy']:
                        if privacy_key in final_row:
                            summary[f'{model_type}_{privacy_key}'] = _format_value(final_row[privacy_key], 4)

                    # Non-IID metrics.
                    if is_non_iid and forget_class >= 0:
                        # Accept alternate column names.
                        forget_keys = [f'Class_{forget_class}_Acc', 'Forget_Class_Acc']
                        for key in forget_keys:
                            if key in final_row:
                                summary[f'{model_type}_Class_{forget_class}_Accuracy'] = _format_value(final_row[key],
                                                                                                       2)
                                break

        # Compute comparison metrics.
        if 'Original_Final_Accuracy' in summary and 'Unlearned_Final_Accuracy' in summary:
            try:
                acc_drop = float(summary['Original_Final_Accuracy']) - float(summary['Unlearned_Final_Accuracy'])
                summary['Accuracy_Drop_Original_vs_Unlearned'] = _format_value(acc_drop, 2)

                if float(summary['Original_Final_Accuracy']) > 0:
                    effectiveness = (1 - float(summary['Unlearned_Final_Accuracy']) / float(
                        summary['Original_Final_Accuracy'])) * 100
                    summary['Forgetting_Effectiveness'] = _format_value(effectiveness, 2)
            except:
                pass

        # Compute additional non-IID comparisons.
        if is_non_iid and forget_class >= 0:
            orig_key = f'Original_Class_{forget_class}_Accuracy'
            unlearn_key = f'Unlearned_Class_{forget_class}_Accuracy'

            if orig_key in summary and unlearn_key in summary:
                try:
                    class_acc_drop = float(summary[orig_key]) - float(summary[unlearn_key])
                    summary[f'Forget_Class_{forget_class}_Accuracy_Drop'] = _format_value(class_acc_drop, 2)

                    if float(summary[orig_key]) > 0:
                        class_effectiveness = (1 - float(summary[unlearn_key]) / float(summary[orig_key])) * 100
                        summary[f'Forget_Class_{forget_class}_Effectiveness'] = _format_value(class_effectiveness, 2)
                except:
                    pass

    except Exception as e:
        print(f"Error calculating summary statistics: {e}")
        import traceback
        traceback.print_exc()

    return summary

def Split_Federated_Unlearning(params_dict=None, use_cached_models=True, experiment_idx=0,
                               previous_excel_file=None, reusable_training_state=None):
    """Run split federated unlearning with optional model cache reuse."""

    # Get the cache manager.
    cache_manager = get_cache_manager()

    # Start overall timing.
    total_start_time = time.time()

    """Step 1. Set the parameters for Split Federated Unlearning"""
    FL_params = SFL_Arguments(**(params_dict if params_dict else {}))
    training_cache_config = vars(FL_params).copy()

    # Reuse Original, Retrained, and MIA artifacts only for identical training signatures.
    should_use_cache = use_cached_models and experiment_idx > 0
    reusable_training_state = reusable_training_state or {}
    current_training_signature = cache_manager.get_training_config_signature(training_cache_config)
    reusable_training_signature = reusable_training_state.get('training_signature')
    reusable_config_matches = (
        reusable_training_signature is not None
        and reusable_training_signature == current_training_signature
    )
    should_reuse_training_state = (
        bool(reusable_training_state) and experiment_idx > 0 and reusable_config_matches
    )
    if should_reuse_training_state:
        # In-memory state also includes update history and the matching MIA model.
        should_use_cache = False
    if reusable_training_state and experiment_idx > 0 and not reusable_config_matches:
        print(
            "The input training signature differs; skipping in-memory Original, Retrained, and MIA state. "
            "Checking the cache for this configuration before training again."
        )
        print(f"Current signature: {current_training_signature}")
        print(f"Input signature: {reusable_training_signature or 'missing'}")


    if should_use_cache:
        print("\n" + "=" * 60)
        print("USING CACHED MODELS FOR EXPERIMENT")
        print("=" * 60)
        print(f"Experiment Index: {experiment_idx}")
        print("Will skip training and use cached models if available")

        # Check for cached models.
        has_original_cache = cache_manager.has_cached_models(training_cache_config, 'original')
        has_retrained_cache = cache_manager.has_cached_models(training_cache_config, 'retrained')

        print(f"Original models cached: {has_original_cache}")
        print(f"Retrained models cached: {has_retrained_cache}")

        if not has_original_cache or not has_retrained_cache:
            print("⚠️ Warning: Some models not cached, will need to train")
            should_use_cache = False

    # Initialize stage timing.
    if should_reuse_training_state:
        print("\n" + "=" * 60)
        print("REUSING TRAINING STATE WITH MATCHING CONFIGURATION")
        print("=" * 60)
        print(f"Experiment Index: {experiment_idx}")
        print("Will skip Original training and Retraining, and reuse in-memory training outputs.")
        should_use_cache = False

    experiment_id = f"{FL_params.data_name}_{FL_params.unlearning_mode}_{FL_params.unlearning_algorithm}_{int(time.time())}"
    time_logger = TimeLogger(
        experiment_name=experiment_id,
        log_dir=f"./time_logs/{FL_params.data_name}"
    )

    def record_train_breakdown(prefix, train_result):
        """Record separate timings for training, aggregation, evaluation, and saving."""
        if not train_result:
            return
        tb = train_result.get('time_breakdown', {}) or {}
        avg = train_result.get('avg_times', {}) or {}
        mapping = {
            'local_train_total': tb.get('training_total_time', tb.get('local_train_total_time', 0.0)),
            'aggregation_total': tb.get('aggregation_total_time', 0.0),
            'validation_total': tb.get('validation_total_time', 0.0),
            'test_total': tb.get('test_total_time', 0.0),
            'model_save_time': tb.get('model_save_time', 0.0),
            'pure_training_time': tb.get('pure_training_time', train_result.get('training_time', 0.0)),
            'wall_clock_time': tb.get('wall_clock_time', train_result.get('training_wall_clock_time', 0.0)),
            'avg_local_train': avg.get('local_train', 0.0),
            'avg_aggregation': avg.get('aggregation', 0.0),
            'avg_validation': avg.get('validation', 0.0),
            'avg_test': avg.get('test', 0.0),
            'avg_epoch': avg.get('epoch', train_result.get('avg_epoch_time', 0.0)),
        }
        for name, value in mapping.items():
            time_logger.record_duration(f'{prefix}_{name}', float(value or 0.0))

    def clone_training_result_for_reuse(train_result):
        """Copy cached training outputs while giving each experiment its own model objects."""
        if not train_result:
            return train_result

        def _clone_value(value):
            if isinstance(value, nn.Module):
                return safe_model_copy(value)
            if isinstance(value, list):
                return [_clone_value(item) for item in value]
            if isinstance(value, tuple):
                return tuple(_clone_value(item) for item in value)
            if isinstance(value, dict):
                return {key: _clone_value(item) for key, item in value.items()}
            return value

        return _clone_value(train_result)

    # Seed the random number generators.
    print(f"\nSetting random seed: {FL_params.seed}")
    seed_worker = set_all_seeds(FL_params.seed)

    # Create the model output directory.
    model_base_dir = f"./saved_models/{FL_params.data_name}"
    os.makedirs(f"{model_base_dir}/original", exist_ok=True)
    os.makedirs(f"{model_base_dir}/retrained", exist_ok=True)
    os.makedirs(f"{model_base_dir}/unlearned", exist_ok=True)

    print("=" * 60)
    print("Split Federated Unlearning")
    print("=" * 60)
    print(f"Dataset: {FL_params.data_name}")
    print(f"Number of Clients: {FL_params.N_client}")
    print(f"Global Epochs: {FL_params.global_epoch}")
    print(f"Forget Client: {FL_params.forget_client_idx}")
    print(f"Unlearning Mode: {FL_params.unlearning_mode}")
    print(f"Unlearning Algorithm: {FL_params.unlearning_algorithm}")
    print(f"Data Distribution: {FL_params.data_distribution.upper()}")
    print(f"Use Cached Models: {should_use_cache}")
    print("=" * 60)

    # Start timing data loading.
    time_logger.start_phase("data_loading")

    print("\nStep 2: Loading data and initializing SFL models...")

    # Read the shared data distribution setting.
    data_distribution = FL_params.data_distribution

    print(f"Using the {data_distribution.upper()} distribution")

    try:
        # Use the common data initializer.
        result = data_init(FL_params, mode='sfl')

        # Unpack the initializer result.
        if len(result) == 4:
            client_loaders, val_loader, test_loader, dataset_info = result
        else:
            print(f"data_init returned an unexpected number of values: {len(result)}")
            return None

        # Read distribution-specific metadata.
        if data_distribution == 'semi_iid':
            client_class_mapping = dataset_info.get('client_class_mapping', {})
            forget_class = dataset_info.get('forget_class', FL_params.forget_client_idx % 10)
        elif data_distribution == 'mix_class':
            client_class_mapping = dataset_info.get('client_class_mapping', {})
            forget_class = dataset_info.get('forget_class', FL_params.forget_client_idx % 10)
            # Report class coverage for the mix-class partition.
            client_class_details = dataset_info.get('client_class_details', {})
            print(f"\nMix-class partition details:")
            for client_idx, classes in client_class_details.items():
                print(f"Client {client_idx}: classes {classes}")
        elif data_distribution == 'non_iid' or data_distribution == 'no_iid':
            client_class_mapping = dataset_info.get('client_class_mapping', {})
            forget_client_idx = FL_params.forget_client_idx
            if forget_client_idx < len(client_class_mapping):
                forget_class = client_class_mapping[forget_client_idx]
            else:
                forget_class = forget_client_idx % 10

        else:  # Default to IID.
            client_class_mapping = {}
            forget_class = -1

        # Report split sizes.
        print(f"\nDataset split:")
        print(f"Distribution: {data_distribution.upper()}")
        print(f"Training clients: {len(client_loaders)}")
        print(f"Validation samples: {len(val_loader.dataset)}")
        print(f"Test samples: {len(test_loader.dataset)}")

    except Exception as e:
        print(f"Could not load data for {data_distribution}: {e}")
        import traceback
        traceback.print_exc()
        return None

    # Mark whether the partition is non-IID.
    is_non_iid = data_distribution in ['no_iid', 'semi_iid', 'mix_class']
    FL_params.forget_class = forget_class if is_non_iid else -1

    # Finish timing data loading.
    time_logger.end_phase("data_loading")

    # Start timing model initialization.
    time_logger.start_phase("model_initialization")

    # Randomly choose training participants.
    rng = np.random.RandomState(FL_params.seed)

    if is_non_iid:
        selected_clients = list(range(min(FL_params.N_client, len(client_loaders))))
    else:
        available_clients = min(FL_params.N_total_client, len(client_loaders))
        selected_clients = rng.choice(
            range(available_clients),
            size=min(FL_params.N_client, available_clients),
            replace=False
        )
        selected_clients = sorted(selected_clients)

    selected_client_loaders = [client_loaders[idx] for idx in selected_clients]
    FL_params.N_client = len(selected_client_loaders)
    print(f"Participating training clients: {FL_params.N_client}")

    # Initialize the split model.
    print("\nInitializing SFL models...")
    print(get_model_split_description(FL_params.data_name, FL_params.client_model_layers))
    init_client_model = model_init(
        FL_params.data_name,
        mode='client',
        client_model_layers=FL_params.client_model_layers,
    )
    init_server_model = model_init(
        FL_params.data_name,
        mode='server',
        client_model_layers=FL_params.client_model_layers,
    )

    # Set initial model parameters.
    def init_weights(m):
        if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    init_client_model.apply(init_weights)
    init_server_model.apply(init_weights)

    # Retain the initial model so FedEraser or FedRecovery can replay deltas
    # when the run does not save full epoch checkpoints.
    FL_params.initial_client_model_for_update_history = safe_model_copy(init_client_model)
    FL_params.initial_server_model_for_update_history = safe_model_copy(init_server_model)

    # Finish timing model initialization.
    time_logger.end_phase("model_initialization")

    # =============================================
    # Phase 1: train the Original model.
    # =============================================
    print("\n" + "=" * 60)
    print("PHASE 1: SFL Initial Training (Original Model)")
    print("=" * 60)

    time_logger.start_phase("original_model_training")

    if should_reuse_training_state and reusable_training_state.get('original_results'):
        print("\nReusing Original training output from first experiment; skipping SFL initial training.")
        original_results = clone_training_result_for_reuse(reusable_training_state['original_results'])
        all_global_client_models = original_results.get('all_global_client_models', [])
        all_global_server_models = original_results.get('all_global_server_models', [])
        FL_params.training_update_history = (
            original_results.get('update_history')
            or original_results.get('role_history')
            or reusable_training_state.get('training_update_history')
        )
        FL_params.role_history = original_results.get('role_history') or reusable_training_state.get('training_update_history')
        if getattr(FL_params, 'sure_online_alpha', False):
            restore_sure_online_R_caches(FL_params, original_results)

        best_original_info = original_results['best_model']
        best_original_epoch = best_original_info['epoch']
        best_original_val_acc = best_original_info['val_accuracy']
        best_original_test_acc = best_original_info['test_accuracy']
        final_sfl_client_model = best_original_info['client']
        final_sfl_server_model = best_original_info['server']

        if 'final_model' in original_results:
            FL_params.final_original_client_model_for_unlearning = safe_model_copy(original_results['final_model']['client'])
            FL_params.final_original_server_model_for_unlearning = safe_model_copy(original_results['final_model']['server'])
        else:
            FL_params.final_original_client_model_for_unlearning = safe_model_copy(final_sfl_client_model)
            FL_params.final_original_server_model_for_unlearning = safe_model_copy(final_sfl_server_model)
        FL_params.best_original_client_model = safe_model_copy(final_sfl_client_model)
        FL_params.best_original_server_model = safe_model_copy(final_sfl_server_model)
        original_results['from_reusable_training_state'] = True

    # Try the cached Original model.
    if should_use_cache and 'original_results' not in locals():
        cached_models = cache_manager.load_models(training_cache_config, 'original')
        if cached_models:
            if getattr(FL_params, 'sure_online_alpha', False):
                print(
                    "✗ Legacy model cache has no SURE online-R state; "
                    "retraining Original once to build the lightweight R cache."
                )
                cached_models = None
                should_use_cache = False
        if cached_models:
            print("✓ Loaded original models from cache")
            all_global_client_models, all_global_server_models, cache_metadata = cached_models

            # Read the selected epoch from cache metadata.
            best_original_epoch = cache_metadata.get('best_epoch', 0)
            best_original_val_acc = cache_metadata.get('best_val_acc', 0)
            best_original_test_acc = cache_metadata.get('best_test_acc', 0)

            # Retrieve the selected checkpoint.
            if best_original_epoch < len(all_global_client_models):
                final_sfl_client_model = safe_model_copy(all_global_client_models[best_original_epoch])
                final_sfl_server_model = safe_model_copy(all_global_server_models[best_original_epoch])
            else:
                final_sfl_client_model = safe_model_copy(all_global_client_models[-1])
                final_sfl_server_model = safe_model_copy(all_global_server_models[-1])

            FL_params.final_original_client_model_for_unlearning = safe_model_copy(final_sfl_client_model)
            FL_params.final_original_server_model_for_unlearning = safe_model_copy(final_sfl_server_model)
            FL_params.best_original_client_model = safe_model_copy(final_sfl_client_model)
            FL_params.best_original_server_model = safe_model_copy(final_sfl_server_model)

            print(f"Using cached best Original checkpoint (epoch {best_original_epoch})")
            print(f"Validation accuracy: {best_original_val_acc:.2f}%")
            print(f"Test accuracy: {best_original_test_acc:.2f}%")

            # Record the cache hit.
            original_results = {
                'all_global_client_models': all_global_client_models,
                'all_global_server_models': all_global_server_models,
                'best_model': {
                    'epoch': best_original_epoch,
                    'val_accuracy': best_original_val_acc,
                    'test_accuracy': best_original_test_acc,
                    'client': final_sfl_client_model,
                    'server': final_sfl_server_model
                },
                'from_cache': True
            }
        else:
            print("✗ No cached original models found, training from scratch")
            should_use_cache = False

    # Train if no usable cache entry is available.
    if 'original_results' not in locals():
        print("\nRunning SFL initial training (saving best validation model)...")
        try:
            original_results = SFL_Train(
                init_client_model, init_server_model,
                selected_client_loaders, val_loader, test_loader, FL_params,
                save_best_model=True,
                model_save_dir=f"{model_base_dir}/original",
                time_logger=time_logger,
                sure_online_callbacks={
                    'initialize': initialize_sure_online_state,
                    'update': update_sure_online_state,
                    'finalize': finalize_sure_online_state,
                },
            )

            all_global_client_models = original_results['all_global_client_models']
            all_global_server_models = original_results['all_global_server_models']

            # Keep training deltas for FedEraser and FedRecovery rather
            # than depending on a full per-epoch model history.
            FL_params.training_update_history = original_results.get('update_history') or original_results.get('role_history')

            # Read the best checkpoint metrics.
            best_original_info = original_results['best_model']
            best_original_epoch = best_original_info['epoch']
            best_original_val_acc = best_original_info['val_accuracy']
            best_original_test_acc = best_original_info['test_accuracy']

            # Save the selected checkpoint.
            final_sfl_client_model = best_original_info['client']
            final_sfl_server_model = best_original_info['server']

            # Unlearning may still require the selected or final Original model.
            # FedEraser and FedRecovery can replay deltas from initialization.
            # NoT, FedOSD, FUGAS, and MoDe can start from the final Original model.
            if 'final_model' in original_results:
                FL_params.final_original_client_model_for_unlearning = safe_model_copy(original_results['final_model']['client'])
                FL_params.final_original_server_model_for_unlearning = safe_model_copy(original_results['final_model']['server'])
            FL_params.best_original_client_model = safe_model_copy(final_sfl_client_model)
            FL_params.best_original_server_model = safe_model_copy(final_sfl_server_model)

            print(f"\nOriginal training complete")
            print(f"Best validation epoch: {best_original_epoch}, accuracy {best_original_val_acc:.2f}%")
            print(f"Test accuracy: {best_original_test_acc:.2f}%")

            # Cache the first run for each training signature, not just the first batch entry.
            print("\nSaving original models to cache...")
            cache_metadata = {
                'best_epoch': best_original_epoch,
                'best_val_acc': best_original_val_acc,
                'best_test_acc': best_original_test_acc,
                'training_time': original_results.get('training_time', 0),
                'experiment_idx': experiment_idx,
                'training_signature': current_training_signature,
            }

            # Cache full training history only when it was explicitly saved.
            if all_global_client_models and all_global_server_models:
                cached_client_models = safe_model_copy_for_cache(all_global_client_models)
                cached_server_models = safe_model_copy_for_cache(all_global_server_models)

                cache_key = cache_manager.save_models(
                    training_cache_config, 'original',
                    cached_client_models, cached_server_models,
                    cache_metadata
                )
                print(f"✓ Original models cached with key: {cache_key}")
            else:
                print("The run did not save Original history; skipping the model history cache.")

        except Exception as e:
            print(f"SFL training failed: {e}")
            import traceback
            traceback.print_exc()
            return None

    # Record Original training and its stage timings.
    record_train_breakdown('original', original_results)
    time_logger.end_phase("original_model_training")

    # =============================================
    # Phase 1.5: fit the membership inference model.
    # =============================================
    # Fit the MIA model on the selected Original checkpoint after training.
    # Retrained evaluates MIA during training, without saving epoch checkpoints,
    # so fit the MIA model before retraining and unlearning.
    print("\n" + "=" * 60)
    print("PHASE 1.5: Training MIA Attack Model After Original")
    print("=" * 60)

    time_logger.start_phase("mia_training_after_original")

    attack_model = None
    mia_from_cache = False

    if (should_reuse_training_state and
            getattr(reusable_training_state.get('attack_model'), 'protocol', None) == 'target_member_gradient_boosting_v3'):
        print("Reusing MIA attack model from first experiment; skipping MIA training.")
        attack_model = copy.deepcopy(reusable_training_state['attack_model'])
        mia_from_cache = True

    # Try the cached MIA model.
    if attack_model is None and (should_use_cache or experiment_idx > 0):
        cached_mia = cache_manager.load_mia_model(training_cache_config)
        if cached_mia:
            print("✓ Loaded MIA model from cache")
            attack_model, mia_metadata = cached_mia
            cached_attack_type = (mia_metadata or {}).get('attack_model_type')
            if (cached_attack_type != 'target_member_gradient_boosting_v3' or
                    getattr(attack_model, 'protocol', None) != 'target_member_gradient_boosting_v3'):
                print("Cached MIA protocol is obsolete; fitting calibrated candidate attacks")
                attack_model = None
                mia_from_cache = False
            mia_from_cache = attack_model is not None
            if attack_model is not None and mia_metadata:
                print(f"  MIA Model Info:")
                print(f"    Trained on: {mia_metadata.get('timestamp', 'unknown')}")
                print(f"    Shadow clients: {mia_metadata.get('num_shadow_clients', 'unknown')}")
                print(f"    From experiment: {mia_metadata.get('experiment_idx', 'first')}")

    # Fit the model if it is missing or reuse is disabled.
    if not attack_model:
        try:
            print("\nPreparing shadow data for MIA...")
            shadow_client_loaders, shadow_test_loader = client_loaders, test_loader

            print("Training membership inference attack model with Original model...")
            attack_model = sfl_train_attack_model(
                final_sfl_client_model, final_sfl_server_model,
                shadow_client_loaders, shadow_test_loader, FL_params
            )
            print("MIA model fitted for Retrained epoch metrics and Unlearned evaluation")

            print("\nSaving MIA model to cache...")
            mia_metadata = {
                'experiment_idx': experiment_idx,
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                'num_shadow_clients': len(shadow_client_loaders),
                'shadow_test_size': len(shadow_test_loader.dataset),
                'forget_client_idx': FL_params.forget_client_idx,
                'data_distribution': FL_params.data_distribution,
                'trained_after_original': True,
                'attack_model_type': 'target_member_gradient_boosting_v3',
                'training_signature': current_training_signature,
            }
            cache_key = cache_manager.save_mia_model(
                training_cache_config, attack_model,
                shadow_client_loaders, shadow_test_loader,
                mia_metadata
            )
            print(f"✓ MIA model cached with key: {cache_key}")

            del shadow_client_loaders, shadow_val_loader, shadow_test_loader, shadow_info

        except Exception as e:
            print(f"MIA model training failed: {e}")
            import traceback
            traceback.print_exc()
            attack_model = None

    if mia_from_cache:
        print("  MIA model loaded from cache (no training needed)")
    elif attack_model:
        print("  MIA model trained from scratch")
    else:
        print("Warning: no MIA model; recording zero for Retrained epoch MIA")

    time_logger.end_phase("mia_training_after_original")
    time_logger.record_duration("mia_source", 1 if mia_from_cache else 0)

    # Provide the MIA model to SFL_Retrain so it can record privacy metrics
    # in epoch_metrics without keeping per-epoch checkpoints.
    FL_params.epoch_attack_model = attack_model

    # =============================================
    # Phase 2: train the Retrained reference.
    # =============================================
    print("\n" + "=" * 60)
    print("PHASE 2: Retraining (Retrained Model)")
    print("=" * 60)

    time_logger.start_phase("retraining")

    if should_reuse_training_state and reusable_training_state.get('retrain_results'):
        print("\nReusing Retrained output from first experiment; skipping SFL retraining.")
        retrain_results = clone_training_result_for_reuse(reusable_training_state['retrain_results'])
        retrain_global_client_models = retrain_results['all_models']['client']
        retrain_global_server_models = retrain_results['all_models']['server']

        best_retrain_info = retrain_results['best_model']
        best_retrain_epoch = best_retrain_info['epoch']
        best_retrain_val_acc = best_retrain_info['val_accuracy']
        best_retrain_test_acc = best_retrain_info['test_accuracy']
        final_retrain_client_model = best_retrain_info['client']
        final_retrain_server_model = best_retrain_info['server']
        retrain_time = retrain_results.get('retrain_time', 0)
        retrain_results['from_reusable_training_state'] = True

    # Try the cached Retrained model.
    if should_use_cache:
        cached_models = cache_manager.load_models(training_cache_config, 'retrained')
        if cached_models:
            print("✓ Loaded retrained models from cache")
            retrain_global_client_models, retrain_global_server_models, cache_metadata = cached_models

            # Read the selected epoch from cache metadata.
            best_retrain_epoch = cache_metadata.get('best_epoch', 0)
            best_retrain_val_acc = cache_metadata.get('best_val_acc', 0)
            best_retrain_test_acc = cache_metadata.get('best_test_acc', 0)
            retrain_time = cache_metadata.get('retrain_time', 0)

            # Retrieve the selected checkpoint.
            if best_retrain_epoch < len(retrain_global_client_models):
                final_retrain_client_model = safe_model_copy(retrain_global_client_models[best_retrain_epoch])
                final_retrain_server_model = safe_model_copy(retrain_global_server_models[best_retrain_epoch])
            else:
                final_retrain_client_model = safe_model_copy(retrain_global_client_models[-1])
                final_retrain_server_model = safe_model_copy(retrain_global_server_models[-1])

            print(f"Using cached best Retrained checkpoint (epoch {best_retrain_epoch})")
            print(f"Validation accuracy: {best_retrain_val_acc:.2f}%")
            print(f"Test accuracy: {best_retrain_test_acc:.2f}%")

            # Record the cache hit.
            retrain_results = {
                'all_models': {
                    'client': retrain_global_client_models,
                    'server': retrain_global_server_models
                },
                'best_model': {
                    'epoch': best_retrain_epoch,
                    'val_accuracy': best_retrain_val_acc,
                    'test_accuracy': best_retrain_test_acc,
                    'client': final_retrain_client_model,
                    'server': final_retrain_server_model
                },
                'retrain_time': retrain_time,
                'from_cache': True
            }
        else:
            print("✗ No cached retrained models found, training from scratch")

    # Train if no usable cache entry is available.
    if 'retrain_results' not in locals():
        print(f"\nRetraining from scratch without client {FL_params.forget_client_idx}...")
        try:
            retrain_results = SFL_Retrain(
                init_client_model, init_server_model,
                selected_client_loaders, val_loader, test_loader, FL_params,
                save_best_model=True,
                model_save_dir=f"{model_base_dir}/retrained"
            )

            retrain_global_client_models = retrain_results['all_models']['client']
            retrain_global_server_models = retrain_results['all_models']['server']

            # Read the best checkpoint metrics.
            best_retrain_info = retrain_results['best_model']
            best_retrain_epoch = best_retrain_info['epoch']
            best_retrain_val_acc = best_retrain_info['val_accuracy']
            best_retrain_test_acc = best_retrain_info['test_accuracy']

            # Save the selected checkpoint.
            final_retrain_client_model = best_retrain_info['client']
            final_retrain_server_model = best_retrain_info['server']

            retrain_time = retrain_results['retrain_time']

            print(f"\nRetraining complete")
            print(f"Best validation epoch: {best_retrain_epoch}, accuracy {best_retrain_val_acc:.2f}%")
            print(f"Test accuracy: {best_retrain_test_acc:.2f}%")

            # Cache Retrained results so later runs with the same signature can reuse them.
            print("\nSaving retrained models to cache...")
            cache_metadata = {
                'best_epoch': best_retrain_epoch,
                'best_val_acc': best_retrain_val_acc,
                'best_test_acc': best_retrain_test_acc,
                'retrain_time': retrain_time,
                'experiment_idx': experiment_idx,
                'training_signature': current_training_signature,
            }

            # Cache full Retrained history only when it was explicitly saved.
            if retrain_global_client_models and retrain_global_server_models:
                cached_client_models = safe_model_copy_for_cache(retrain_global_client_models)
                cached_server_models = safe_model_copy_for_cache(retrain_global_server_models)

                cache_key = cache_manager.save_models(
                    training_cache_config, 'retrained',
                    cached_client_models, cached_server_models,
                    cache_metadata
                )
                print(f"✓ Retrained models cached with key: {cache_key}")
            else:
                print("The run did not save Retrained history; skipping the model history cache.")

        except Exception as e:
            print(f"Retraining failed: {e}")
            import traceback
            traceback.print_exc()
            return None

    # Record retraining and its stage timings.
    record_train_breakdown('retrain', retrain_results)
    time_logger.end_phase("retraining")
    time_logger.record_duration("retraining_time", retrain_time)

    # Report cache usage.
    if experiment_idx == 0:
        cache_manager.print_cache_info()


    # =============================================
    # Phase 3: unlearning.
    # =============================================
    print("\n" + "=" * 60)
    print("PHASE 3: Unlearning (Unlearned Model)")
    print("=" * 60)

    time_logger.start_phase("unlearning")

    print(f"\nRunning unlearning (mode: {FL_params.unlearning_mode}, algorithm: {FL_params.unlearning_algorithm})...")

    # Configure the unlearning method.
    original_if_unlearning = FL_params.if_unlearning
    FL_params.if_unlearning = True

    try:
        all_global_client_models = original_results['all_global_client_models']
        all_global_server_models = original_results['all_global_server_models']

        if all_global_client_models:
            print(f"Original history: {len(all_global_client_models)} epochs (0 through {len(all_global_client_models) - 1})")
        else:
            print("Original model history was not saved; FedEraser and FedRecovery reconstruct checkpoints from deltas as needed.")

        # Time the unlearning algorithm separately from selection, testing, and saving.
        unlearning_algorithm_start = time.time()
        unlearn_global_client_models, unlearn_global_server_models, delta_t_epochs = sfl_unlearning_with_mode(
            all_global_client_models,
            all_global_server_models,
            selected_client_loaders,
            val_loader,
            test_loader,
            FL_params,
            retrain_global_client_models=retrain_global_client_models,
            retrain_global_server_models=retrain_global_server_models,
        )
        unlearning_algorithm_time = time.time() - unlearning_algorithm_start
        time_logger.record_duration("unlearning_algorithm_time", unlearning_algorithm_time)

        print(f"Unlearning complete: generated {len(unlearn_global_client_models)} candidate checkpoints")
        print(f"Checkpoint epochs: {delta_t_epochs}")

    except Exception as e:
        print(f"Unlearning failed: {e}")
        import traceback
        traceback.print_exc()
        return None

    # Time validation-based checkpoint selection separately.
    unlearning_selection_start = time.time()
    selection_result = select_best_unlearned_model(
        unlearn_global_client_models,
        unlearn_global_server_models,
        delta_t_epochs,
        val_loader,
        FL_params,
        is_non_iid=is_non_iid,
        forget_class=forget_class
    )
    unlearning_selection_time = time.time() - unlearning_selection_start
    time_logger.record_duration("unlearning_model_selection_time", unlearning_selection_time)

    best_unlearn_epoch = selection_result['best_epoch']
    best_unlearn_val_acc = selection_result['best_val_acc']
    best_unlearn_forget_acc = selection_result['best_forget_acc']
    best_unlearn_other_class_acc = selection_result.get('best_other_class_acc')
    best_unlearn_forget_acc_threshold = selection_result.get('best_forget_acc_threshold')
    best_unlearn_forget_threshold_satisfied = selection_result.get('best_forget_threshold_satisfied', False)
    best_unlearn_client_model = selection_result['best_client_model']
    best_unlearn_server_model = selection_result['best_server_model']
    unlearn_validation_accuracies = selection_result['validation_accuracies']
    unlearn_validation_records = selection_result['validation_records']
    unlearn_selection_strategy = selection_result['strategy']

    # Time testing of the selected unlearning checkpoint separately.
    print(f"\nTesting the best validation checkpoint (epoch {best_unlearn_epoch}):")
    unlearning_final_test_start = time.time()
    unlearn_test_loss, unlearn_test_acc = SFL_test(
        best_unlearn_client_model, best_unlearn_server_model, test_loader, FL_params
    )
    unlearning_final_test_time = time.time() - unlearning_final_test_start
    time_logger.record_duration("unlearning_final_test_time", unlearning_final_test_time)
    print(f"  Test Loss: {unlearn_test_loss:.4f}, Test Acc: {unlearn_test_acc:.2f}%")
    print(f"  Final test time: {unlearning_final_test_time:.2f}s")

    # Save the selected unlearning checkpoint.
    unlearn_model_info = {
        'epoch': best_unlearn_epoch,
        'val_accuracy': best_unlearn_val_acc,
        'test_accuracy': unlearn_test_acc,
        'test_loss': unlearn_test_loss,
        'client_model': best_unlearn_client_model,
        'server_model': best_unlearn_server_model,
        'validation_accuracies': unlearn_validation_accuracies,
        'validation_records': unlearn_validation_records,
        'delta_t_epochs': delta_t_epochs,
        'selection_strategy': unlearn_selection_strategy,
        'best_forget_accuracy': best_unlearn_forget_acc,
        'best_other_class_accuracy': best_unlearn_other_class_acc,
        'best_forget_accuracy_threshold': best_unlearn_forget_acc_threshold,
        'best_forget_threshold_satisfied': best_unlearn_forget_threshold_satisfied,
        'config': {
            'dataset': FL_params.data_name,
            'client_model_layers': getattr(FL_params, 'client_model_layers', 2),
            'training_signature': current_training_signature,
            'unlearning_mode': FL_params.unlearning_mode,
            'unlearning_algorithm': FL_params.unlearning_algorithm,
            'unlearn_model_selection_strategy': unlearn_selection_strategy,
            'forget_client_idx': FL_params.forget_client_idx,
            'unlearn_forget_acc_threshold': getattr(FL_params, 'unlearn_forget_acc_threshold', 5.0),
            'save_interval': getattr(FL_params, 'save_interval', 1),
            'forget_local_epoch_ratio': getattr(FL_params, 'forget_local_epoch_ratio', 0.5),
            'fugas_unlearn_rounds': getattr(FL_params, 'fugas_unlearn_rounds', None),
            'fugas_tau': getattr(FL_params, 'fugas_tau', None),
            'fugas_step_size': getattr(FL_params, 'fugas_step_size', None),
            'fugas_posttrain_rounds': getattr(FL_params, 'fugas_posttrain_rounds', None),
            'not_recovery_mode': getattr(FL_params, 'not_recovery_mode', None),
            'not_retain_R_protect_top_m': getattr(FL_params, 'not_retain_R_protect_top_m', 3),
            'not_forget_exclusive_power': getattr(FL_params, 'not_forget_exclusive_power', 1.0),
            'not_forget_exclusive_ratio': getattr(FL_params, 'not_forget_exclusive_ratio', 0.0),
            'not_fda_margin': getattr(FL_params, 'not_fda_margin', None),
            'not_fda_lambda_avoid': getattr(FL_params, 'not_fda_lambda_avoid', None),
            'not_fda_lambda_prob': getattr(FL_params, 'not_fda_lambda_prob', None),
            'not_fda_lambda_entropy': getattr(FL_params, 'not_fda_lambda_entropy', None),
            'not_fda_lambda_retain': getattr(FL_params, 'not_fda_lambda_retain', None),
            'not_fda_lambda_anchor': getattr(FL_params, 'not_fda_lambda_anchor', None),
            'not_fda_post_recovery_rounds': getattr(FL_params, 'not_fda_post_recovery_rounds', None),
            'mode_lambda': getattr(FL_params, 'mode_lambda', None),
            'mode_degrade_rounds': getattr(FL_params, 'mode_degrade_rounds', None),
            'mode_total_rounds': getattr(FL_params, 'mode_total_rounds', None),
            'mode_target_scope': getattr(FL_params, 'mode_target_scope', None),
            'mode_main_lr': getattr(FL_params, 'mode_main_lr', None),
            'mode_degradation_lr': getattr(FL_params, 'mode_degradation_lr', None)
        }
    }

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    model_filename = f"best_unlearned_model_{timestamp}.pkl"
    model_path = os.path.join(f"{model_base_dir}/unlearned", model_filename)

    unlearning_model_save_start = time.time()
    with open(model_path, 'wb') as f:
        pickle.dump(unlearn_model_info, f)
    unlearning_model_save_time = time.time() - unlearning_model_save_start
    time_logger.record_duration("unlearning_model_save_time", unlearning_model_save_time)

    print(f"\nSaved the best validation checkpoint to: {model_path}")
    print(f"Best epoch: {best_unlearn_epoch}, validation accuracy {best_unlearn_val_acc:.2f}%")
    if best_unlearn_forget_acc is not None:
        print(f"Forgotten-class accuracy at the selected checkpoint: {best_unlearn_forget_acc:.2f}%")

    # Keep a reference to the final model.
    final_unlearn_client_model = best_unlearn_client_model
    final_unlearn_server_model = best_unlearn_server_model

    # Finish timing unlearning.
    time_logger.end_phase("unlearning")

    # Restore the original parameters.
    FL_params.if_unlearning = original_if_unlearning

    # =============================================
    # Phase 4: confirm MIA model availability.
    # =============================================
    print("\n" + "=" * 60)
    print("PHASE 4: MIA Attack Model Status")
    print("=" * 60)
    if 'attack_model' in locals() and attack_model is not None:
        print("The MIA model was fitted after Original training; reuse it here.")
    else:
        print("Warning: no MIA model; recording zero for MIA_Precision and MIA_Recall.")

    # =============================================
    # Phase 5: evaluate all models.
    # =============================================
    print("\n" + "=" * 60)
    print("PHASE 5: Evaluating All Models")
    print("=" * 60)
    print("Note: Evaluating each epoch on validation set, then saved models on test set")

    # Initialize evaluation outputs.
    original_test_loss = original_test_acc = 0.0
    original_class_acc = {}
    original_forget_acc = 0.0

    retrain_test_loss = retrain_test_acc = 0.0
    retrain_class_acc = {}
    retrain_forget_acc = 0.0

    unlearn_test_loss = unlearn_test_acc = 0.0
    unlearn_class_acc = {}
    unlearn_forget_acc = 0.0

    time_logger.start_phase("model_evaluation")

    # Build the experiment configuration.
    experiment_config = {
        'dataset': FL_params.data_name,
        'client_model_layers': getattr(FL_params, 'client_model_layers', 2),
        'training_signature': current_training_signature,
        'num_clients': FL_params.N_client,
        'global_epochs': FL_params.global_epoch,
        'local_epochs': FL_params.local_epoch,
        'forget_client_idx': FL_params.forget_client_idx,
        'forget_class': forget_class if FL_params.data_distribution != "iid" else -1,
        'seed': FL_params.seed,
        'timestamp': time.strftime("%Y-%m-%d %H:%M:%S"),
        'data_distribution': FL_params.data_distribution,
        'unlearning_mode': FL_params.unlearning_mode,
        'unlearning_algorithm': FL_params.unlearning_algorithm,
        'unlearn_model_selection_strategy': resolve_unlearn_model_selection_strategy(FL_params),
        'local_batch_size': FL_params.local_batch_size,
        'test_batch_size': FL_params.test_batch_size,
        'local_lr': FL_params.local_lr,
        'forget_local_epoch_ratio': getattr(FL_params, 'forget_local_epoch_ratio', 0.5),
        'reserve_performance': getattr(FL_params, 'reserve_performance', 0),
        'save_interval': getattr(FL_params, 'save_interval', 1),
        'fugas_unlearn_rounds': getattr(FL_params, 'fugas_unlearn_rounds', 40),
        'fugas_tau': getattr(FL_params, 'fugas_tau', 1.0),
        'fugas_step_size': getattr(FL_params, 'fugas_step_size', 1e-4),
        'fugas_posttrain_rounds': getattr(FL_params, 'fugas_posttrain_rounds', 0),
        'fugas_projection_passes': getattr(FL_params, 'fugas_projection_passes', 3),
        'mode_lambda': getattr(FL_params, 'mode_lambda', 0.95),
        'mode_degrade_rounds': getattr(FL_params, 'mode_degrade_rounds', 5),
        'mode_total_rounds': getattr(FL_params, 'mode_total_rounds', 40),
        'mode_target_scope': getattr(FL_params, 'mode_target_scope', 'client'),
        'mode_main_lr': getattr(FL_params, 'mode_main_lr', 5e-4),
        'mode_degradation_lr': getattr(FL_params, 'mode_degradation_lr', 1e-1),
        'not_finetune_rounds': getattr(FL_params, 'not_finetune_rounds', 40),
        'not_recovery_mode': getattr(FL_params, 'not_recovery_mode', 'fedavg'),
        'not_fedosd_projection_strength': getattr(FL_params, 'not_fedosd_projection_strength', 0.1),
        'not_fedosd_recovery_lr_multiplier': getattr(FL_params, 'not_fedosd_recovery_lr_multiplier', 10.0),
        'not_retain_R_beta': getattr(FL_params, 'not_retain_R_beta', 0.25),
        'not_retain_R_lambda': getattr(FL_params, 'not_retain_R_lambda', 0.01),
        'not_retain_R_epsilon': getattr(FL_params, 'not_retain_R_epsilon', 1e-8),
        'not_forget_R_beta': getattr(FL_params, 'not_forget_R_beta', 0.99),
        'not_forget_R_lambda': getattr(FL_params, 'not_forget_R_lambda', 0.01),
        'not_retain_R_protect_top_m': getattr(FL_params, 'not_retain_R_protect_top_m', 3),
        'not_forget_exclusive_power': getattr(FL_params, 'not_forget_exclusive_power', 1.0),
        'not_forget_exclusive_ratio': getattr(FL_params, 'not_forget_exclusive_ratio', 0.0),
        'not_fda_margin': getattr(FL_params, 'not_fda_margin', 0.5),
        'not_fda_lambda_avoid': getattr(FL_params, 'not_fda_lambda_avoid', 0.5),
        'not_fda_lambda_prob': getattr(FL_params, 'not_fda_lambda_prob', 0.05),
        'not_fda_lambda_entropy': getattr(FL_params, 'not_fda_lambda_entropy', 0.02),
        'not_fda_lambda_retain': getattr(FL_params, 'not_fda_lambda_retain', 2.0),
        'not_fda_lambda_anchor': getattr(FL_params, 'not_fda_lambda_anchor', 0.01),
        'not_fda_epsilon': getattr(FL_params, 'not_fda_epsilon', 1e-8),
        'not_fda_post_recovery_rounds': getattr(FL_params, 'not_fda_post_recovery_rounds', 10),
        'use_history_alpha': getattr(FL_params, 'use_history_alpha', False),
        'use_alpha_for_layer_selection': getattr(FL_params, 'use_alpha_for_layer_selection', True),
        'fixed_negation_alpha': getattr(FL_params, 'fixed_negation_alpha', None),
        'lambda_phys': getattr(FL_params, 'lambda_phys', 0.5),
        'lambda_mag': getattr(FL_params, 'lambda_mag', 0.5),
        'negation_strategy': getattr(FL_params, 'negation_strategy', 'single_end_once'),
        'negation_target': getattr(FL_params, 'negation_target', 'layer'),
        'top_k_layer': getattr(FL_params, 'top_k_layer', 1),
        'top_k_channel': getattr(FL_params, 'top_k_channel', 1),
        'top_k_neuron': getattr(FL_params, 'top_k_neuron', 1),
        'negation_ratio': getattr(FL_params, 'negation_ratio', 0.0),
        'alpha_negation_gate_mode': getattr(FL_params, 'alpha_negation_gate_mode', 'raw_r'),
        'alpha_gate_posterior_threshold': getattr(
            FL_params,
            'alpha_gate_posterior_threshold',
            0.5,
        ),
        'alpha_gate_epsilon': getattr(FL_params, 'alpha_gate_epsilon', 1e-6),
        'sure_use_dual_R': getattr(FL_params, 'sure_use_dual_R', True),
        'sure_dual_R_gamma': getattr(FL_params, 'sure_dual_R_gamma', 1.0),
        'alpha_smooth_beta': getattr(FL_params, 'alpha_smooth_beta', 0.9),
        'sure_alpha_source': getattr(FL_params, 'sure_alpha_source', 'temporal_beta_local_epoch_update_history'),
        'sure_compute_all_client_alpha': getattr(FL_params, 'sure_compute_all_client_alpha', True),
        'sure_online_alpha': getattr(FL_params, 'sure_online_alpha', True),
        'sure_keep_update_history': getattr(FL_params, 'sure_keep_update_history', False),
        'sure_online_release_state_after_finalize': getattr(
            FL_params, 'sure_online_release_state_after_finalize', True
        ),
        'sure_importance_method': getattr(FL_params, 'sure_importance_method', 'online_fisher'),
        'sure_fisher_importance_mode': getattr(
            FL_params, 'sure_fisher_importance_mode', 'fisher_parameter_magnitude2'
        ),
        'sure_fisher_log_compression': getattr(
            FL_params, 'sure_fisher_log_compression', True
        ),
        'sure_fisher_R_lower_percentile': getattr(
            FL_params, 'sure_fisher_R_lower_percentile', 1.0
        ),
        'sure_fisher_R_upper_percentile': getattr(
            FL_params, 'sure_fisher_R_upper_percentile', 99.0
        ),
        'sure_fisher_epsilon': getattr(FL_params, 'sure_fisher_epsilon', 1e-12),
        'sure_weight_only_importance': getattr(
            FL_params, 'sure_weight_only_importance', False
        ),
        'sure_wanda_log_compression': getattr(
            FL_params, 'sure_wanda_log_compression', True
        ),
        'sure_wanda_R_lower_percentile': getattr(
            FL_params, 'sure_wanda_R_lower_percentile', 1.0
        ),
        'sure_wanda_R_upper_percentile': getattr(
            FL_params, 'sure_wanda_R_upper_percentile', 99.0
        ),
        'sure_wanda_epsilon': getattr(FL_params, 'sure_wanda_epsilon', 1e-12),
        'sure_feature_formula_version': getattr(
            FL_params, 'sure_feature_formula_version', 'independent_causal_v1'
        ),
        'sure_direction_ema_rho': getattr(FL_params, 'sure_direction_ema_rho', 0.9),
        'sure_recency_ema_rho': getattr(FL_params, 'sure_recency_ema_rho', 0.9),
        'sure_temporal_intra_round_aggregation': getattr(FL_params, 'sure_temporal_intra_round_aggregation', 'weighted_mean_max'),
        'sure_temporal_intra_round_max_mix': getattr(FL_params, 'sure_temporal_intra_round_max_mix', 0.3),
        'sure_rupd_clip_percentile': getattr(FL_params, 'sure_rupd_clip_percentile', 99.0),
        'sure_grow_clip_percentile': getattr(FL_params, 'sure_grow_clip_percentile', 99.0),
        'sure_temporal_max_rounds': getattr(FL_params, 'sure_temporal_max_rounds', 0),
        'sure_beta_min': getattr(FL_params, 'sure_beta_min', 0.50),
        'sure_beta_max': getattr(FL_params, 'sure_beta_max', 0.98),
        'sure_beta_early': getattr(FL_params, 'sure_beta_early', 0.85),
        'sure_beta_late': getattr(FL_params, 'sure_beta_late', 0.97),
        'sure_beta_tau': getattr(FL_params, 'sure_beta_tau', 3.0),
        'sure_beta_eta': getattr(FL_params, 'sure_beta_eta', 0.25),
        'sure_beta_response_new': getattr(FL_params, 'sure_beta_response_new', 1.0),
        'sure_beta_response_late': getattr(FL_params, 'sure_beta_response_late', 0.5),
        'sure_update_group_aggregation': getattr(FL_params, 'sure_update_group_aggregation', 'max'),
        'sure_max_update_groups': getattr(FL_params, 'sure_max_update_groups', 0),
    }

    # Initialize the workbook writer.
    excel_saver = ExperimentExcelSaver(experiment_config)

    # Check whether to reuse results from a previous workbook.
    should_reuse_excel = (should_reuse_training_state and previous_excel_file and
                          os.path.exists(previous_excel_file))

    if should_reuse_excel:
        print(f"\n{'=' * 60}")
        print("REUSING PREVIOUS EXCEL DATA")
        print(f"{'=' * 60}")
        print(f"Experiment index: {experiment_idx}")
        print(f"Reusing workbook: {previous_excel_file}")

        # Try reading previous results.
        success = excel_saver.load_from_excel(previous_excel_file)

        if success:
            print("Loaded previous results; evaluating only the unlearned model")
            skip_original_eval = True
            skip_retrained_eval = True
        else:
            print("Warning: could not reuse workbook results; evaluating all models")
            skip_original_eval = False
            skip_retrained_eval = False
    else:
        skip_original_eval = False
        skip_retrained_eval = False

    # =============================================
    # Evaluation helpers.
    # =============================================
    def evaluate_validation_epochs(model_type, client_models, server_models, epochs_list,
                                   attack_model=None, skip_mia=False):
        """Evaluate the specified model history on validation data.
        ;; model_type is Original, Retrained, or Unlearned. client_models
        and server_models supply the endpoints at epochs_list. Pass
        attack_model for MIA unless skip_mia is set."""
        print(f"\nEvaluating {model_type} Model (Epoch by Epoch on VALIDATION Set)")
        print("-" * 60)

        for idx, epoch_idx in enumerate(epochs_list):
            if idx >= len(client_models):
                break

            client_model = client_models[idx]
            server_model = server_models[idx]

            try:
                # Compute overall and per-class validation accuracy.
                # Include Class_0 through Class_9 for IID as well as non-IID tasks.
                if getattr(FL_params, 'show_class_acc', True):
                    val_loss, val_acc, class_accuracies = SFL_test_per_class(
                        client_model, server_model, val_loader, FL_params
                    )
                    class_accuracies = {int(k): float(v) for k, v in class_accuracies.items()}
                    forget_class_acc = class_accuracies.get(forget_class, 0.0) if forget_class >= 0 else 0.0
                else:
                    val_loss, val_acc = SFL_test(client_model, server_model, val_loader, FL_params)
                    forget_class_acc = 0.0
                    class_accuracies = {}

                # Evaluate membership inference.
                if attack_model is not None and not skip_mia:
                    mia_precision, mia_recall, mia_accuracy, mia_f1, mia_auc = sfl_attack(
                        client_model, server_model, attack_model,
                        selected_client_loaders, val_loader, FL_params
                    )
                else:
                    mia_precision = mia_recall = mia_accuracy = mia_f1 = mia_auc = 0.0

                # Evaluate privacy metrics.
                privacy_metrics = evaluate_sfl_privacy(
                    client_model, server_model,
                    selected_client_loaders, val_loader, FL_params
                )
                info_leakage_risk = privacy_metrics.get('info_leakage_risk', 0)
                output_entropy = privacy_metrics.get('output_entropy', 0)

            except Exception as e:
                print(f"{model_type} evaluation failed at epoch {epoch_idx}: {e}")

            # Build the validation row with per-class accuracy.
            metric_dict = {
                'Model_Type': model_type,
                'Epoch': epoch_idx,
                'Accuracy(%)': val_acc,
                'Loss': val_loss,
                'MIA_Precision': mia_precision,
                'MIA_Recall': mia_recall,
                'Info_Leakage_Risk': info_leakage_risk,
                'Output_Entropy': output_entropy,
                'Class_Accuracies': class_accuracies  # Include per-class accuracy.
            }

            if is_non_iid and FL_params.show_class_acc:  # Use the partition flag from the enclosing scope.
                metric_dict['Forget_Class_Acc(%)'] = forget_class_acc

            # Add the validation row to the workbook.
            excel_saver.add_validation_metric(metric_dict)

            # Log evaluation progress periodically.
            if epoch_idx % 10 == 0 or idx == len(client_models) - 1:
                print(f"{model_type} Epoch {epoch_idx:3d} | Val Acc: {val_acc:6.2f}%")

    def evaluate_security_metrics_for_excel(model_type, client_model, server_model, eval_loader, eval_split='validation'):
        """Evaluate benchmark MIA and privacy metrics for workbook export.
        ;; With save_global_model_history disabled, metrics can be computed
        only for the checkpoints still available. This function fills the
        selected epoch row in Main_Results and the Test_Results sheet."""
        metrics = {
            'MIA_Precision': 0.0,
            'MIA_Recall': 0.0,
            'MIA_Accuracy': 0.0,
            'MIA_F1_Score': 0.0,
            'MIA_AUC_ROC': 0.0,
            'Info_Leakage_Risk': 0.0,
            'Output_Entropy': 0.0,
        }

        try:
            if attack_model is not None:
                mia_precision, mia_recall, mia_accuracy, mia_f1, mia_auc = sfl_attack(
                    client_model, server_model, attack_model,
                    selected_client_loaders, eval_loader, FL_params
                )
                metrics.update({
                    'MIA_Precision': float(mia_precision),
                    'MIA_Recall': float(mia_recall),
                    'MIA_Accuracy': float(mia_accuracy),
                    'MIA_F1_Score': float(mia_f1),
                    'MIA_AUC_ROC': float(mia_auc),
                })
            else:
                print(f"Warning: skipping MIA for {model_type} on {eval_split}: no MIA model.")
        except Exception as e:
            print(f"Warning: MIA failed for {model_type} on {eval_split}; recording zeros: {e}")

        try:
            privacy_metrics = evaluate_sfl_privacy(
                client_model, server_model,
                selected_client_loaders, eval_loader, FL_params
            )
            metrics['Info_Leakage_Risk'] = float(privacy_metrics.get('info_leakage_risk', 0.0))
            metrics['Output_Entropy'] = float(privacy_metrics.get('output_entropy', 0.0))
        except Exception as e:
            print(f"Warning: privacy evaluation failed for {model_type} on {eval_split}; recording zeros: {e}")

        return metrics

    def add_precomputed_epoch_metrics(model_type, epoch_metrics, security_metrics_by_epoch=None):
        """Write validation rows from metrics recorded during training.
        ;; Merge security_metrics_by_epoch only for epochs with metrics from
        an available checkpoint; do not synthesize metrics for other epochs."""
        if not epoch_metrics:
            print(f"Warning: no reusable epoch_metrics for {model_type}; skipping per-epoch validation rows.")
            return
        security_metrics_by_epoch = security_metrics_by_epoch or {}
        print(f"\nUsing precomputed {model_type} epoch metrics from in-place evaluation")
        print("-" * 60)
        for metric in epoch_metrics:
            # Training records per-class accuracies in epoch_metrics without model history.
            # Copy them to the workbook to preserve the Original and Retrained class metrics.
            raw_class_accuracies = (
                metric.get('val_class_accuracies')
                or metric.get('class_accuracies')
                or metric.get('Class_Accuracies')
                or {}
            )
            class_accuracies = {}
            if isinstance(raw_class_accuracies, dict):
                for class_key, class_value in raw_class_accuracies.items():
                    try:
                        class_accuracies[int(class_key)] = float(class_value)
                    except (TypeError, ValueError):
                        continue

            if forget_class >= 0:
                forget_class_acc = metric.get('forget_class_acc', None)
                if forget_class_acc is None:
                    forget_class_acc = class_accuracies.get(forget_class, 0.0)
            else:
                forget_class_acc = 0.0

            epoch_idx = int(metric.get('epoch', 0))
            security_metrics = security_metrics_by_epoch.get(epoch_idx, {})

            def _security_value(key, default=0.0):
                if key in security_metrics:
                    return security_metrics.get(key, default)
                return metric.get(key, default)

            metric_dict = {
                'Model_Type': model_type,
                'Epoch': epoch_idx,
                'Accuracy(%)': metric.get('val_acc', 0.0),
                'Loss': metric.get('val_loss', 0.0),
                # SFL_Retrain records epoch MIA directly during training.
                # By default, only the final Original epoch receives separately computed MIA.
                'MIA_Precision': _security_value('MIA_Precision', 0.0),
                'MIA_Recall': _security_value('MIA_Recall', 0.0),
                'Info_Leakage_Risk': _security_value('Info_Leakage_Risk', 0.0),
                'Output_Entropy': _security_value('Output_Entropy', 0.0),
                'Class_Accuracies': class_accuracies,
            }
            if is_non_iid and FL_params.show_class_acc:
                metric_dict['Forget_Class_Acc(%)'] = forget_class_acc
            excel_saver.add_validation_metric(metric_dict)
            val_acc = metric_dict['Accuracy(%)']
            test_acc = metric.get('test_acc', None)
            if epoch_idx % 10 == 0 or epoch_idx == epoch_metrics[-1].get('epoch'):
                if test_acc is None:
                    print(f"{model_type} Epoch {epoch_idx:3d} | Val Acc: {val_acc:6.2f}%")
                else:
                    print(f"{model_type} Epoch {epoch_idx:3d} | Val Acc: {val_acc:6.2f}% | Test Acc: {test_acc:6.2f}%")

    def evaluate_best_model_on_test(model_type, client_model, server_model,
                                    best_epoch, best_val_acc, test_loader):
        """Return test loss, accuracy, per-class accuracy, and forgotten-class accuracy."""
        print(f"\nEvaluating Saved {model_type} Model on TEST Set (Epoch {best_epoch})...")

        try:
            # Compute overall and per-class test accuracy.
            test_loss, test_acc, class_accuracies = SFL_test_per_class(
                client_model, server_model, test_loader, FL_params
            )

            forget_class_acc = class_accuracies.get(forget_class, 0.0) if forget_class >= 0 else 0.0

            print(f"  {model_type} Model Test Acc: {test_acc:.2f}%")

            # Include test-set MIA and privacy metrics.
            # Evaluate only the selected checkpoint; model history is not needed.
            security_metrics = evaluate_security_metrics_for_excel(
                model_type, client_model, server_model, test_loader, eval_split='test'
            )

            # Build the test result row.
            test_dict = {
                'Model_Type': model_type,
                'Best_Epoch': best_epoch,
                'Val_Accuracy': best_val_acc,
                'Test_Accuracy': test_acc,
                'Test_Loss': test_loss,
                'MIA_Precision': security_metrics.get('MIA_Precision', 0.0),
                'MIA_Recall': security_metrics.get('MIA_Recall', 0.0),
                'Info_Leakage_Risk': security_metrics.get('Info_Leakage_Risk', 0.0),
                'Output_Entropy': security_metrics.get('Output_Entropy', 0.0),
                'Class_Accuracies': class_accuracies  # Include per-class accuracy.
            }

            if is_non_iid:  # Use the partition flag from the enclosing scope.
                test_dict['Forget_Class_Acc'] = forget_class_acc

            # Add the validation row to the workbook.
            excel_saver.add_test_result(test_dict)

            return test_loss, test_acc, class_accuracies, forget_class_acc

        except Exception as e:
            print(f"{model_type} test evaluation failed: {e}")
            return 0.0, 0.0, {}, 0.0

    # =============================================
    # Evaluate Original.
    # =============================================
    # Evaluate saved epochs on validation data.
    if not skip_original_eval:
        # Use training-time epoch_metrics when no checkpoints were saved.
        if all_global_client_models and all_global_server_models:
            evaluate_validation_epochs(
                model_type='Original',
                client_models=all_global_client_models,
                server_models=all_global_server_models,
                epochs_list=list(range(len(all_global_client_models))),
                attack_model=attack_model
            )
        else:
            # With no model history, evaluate MIA and privacy only for the final Original model.
            # No Original per-epoch MIA evaluation is required.
            original_epoch_metrics = original_results.get('epoch_metrics', [])
            original_final_epoch = int(original_epoch_metrics[-1].get('epoch', best_original_epoch)) if original_epoch_metrics else int(best_original_epoch)
            if 'final_model' in original_results:
                original_final_client_for_security = original_results['final_model'].get('client', final_sfl_client_model)
                original_final_server_for_security = original_results['final_model'].get('server', final_sfl_server_model)
            else:
                original_final_client_for_security = final_sfl_client_model
                original_final_server_for_security = final_sfl_server_model
            original_security_by_epoch = {
                original_final_epoch: evaluate_security_metrics_for_excel(
                    'Original', original_final_client_for_security, original_final_server_for_security,
                    val_loader, eval_split='validation_final_epoch'
                )
            }
            add_precomputed_epoch_metrics(
                'Original', original_epoch_metrics, original_security_by_epoch
            )

        # Evaluate the selected checkpoint on test data.
        original_test_loss, original_test_acc, original_class_acc, original_forget_acc = evaluate_best_model_on_test(
            model_type='Original',
            client_model=final_sfl_client_model,
            server_model=final_sfl_server_model,
            best_epoch=best_original_epoch,
            best_val_acc=best_original_val_acc,
            test_loader=test_loader
        )
    else:
        print(f"\nSkipped Original evaluation: reusing workbook rows")
        print(f"Best epoch: {best_original_epoch}, validation accuracy {best_original_val_acc:.2f}%")


    # =============================================
    # Evaluate Retrained.
    # =============================================
    if not skip_retrained_eval:
        # Use retraining-time epoch_metrics if model history was not saved.
        if retrain_global_client_models and retrain_global_server_models:
            evaluate_validation_epochs(
                model_type='Retrained',
                client_models=retrain_global_client_models,
                server_models=retrain_global_server_models,
                epochs_list=list(range(len(retrain_global_client_models))),
                attack_model=attack_model
            )
        else:
            # With no saved Retrained history, SFL_Retrain should have recorded per-epoch
            # MIA and privacy metrics in epoch_metrics. Reuse those values directly.
            retrain_epoch_metrics = retrain_results.get('epoch_metrics', [])
            has_epoch_mia = any(
                float(m.get('MIA_Precision', 0.0) or 0.0) != 0.0
                or float(m.get('MIA_Recall', 0.0) or 0.0) != 0.0
                or float(m.get('Output_Entropy', 0.0) or 0.0) != 0.0
                for m in retrain_epoch_metrics
            )
            retrain_security_by_epoch = {}
            if not has_epoch_mia:
                print("Warning: Retrained epoch_metrics lack per-epoch MIA, possibly from a legacy cache. Evaluating best_epoch only; clear the cache to recompute per-epoch metrics.")
                retrain_security_by_epoch = {
                    int(best_retrain_epoch): evaluate_security_metrics_for_excel(
                        'Retrained', final_retrain_client_model, final_retrain_server_model,
                        val_loader, eval_split='validation_best_epoch_fallback'
                    )
                }
            add_precomputed_epoch_metrics(
                'Retrained', retrain_epoch_metrics, retrain_security_by_epoch
            )

        # Evaluate the selected checkpoint on test data.
        retrain_test_loss, retrain_test_acc, retrain_class_acc, retrain_forget_acc = evaluate_best_model_on_test(
            model_type='Retrained',
            client_model=final_retrain_client_model,
            server_model=final_retrain_server_model,
            best_epoch=best_retrain_epoch,
            best_val_acc=best_retrain_val_acc,
            test_loader=test_loader
        )
    else:
        print(f"\nSkipped Retrained evaluation: reusing workbook rows")
        print(f"Best epoch: {best_retrain_epoch}, validation accuracy {best_retrain_val_acc:.2f}%")

    # =============================================
    # Evaluate the unlearned model.
    # =============================================
    # Evaluate each selected interval checkpoint on validation data.
    print(f"\nEvaluating Unlearned Model (Epoch by Epoch on VALIDATION Set)")
    print(f"Δt points: {len(delta_t_epochs)}")
    print("-" * 60)

    evaluate_validation_epochs(
        model_type='Unlearned',
        client_models=unlearn_global_client_models,
        server_models=unlearn_global_server_models,
        epochs_list=delta_t_epochs,
        attack_model=attack_model
    )

    # Evaluate the selected checkpoint on test data.
    unlearn_test_loss, unlearn_test_acc, unlearn_class_acc, unlearn_forget_acc = evaluate_best_model_on_test(
        model_type='Unlearned',
        client_model=final_unlearn_client_model,
        server_model=final_unlearn_server_model,
        best_epoch=best_unlearn_epoch,
        best_val_acc=best_unlearn_val_acc,
        test_loader=test_loader
    )

    # =============================================
    # Write and summarize the workbook.
    # =============================================

    # Attach timing statistics.
    excel_saver.set_time_statistics(time_logger.durations)

    # Save the workbook.
    excel_file = excel_saver.save_to_excel()

    # Finish timing evaluation.
    time_logger.end_phase("model_evaluation")

    # =============================================
    # Summarize and save the run.
    # =============================================
    print("\n" + "=" * 60)
    print("Final Statistics and Saving")
    print("=" * 60)

    time_logger.start_phase("final_saving")

    """Save experiment results."""
    print("\nSaving results to files...")

    # Save the stage timings.
    time_log_file = time_logger.save_to_file()

    # Finish timing artifact writes.
    time_logger.end_phase("final_saving")

    # Compute total runtime.
    total_end_time = time.time()
    total_time = total_end_time - total_start_time
    time_logger.record_duration("total_experiment", total_time)

    # Report timing statistics.
    time_logger.print_summary()

    # Report test results.
    print("\n" + "=" * 60)
    print("DETAILED TEST RESULTS (10 Classes)")
    print("=" * 60)

    # Summarize test results.
    if excel_saver.test_results:
        print("\nPer-Class Accuracy on Test Set:")
        print("-" * 50)

        for test_result in excel_saver.test_results:
            model_type = test_result.get('Model_Type', 'Unknown')
            test_acc = test_result.get('Test_Accuracy(%)', 0)
            val_acc = test_result.get('Val_Accuracy(%)', 0)
            best_epoch = test_result.get('Best_Epoch', 0)

            print(f"\n{model_type} Model:")
            print(f"Best epoch: {best_epoch}")
            print(f"Validation accuracy: {val_acc:.2f}%")
            print(f"Test accuracy: {test_acc:.2f}%")
            print("Per-class accuracy:")

            # Report accuracy by class.
            for class_idx in range(10):
                class_key = f'Class_{class_idx}(%)'
                class_acc = test_result.get(class_key, 0.0)

                if is_non_iid and class_idx == forget_class:  # Use the partition flag from the enclosing scope.
                    print(f"    Class {class_idx}: {class_acc:.2f}%  ← FORGET CLASS")
                else:
                    print(f"    Class {class_idx}: {class_acc:.2f}%")

    # Compute forgetting metrics.
    print("\n" + "=" * 60)
    print("FORGETTING EFFECTIVENESS ANALYSIS")
    print("=" * 60)

    # Collect test results.
    test_results_by_model = {}
    for test_result in excel_saver.test_results:
        model_type = test_result.get('Model_Type')
        if model_type:
            test_results_by_model[model_type] = {
                'test_acc': test_result.get('Test_Accuracy(%)', 0),
                'val_acc': test_result.get('Val_Accuracy(%)', 0),
                'best_epoch': test_result.get('Best_Epoch', 0)
            }

    # Summarize overall forgetting.
    if 'Original' in test_results_by_model and 'Unlearned' in test_results_by_model:
        orig = test_results_by_model['Original']
        unlearn = test_results_by_model['Unlearned']

        accuracy_drop = orig['test_acc'] - unlearn['test_acc']
        forgetting_effectiveness = (1 - unlearn['test_acc'] / orig['test_acc']) * 100 if orig['test_acc'] > 0 else 0

        print(f"\nOverall Accuracy Comparison:")
        print(f"  Original Model: {orig['test_acc']:.2f}% (epoch {orig['best_epoch']})")
        print(f"  Unlearned Model: {unlearn['test_acc']:.2f}% (epoch {unlearn['best_epoch']})")
        print(f"  Accuracy Drop: {accuracy_drop:.2f}%")
        print(f"  Forgetting Effectiveness: {forgetting_effectiveness:.2f}%")

    # Compare runtimes.
    if retrain_time > 0 and 'unlearning' in time_logger.durations:
        unlearn_time = time_logger.durations['unlearning']
        time_saving = retrain_time - unlearn_time
        time_efficiency = (1 - unlearn_time / retrain_time) * 100 if retrain_time > 0 else 0

        print(f"\nTime Efficiency Comparison:")
        print(f"  Retraining Time: {retrain_time:.2f} seconds")
        print(f"  Unlearning Time: {unlearn_time:.2f} seconds")
        print(f"  Time Saving: {time_saving:.2f} seconds")
        print(f"  Efficiency: {time_efficiency:.1f}% faster than retraining")

    # Report saved artifacts.
    print("\n" + "=" * 60)
    print("FILES SAVED")
    print("=" * 60)
    print(f"  Excel Results: {excel_file}")
    print(f"  Time Log: {time_log_file}")
    print(f"  Models Directory: {model_base_dir}/")

    # Report workbook contents.
    print(f"\nExcel File Structure:")
    print(f"  1. Main_Results: All validation set results with 10-class accuracies")
    print(f"  2. Test_Results: Test set results with 10-class accuracies")
    print(f"  3. Configuration: Experiment parameters and time statistics")

    print("\n" + "=" * 60)
    print("EXPERIMENT COMPLETED SUCCESSFULLY")
    print("=" * 60)

    # Return the experiment artifacts and metrics.
    return {
        'models': {
            'original': {
                'client': final_sfl_client_model,
                'server': final_sfl_server_model,
                'best_epoch': best_original_epoch,
                'val_acc': best_original_val_acc,
                'test_acc': original_test_acc,
                'test_loss': original_test_loss
            },
            'retrained': {
                'client': final_retrain_client_model,
                'server': final_retrain_server_model,
                'best_epoch': best_retrain_epoch,
                'val_acc': best_retrain_val_acc,
                'test_acc': retrain_test_acc,
                'test_loss': retrain_test_loss
            },
            'unlearned': {
                'client': final_unlearn_client_model,
                'server': final_unlearn_server_model,
                'best_epoch': best_unlearn_epoch,
                'val_acc': best_unlearn_val_acc,
                'test_acc': unlearn_test_acc,
                'test_loss': unlearn_test_loss
            }
        },
        'excel_file': excel_file,
        'training_signature': current_training_signature,
        'time_log_file': time_log_file,
        'time_statistics': time_logger.durations,
        'attack_model': attack_model,
        'original_results': original_results,
        'retrain_results': retrain_results,
        'training_update_history': getattr(FL_params, 'training_update_history', None),
        'mia_from_cache': bool(mia_from_cache),
        'original_from_cache': bool(original_results.get('from_cache', False)),
        'retrained_from_cache': bool(retrain_results.get('from_cache', False)),
        'original_from_reusable_training_state': bool(original_results.get('from_reusable_training_state', False)),
        'retrained_from_reusable_training_state': bool(retrain_results.get('from_reusable_training_state', False)),
        'FL_params': FL_params,
        'time_logger': time_logger,
        'non_iid_info': {
            'is_non_iid': is_non_iid,  # Use the partition flag from the enclosing scope.
            'forget_class': forget_class if is_non_iid else -1
        }
    }



def calculate_final_model_summary(detailed_metrics):
    """Compute summary statistics for final models."""
    if not detailed_metrics:
        return {}

    summary = {}

    import pandas as pd
    df = pd.DataFrame(detailed_metrics)

    # Collect final results by model type.
    for model_type in ['Original', 'Retrained', 'Unlearned']:
        model_df = df[df['Model_Type'] == model_type]

        if len(model_df) > 0:
            # Read metrics from the final epoch.
            final_row = model_df.iloc[-1]
            summary[f'{model_type}_Accuracy'] = round(final_row['Accuracy(%)'], 2)
            summary[f'{model_type}_Loss'] = round(final_row['Loss'], 4)
            summary[f'{model_type}_MIA_Precision'] = round(final_row['MIA_Precision'], 4)
            summary[f'{model_type}_MIA_Recall'] = round(final_row['MIA_Recall'], 4)
            summary[f'{model_type}_Info_Leakage_Risk'] = round(final_row['Info_Leakage_Risk'], 4)
            summary[f'{model_type}_Output_Entropy'] = round(final_row['Output_Entropy'], 4)

            # Include the initial-epoch result if available.
            if len(model_df) > 1:
                first_row = model_df.iloc[0]
                summary[f'{model_type}_Initial_Accuracy'] = round(first_row['Accuracy(%)'], 2)

    return summary


# Summary helpers for the Retrained reference.
def calculate_summary_statistics_with_retrain(detailed_metrics):
    """Compute summary statistics including the Retrained model."""
    if not detailed_metrics:
        return {}

    summary = {}

    import pandas as pd
    df = pd.DataFrame(detailed_metrics)

    # Aggregate by model type.
    for model_type in ['Original', 'Unlearned', 'Retrained']:
        model_df = df[df['Model_Type'] == model_type]

        if len(model_df) > 0:
            summary[f'{model_type}_Final_Accuracy'] = round(model_df['Accuracy(%)'].iloc[-1], 2)
            summary[f'{model_type}_Best_Accuracy'] = round(model_df['Accuracy(%)'].max(), 2)
            summary[f'{model_type}_Avg_MIA_Precision'] = round(model_df['MIA_Precision'].mean(), 2)
            summary[f'{model_type}_Avg_MIA_Recall'] = round(model_df['MIA_Recall'].mean(), 2)
            summary[f'{model_type}_Avg_Info_Leakage_Risk'] = round(model_df['Info_Leakage_Risk'].mean(), 2)
            summary[f'{model_type}_Avg_Output_Entropy'] = round(model_df['Output_Entropy'].mean(), 2)
            summary[f'{model_type}_Num_Epochs'] = len(model_df)

    # Compare runtimes.
    if 'Unlearned_Num_Epochs' in summary and 'Retrained_Num_Epochs' in summary:
        epoch_ratio = summary['Unlearned_Num_Epochs'] / summary['Retrained_Num_Epochs'] if summary[
                                                                                               'Retrained_Num_Epochs'] > 0 else 0
        summary['Unlearned_vs_Retrained_Epoch_Ratio'] = round(epoch_ratio, 2)

    return summary



    # Timing format helper.
def _format_time_value(time_value):
    """Format timings without assuming valid numeric input."""
    if time_value is None:
        return "N/A"
    try:
        # Format numeric input directly.
        if isinstance(time_value, (int, float)):
            return f"{time_value:.1f}s"
        # Try parsing string input as a number.
        else:
            return f"{float(time_value):.1f}s"
    except (ValueError, TypeError):
        return str(time_value) if time_value else "N/A"


def run_non_iid_experiment(config):
    """Run a non-IID experiment."""
    print("\n" + "=" * 60)
    print("NON-IID EXPERIMENT")
    print("=" * 60)

    # Require a client count divisible by ten.
    if config.get('N_client', 10) % 10 != 0:
        config['N_client'] = (config['N_client'] // 10 + 1) * 10
        print(f"Adjusted client count to a multiple of ten: {config['N_client']}")

    # Enable the non-IID flag.
    config['non_iid'] = True

    # Run the experiment.
    results = Split_Federated_Unlearning(config)

    return results




if __name__ == '__main__':
    # Get the cache manager.
    cache_manager = get_cache_manager()
    # CIFAR-10 split ablation: nine client depths and three update modes (27 runs).
    # Client-only keeps the server parameters and BatchNorm buffers fixed.
    base_experiment_config = {
        'data_name': 'cifar10',
        'N_total_client': 20,
        'N_client': 10,
        'global_epoch': 50,
        'local_epoch': 2,
        'local_batch_size': 32,
        'test_batch_size': 32,
        'local_lr': 0.005,
        'forget_client_idx': 0,
        'unlearning_mode': 'client_only',
        'unlearning_algorithm': 'sure',
        'seed': 42,
        'data_distribution': 'mix_class',
        'show_class_acc': True,
        'train_with_test': False,
        'unlearn_model_selection_strategy': 'forget_acc_below_threshold_then_other_class_acc_max',
        'save_interval': 1,
        'use_custom_weights': True,
        'weight_strategy': 'data_size',
        'client_weights': [1] * 10,
        'proximal_mu_client': 0.0,
        'proximal_mu_server': 0.0,
        # Dual-R recovery reads the saved forgotten and retained importance maps.
        'not_finetune_rounds': 40,
        'not_recovery_mode': 'retain_R',
        'not_retain_R_beta': 0.25,
        'not_retain_R_lambda': 0.01,
        'not_retain_R_epsilon': 1e-8,
        'not_forget_R_beta': 0.99,
        'not_forget_R_lambda': 0.01,
        'not_forget_exclusive_ratio': 0.0,
        'not_forget_exclusive_power': 1.0,
        'not_fda_post_recovery_rounds': 0,
        'forget_local_epoch_ratio': 1.0,
        # SURE uses the continuous dual-R gate and -R_F as the perturbation endpoint.
        'use_history_alpha': True,
        'use_alpha_for_layer_selection': True,
        'fixed_negation_alpha': None,
        'negation_strategy': 'single_end_once',
        'negation_target': 'neuron',
        'negation_ratio': 0.0,
        'alpha_negation_gate_mode': 'raw_r',
        'alpha_gate_posterior_threshold': 0.5,
        'sure_use_dual_R': True,
        'sure_dual_R_gamma': 1.0,
        'top_k_layer': 1,
        'use_gamma_negation': False,
        'lambda_phys': 0.5,
        'lambda_mag': 0.5,
        'alpha_smooth_beta': 0.9,
        'sure_online_alpha': True,
        'sure_keep_update_history': False,
        # Fisher modes with suffix 2 run one full estimation pass on the final model.
        'sure_importance_method': 'online_fisher',
        'sure_fisher_importance_mode': 'fisher_parameter_magnitude2',
        'sure_weight_only_importance': True,
        'sure_fisher_log_compression': True,
        'sure_fisher_R_lower_percentile': 1.0,
        'sure_fisher_R_upper_percentile': 99.0,
        'sure_fisher_epsilon': 1e-12,
        'sure_weight_only_importance': False,
        'sure_wanda_log_compression': True,
        'sure_wanda_R_lower_percentile': 1.0,
        'sure_wanda_R_upper_percentile': 99.0,
        'sure_wanda_epsilon': 1e-12,
        'sure_online_release_state_after_finalize': True,
        'sure_feature_formula_version': 'independent_causal_v1',
        'sure_direction_ema_rho': 0.9,
        'sure_recency_ema_rho': 0.9,
        'sure_grow_clip_percentile': 99.0,
    }

    experiments = []
    for client_layers in range(1, 10):
        server_layers = 10 - client_layers
        for unlearning_mode, mode_label in (
            ('client_only', 'Only-Client'),
            ('server_only', 'Only-Server'),
            ('joint', 'Joint'),
        ):
            experiment_config = copy.deepcopy(base_experiment_config)
            experiment_config.update({
                'client_model_layers': client_layers,
                'unlearning_mode': unlearning_mode,
                'negation_strategy': (
                    'joint_once'
                    if unlearning_mode == 'joint'
                    else 'single_end_once'
                ),
                'name': (
                    f'CIFAR10 ResNet18 C{client_layers}-S{server_layers} '
                    f'SURE-RawDualR-NewFormula Recovery ({mode_label})'
                ),
            })
            experiments.append(experiment_config)


if __name__ == '__main__':
    if len(experiments) != 27:
        raise ValueError(
            f'CIFAR10 batch should contain 27 experiments, got {len(experiments)}'
        )


    all_results = []

    print("\n" + "=" * 80)
    print("STARTING ALL EXPERIMENTS")
    print("=" * 80)
    print(f"Total experiments: {len(experiments)}")
    print("=" * 80)

    # Reuse state only for identical training signatures and model splits.
    reusable_training_states = {}
    excel_files_by_training_signature = {}
    # Report initial cache usage.
    cache_manager.print_cache_info()

    for exp_idx, exp_config in enumerate(experiments):
        results = None
        training_signature = None
        reusable_training_state = None
        try:
            print(f"\n{'=' * 60}")
            print(f"EXPERIMENT {exp_idx + 1}/{len(experiments)}")
            print(f"Name: {exp_config['name']}")
            print(f"Data Distribution: {exp_config.get('data_distribution', 'iid').upper()}")
            print(f"Client Model Layers: {exp_config.get('client_model_layers', 2)}")
            print(f"Unlearning Mode: {exp_config.get('unlearning_mode', 'joint')}")
            print(f"Unlearning Algorithm: {exp_config.get('unlearning_algorithm', 'federaser')}")
            print(f"Cache Lookup Enabled: {exp_idx > 0}")
            print(f"Use Cached MIA: True (if available)")
            print(f"{'=' * 60}")

            # Build the experiment configuration.
            unlearning_mode = normalize_unlearning_mode(exp_config.get('unlearning_mode', 'joint'))
            unlearning_algorithm = exp_config.get('unlearning_algorithm', 'federaser')

            # Derive endpoint flags from unlearning_mode.
            if unlearning_mode not in ['client_only', 'server_only', 'joint', CLIENT_ONLY_RECOVERY_JOINT_MODE]:
                raise ValueError(f"Unknown unlearning mode: {unlearning_mode}")
            unlearn_client = mode_unlearns_client(unlearning_mode)
            unlearn_server = mode_unlearns_server(unlearning_mode)

            # Full experiment settings.
            full_config = {
                'data_name': exp_config.get('data_name', 'mnist'),
                'client_model_layers': exp_config.get('client_model_layers', 2),
                'N_client': exp_config.get('N_client', 10),
                'global_epoch': exp_config.get('global_epoch', 10),
                'local_epoch': exp_config.get('local_epoch', 5),
                'local_batch_size': exp_config.get('local_batch_size', 32),
                'test_batch_size': exp_config.get('test_batch_size', 32),
                'local_lr': exp_config.get('local_lr', 0.005),
                'forget_client_idx': exp_config.get('forget_client_idx', 2),
                'forget_local_epoch_ratio': exp_config.get('forget_local_epoch_ratio', 0.5),
                'save_interval': exp_config.get('save_interval', 2),
                'reserve_performance': exp_config.get('reserve_performance', 0),
                'use_gpu': exp_config.get('use_gpu', True),
                'seed': exp_config.get('seed', 42),
                'mia_seed': exp_config.get('mia_seed', 42),  # Dedicated MIA seed.
                'cuda_state': torch.cuda.is_available() and exp_config.get('use_gpu', True),
                'unlearning_mode': unlearning_mode,
                'unlearning_algorithm': unlearning_algorithm,
                'unlearn_client': unlearn_client,
                'unlearn_server': unlearn_server,
                'data_distribution': exp_config.get('data_distribution', 'iid'),
                'show_class_acc': exp_config.get('show_class_acc', True),
                'train_with_test': exp_config.get('train_with_test', False),
                'N_total_client': exp_config.get('N_total_client', 100),
                # Aggregation weight options.
                'use_custom_weights': exp_config.get('use_custom_weights', False),
                'weight_strategy': exp_config.get('weight_strategy', 'uniform'),
                'client_weights': exp_config.get('client_weights', None),
                # FedProx options.
                'proximal_mu_client': exp_config.get('proximal_mu_client', 0.0),  # Client regularization coefficient.
                'proximal_mu_server': exp_config.get('proximal_mu_server', 0.0),  # Server regularization coefficient.
                # FedRecovery options.
                'fedrecovery_enable_noise': exp_config.get('fedrecovery_enable_noise', False),
                'fedrecovery_epsilon': exp_config.get('fedrecovery_epsilon', 3.0),
                'fedrecovery_beta': exp_config.get('fedrecovery_beta', 1e-3),
                'fedrecovery_noise_scale': exp_config.get('fedrecovery_noise_scale', 1.0),
                'fedrecovery_local_epoch_ratio': exp_config.get('fedrecovery_local_epoch_ratio', 1.0),
                'fedrecovery_residual_scale': exp_config.get('fedrecovery_residual_scale', 1.0),
                'unlearn_model_selection_strategy': exp_config.get('unlearn_model_selection_strategy', 'forget_acc_min_then_val'),

                # FedOSD options.
                'fedosd_unlearn_rounds': exp_config.get('fedosd_unlearn_rounds', 20),
                'fedosd_posttrain_rounds': exp_config.get('fedosd_posttrain_rounds', 20),
                'fedosd_uce_divisor': exp_config.get('fedosd_uce_divisor', 2.0),
                # FUGAS options.
                'fugas_unlearn_rounds': exp_config.get('fugas_unlearn_rounds', 40),
                'fugas_tau': exp_config.get('fugas_tau', 1.0),
                'fugas_step_size': exp_config.get('fugas_step_size', 1e-4),
                'fugas_posttrain_rounds': exp_config.get('fugas_posttrain_rounds', 0),
                'fugas_projection_passes': exp_config.get('fugas_projection_passes', 3),
                # MoDe options.
                'mode_lambda': exp_config.get('mode_lambda', 0.95),
                'mode_degrade_rounds': exp_config.get('mode_degrade_rounds', 5),
                'mode_total_rounds': exp_config.get('mode_total_rounds', 40),
                'mode_target_scope': exp_config.get('mode_target_scope', 'client'),
                'mode_main_lr': exp_config.get('mode_main_lr', 5e-4),
                'mode_degradation_lr': exp_config.get('mode_degradation_lr', 1e-1),

                # NoT options.
                'not_finetune_rounds': exp_config.get('not_finetune_rounds', 40),
                'not_recovery_mode': exp_config.get('not_recovery_mode', 'fedavg'),
                'not_fedosd_projection_strength': exp_config.get('not_fedosd_projection_strength', 0.1),
                'not_fedosd_recovery_lr_multiplier': exp_config.get('not_fedosd_recovery_lr_multiplier', 10.0),
                'not_retain_R_beta': exp_config.get('not_retain_R_beta', 0.25),
                'not_retain_R_lambda': exp_config.get('not_retain_R_lambda', 0.01),
                'not_retain_R_epsilon': exp_config.get('not_retain_R_epsilon', 1e-8),
                'not_forget_R_beta': exp_config.get('not_forget_R_beta', 0.99),
                'not_forget_R_lambda': exp_config.get('not_forget_R_lambda', 0.01),
                'not_retain_R_protect_top_m': exp_config.get('not_retain_R_protect_top_m', 3),
                'not_forget_exclusive_power': exp_config.get('not_forget_exclusive_power', 1.0),
                'not_forget_exclusive_ratio': exp_config.get('not_forget_exclusive_ratio', 0.0),
                'not_fda_margin': exp_config.get('not_fda_margin', 0.5),
                'not_fda_lambda_avoid': exp_config.get('not_fda_lambda_avoid', 0.5),
                'not_fda_lambda_prob': exp_config.get('not_fda_lambda_prob', 0.05),
                'not_fda_lambda_entropy': exp_config.get('not_fda_lambda_entropy', 0.02),
                'not_fda_lambda_retain': exp_config.get('not_fda_lambda_retain', 2.0),
                'not_fda_lambda_anchor': exp_config.get('not_fda_lambda_anchor', 0.01),
                'not_fda_epsilon': exp_config.get('not_fda_epsilon', 1e-8),
                'not_fda_post_recovery_rounds': exp_config.get('not_fda_post_recovery_rounds', 10),
                # SURE options and legacy history-alpha settings.
                'use_history_alpha': exp_config.get('use_history_alpha', False),
                # True uses available update features for adaptive alpha and layer selection.
                # False disables SURE and uses NoT first-layer negation.
                'use_alpha_for_layer_selection': exp_config.get('use_alpha_for_layer_selection', True),
                # True selects layers using alpha or historical importance.
                # False uses the default layer selection rule.
                'fixed_negation_alpha': exp_config.get('fixed_negation_alpha', None),
                # None uses adaptive alpha for scaling.
                # -1 fixes the scaling at -1, while alpha still selects the layers.
                'lambda_phys': exp_config.get('lambda_phys', 0.5),
                # S_phys branch weight.
                'lambda_mag': exp_config.get('lambda_mag', 0.5),
                # S_mag branch weight.
                'negation_strategy': exp_config.get('negation_strategy', 'single_end_once'),
                # single_end_once perturbs one endpoint for client_only or server_only.
                # joint_once ranks layers across both endpoints and perturbs only the top one.
                # Joint recovery can still update both endpoints.
                'negation_target': exp_config.get('negation_target', 'layer'),
                # layer: scale all parameters of the selected layer.
                # channel: scale by output channel or feature in Conv, Linear, or BatchNorm.
                # neuron: scale individual parameter elements within the selected layer.
                'top_k_layer': exp_config.get('top_k_layer', 1),
                # Rank by alpha and select up to top_k_layer layers for negation.
                'top_k_channel': exp_config.get('top_k_channel', 1),
                # For the channel target, count output channels or features per selected layer.
                'top_k_neuron': exp_config.get('top_k_neuron', 1),
                # For the neuron target, count parameter elements per selected layer.
                'negation_ratio': exp_config.get('negation_ratio', 0.0),
                # A positive fraction overrides the channel/neuron top-k count (0.05 means 5 percent).
                'alpha_negation_gate_mode': exp_config.get(
                    'alpha_negation_gate_mode',
                    'raw_r',
                ),
                'alpha_gate_posterior_threshold': exp_config.get(
                    'alpha_gate_posterior_threshold',
                    0.5,
                ),
                'alpha_gate_epsilon': exp_config.get('alpha_gate_epsilon', 1e-6),
                'sure_use_dual_R': exp_config.get('sure_use_dual_R', True),
                'sure_dual_R_gamma': exp_config.get('sure_dual_R_gamma', 1.0),
                'alpha_smooth_beta': exp_config.get('alpha_smooth_beta', 0.9),
                # Alpha smoothing coefficient; larger values give smoother estimates.
                'sure_alpha_source': exp_config.get('sure_alpha_source', 'temporal_beta_local_epoch_update_history'),
                # forget_client_update_history builds alpha from the forgotten client's local updates.
                # global_model_update uses current global parameters minus reference_model.
                # current_model falls back to current parameter magnitude without a reference.
                'sure_compute_all_client_alpha': exp_config.get('sure_compute_all_client_alpha', True),
                'sure_online_alpha': exp_config.get('sure_online_alpha', True),
                'sure_keep_update_history': exp_config.get('sure_keep_update_history', False),
                'sure_online_release_state_after_finalize': exp_config.get(
                    'sure_online_release_state_after_finalize', True
                ),
                'sure_importance_method': exp_config.get(
                    'sure_importance_method', 'online_fisher'
                ),
                'sure_fisher_importance_mode': exp_config.get(
                    'sure_fisher_importance_mode', 'fisher_parameter_magnitude2'
                ),
                'sure_fisher_log_compression': exp_config.get(
                    'sure_fisher_log_compression', True
                ),
                'sure_fisher_R_lower_percentile': exp_config.get(
                    'sure_fisher_R_lower_percentile', 1.0
                ),
                'sure_fisher_R_upper_percentile': exp_config.get(
                    'sure_fisher_R_upper_percentile', 99.0
                ),
                'sure_fisher_epsilon': exp_config.get('sure_fisher_epsilon', 1e-12),
                'sure_weight_only_importance': exp_config.get(
                    'sure_weight_only_importance', False
                ),
                'sure_wanda_log_compression': exp_config.get(
                    'sure_wanda_log_compression', True
                ),
                'sure_wanda_R_lower_percentile': exp_config.get(
                    'sure_wanda_R_lower_percentile', 1.0
                ),
                'sure_wanda_R_upper_percentile': exp_config.get(
                    'sure_wanda_R_upper_percentile', 99.0
                ),
                'sure_wanda_epsilon': exp_config.get('sure_wanda_epsilon', 1e-12),
                'sure_feature_formula_version': exp_config.get(
                    'sure_feature_formula_version', 'independent_causal_v1'
                ),
                'sure_direction_ema_rho': exp_config.get('sure_direction_ema_rho', 0.9),
                'sure_recency_ema_rho': exp_config.get('sure_recency_ema_rho', 0.9),
                'sure_temporal_intra_round_aggregation': exp_config.get('sure_temporal_intra_round_aggregation', 'weighted_mean_max'),
                'sure_temporal_intra_round_max_mix': exp_config.get('sure_temporal_intra_round_max_mix', 0.3),
                'sure_rupd_clip_percentile': exp_config.get('sure_rupd_clip_percentile', 99.0),
                # Clip RUpd at this percentile before normalization across layers.
                'sure_grow_clip_percentile': exp_config.get('sure_grow_clip_percentile', 99.0),
                # Clip Grow separately because near-zero historical values can inflate it.
                'sure_temporal_max_rounds': exp_config.get('sure_temporal_max_rounds', 0),
                'sure_beta_min': exp_config.get('sure_beta_min', 0.50),
                'sure_beta_max': exp_config.get('sure_beta_max', 0.98),
                'sure_beta_early': exp_config.get('sure_beta_early', 0.85),
                'sure_beta_late': exp_config.get('sure_beta_late', 0.97),
                'sure_beta_tau': exp_config.get('sure_beta_tau', 3.0),
                'sure_beta_eta': exp_config.get('sure_beta_eta', 0.25),
                'sure_beta_response_new': exp_config.get('sure_beta_response_new', 1.0),
                'sure_beta_response_late': exp_config.get('sure_beta_response_late', 0.5),
                'sure_update_group_aggregation': exp_config.get('sure_update_group_aggregation', 'max'),
                # Aggregate update strength with the mean, maximum, or sum across rounds.
                'sure_max_update_groups': exp_config.get('sure_max_update_groups', 0),
                # Zero uses all available groups; a positive value K uses the latest K groups.

            }

            training_signature = cache_manager.get_training_config_signature(full_config)
            reusable_training_state = reusable_training_states.get(training_signature)
            previous_excel_file = excel_files_by_training_signature.get(training_signature)
            original_cache_available = cache_manager.has_cached_models(full_config, 'original')
            retrained_cache_available = cache_manager.has_cached_models(full_config, 'retrained')
            mia_cache_available = cache_manager.has_mia_cache(full_config)
            cache_available = original_cache_available and retrained_cache_available

            print(f"\nTraining Configuration Signature: {training_signature}")
            print("Cache Availability Check:")
            print(f"  In-memory paired state: {'✓ Available' if reusable_training_state else '✗ Not found'}")
            print(f"  Original models: {'✓ Available' if original_cache_available else '✗ Not found'}")
            print(f"  Retrained models: {'✓ Available' if retrained_cache_available else '✗ Not found'}")
            print(f"  MIA model: {'✓ Available' if mia_cache_available else '✗ Not found'}")
            if exp_idx > 0 and not reusable_training_state and not cache_available:
                print("No complete cache for this training signature; training Original and Retrained.")

            # Run the experiment.
            print(f"\nStarting experiment execution...")
            start_time = time.time()

            # Pass model state and workbook data only for a matching training signature.
            results = Split_Federated_Unlearning(
                full_config,
                use_cached_models=(exp_idx > 0),
                experiment_idx=exp_idx,
                reusable_training_state=reusable_training_state,
                previous_excel_file=previous_excel_file,
            )

            # Save reference state for each signature so later runs can skip training.
            if results:
                reusable_training_states.setdefault(training_signature, {
                    'training_signature': training_signature,
                    'data_name': full_config['data_name'],
                    'client_model_layers': full_config['client_model_layers'],
                    'original_results': results.get('original_results'),
                    'retrain_results': results.get('retrain_results'),
                    'training_update_history': results.get('training_update_history'),
                    'attack_model': results.get('attack_model'),
                })
                if results.get('excel_file'):
                    excel_files_by_training_signature.setdefault(
                        training_signature, results['excel_file']
                    )
                print(f"\nRegistered reusable state for training signature {training_signature}")

            end_time = time.time()
            experiment_time = end_time - start_time

            print(f"\n✓ Experiment completed in {experiment_time:.2f} seconds")

            # Record the experiment result.
            if results:
                # Collect the key metrics.
                cache_info = {
                    'used_cached_models': bool(
                        results.get('original_from_cache', False)
                        or results.get('retrained_from_cache', False)
                        or results.get('original_from_reusable_training_state', False)
                        or results.get('retrained_from_reusable_training_state', False)
                    ),
                    'mia_from_cache': results.get('mia_from_cache', False),
                    'original_from_cache': results.get('original_from_cache', False),
                    'retrained_from_cache': results.get('retrained_from_cache', False),
                    'original_from_reusable_training_state': results.get('original_from_reusable_training_state', False),
                    'retrained_from_reusable_training_state': results.get('retrained_from_reusable_training_state', False),
                }

                all_results.append({
                    'experiment': exp_config['name'],
                    'config': full_config,
                    'experiment_time': experiment_time,
                    'cache_info': cache_info,
                })

            # Release this experiment's memory while preserving cache entries.
            print(f"\nCleaning up memory for experiment {exp_idx + 1}...")
            if results:
                # Keep cache state and release other allocations.
                results.clear()
            results = None
            reusable_training_state = None

            # Perform light cleanup.
            MemoryManager.light_cleanup()

            # Perform deeper cleanup periodically without clearing the cache.
            if (exp_idx + 1) % 3 == 0:
                release_completed_experiment_group(
                    cache_manager,
                    reusable_training_states,
                    excel_files_by_training_signature,
                    training_signature,
                    (
                        f"experiments {exp_idx - 1}-{exp_idx + 1}, "
                        f"client_layers={exp_config['client_model_layers']}"
                    ),
                )

            print(f"\nReady for next experiment...")

        except Exception as e:
            print(f"\n✗ Experiment {exp_config.get('name', 'Unnamed')} failed: {e}")
            import traceback

            traceback.print_exc()

            # Clean up after failed runs, too.
            results = None
            reusable_training_state = None
            try:
                if (exp_idx + 1) % 3 == 0:
                    failed_group_signature = training_signature
                    if (
                            failed_group_signature is None
                            and reusable_training_states
                    ):
                        failed_group_signature = next(
                            iter(reusable_training_states)
                        )
                    if failed_group_signature is not None:
                        release_completed_experiment_group(
                            cache_manager,
                            reusable_training_states,
                            excel_files_by_training_signature,
                            failed_group_signature,
                            (
                                f"failed group ending at experiment {exp_idx + 1}, "
                                f"client_layers={exp_config.get('client_model_layers')}"
                            ),
                        )
                    else:
                        MemoryManager.safe_deep_cleanup()
                else:
                    MemoryManager.safe_deep_cleanup()
            except:
                pass

            # Record the failed run.
            all_results.append({
                'experiment': exp_config['name'],
                'status': 'failed',
                'error': str(e),
            })

            continue  # Proceed to the next run.

    # Report cache usage.
    print("\n" + "=" * 80)
    print("CACHE USAGE SUMMARY")
    print("=" * 80)
    cache_manager.print_cache_info()

    # Estimate the runtime saved through reuse.
    total_original_training_saved = 0
    total_retraining_saved = 0
    total_mia_training_saved = 0

    for result in all_results:
        if result.get('cache_info', {}).get('used_cached_models', False):
            # Approximate training times for the configured experiment.
            total_original_training_saved += 300  # Estimated five minutes.
            total_retraining_saved += 200  # Estimated 3.3 minutes.

        if result.get('cache_info', {}).get('mia_from_cache', False):
            total_mia_training_saved += 150  # Estimated 2.5 minutes.

    total_time_saved = total_original_training_saved + total_retraining_saved + total_mia_training_saved

    print(f"\nEstimated total time saved by caching:")
    print(f"  Original training: {total_original_training_saved / 60:.1f} minutes")
    print(f"  Retraining: {total_retraining_saved / 60:.1f} minutes")
    print(f"  MIA training: {total_mia_training_saved / 60:.1f} minutes")
    print(f"  Total: {total_time_saved / 60:.1f} minutes")
    print(f"  Approximate hours saved: {total_time_saved / 3600:.2f} hours")


    # Perform final memory cleanup.
    MemoryManager.safe_deep_cleanup()

