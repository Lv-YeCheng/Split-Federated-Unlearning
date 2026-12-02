# model_cache_manager.py
"""Save and reuse trained models between experiments."""
import os
import pickle
import traceback
import copy
import json

import torch
import time
from typing import Dict, List, Optional, Tuple
import hashlib


class ModelCacheManager:
    """Manage cached trained models."""

    def __init__(self, cache_dir: str = "./model_cache"):
        """Initialize the model cache at cache_dir."""
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)

        # In-memory cache.
        self.memory_cache: Dict[str, dict] = {}

        # Dedicated MIA model cache.
        self.mia_cache: Dict[str, dict] = {}

        print(f"ModelCacheManager initialized with cache directory: {cache_dir}")

    CACHE_SCHEMA_VERSION = 5

    def _get_training_signature_params(self, config: dict) -> dict:
        """Return settings that affect Original or Retrained weights or model structure."""
        data_name = str(config.get('data_name', '')).strip().lower()
        client_model_layers = config.get('client_model_layers', 2)
        try:
            client_model_layers = int(client_model_layers)
        except (TypeError, ValueError):
            pass

        signature = {
            'cache_schema_version': self.CACHE_SCHEMA_VERSION,
            'data_name': data_name,
            'client_model_layers': client_model_layers,
            'N_total_client': config.get('N_total_client'),
            'N_client': config.get('N_client'),
            'global_epoch': config.get('global_epoch'),
            'local_epoch': config.get('local_epoch'),
            'local_batch_size': config.get('local_batch_size'),
            'local_lr': config.get('local_lr'),
            'seed': config.get('seed'),
            'data_distribution': config.get('data_distribution'),
            'forget_client_idx': config.get('forget_client_idx'),
            'train_with_test': config.get('train_with_test', False),
            'save_interval': config.get('save_interval'),
            'use_custom_weights': config.get('use_custom_weights', False),
            'weight_strategy': config.get('weight_strategy', 'uniform'),
            'client_weights': config.get('client_weights'),
            'proximal_mu_client': config.get('proximal_mu_client', 0.0),
            'proximal_mu_server': config.get('proximal_mu_server', 0.0),
        }
        # Online SURE produces lightweight alpha states during Original training.
        # These options change cached R/alpha values without changing the Original weights.
        # Include them in the signature to avoid reusing incompatible states.
        if bool(config.get('sure_online_alpha', False)) and bool(config.get('use_history_alpha', False)):
            importance_method = str(
                config.get('sure_importance_method', 'legacy_temporal_features')
            ).strip().lower().replace('-', '_')
            signature['sure_importance_method'] = importance_method
            if importance_method in {'online_fisher', 'fisher'}:
                for key, default in {
                    'sure_fisher_importance_mode': 'fisher',
                    'sure_fisher_log_compression': True,
                    'sure_fisher_R_lower_percentile': 1.0,
                    'sure_fisher_R_upper_percentile': 99.0,
                    'sure_fisher_epsilon': 1e-12,
                }.items():
                    signature[key] = config.get(key, default)
                return signature
            for key, default in {
                'sure_alpha_source': 'temporal_beta_local_epoch_update_history',
                'sure_temporal_intra_round_aggregation': 'weighted_mean_max',
                'sure_temporal_intra_round_max_mix': 0.3,
                'sure_feature_formula_version': 'independent_causal_v1',
                'sure_direction_ema_rho': 0.9,
                'sure_recency_ema_rho': 0.9,
                'sure_rupd_clip_percentile': 99.0,
                'sure_grow_clip_percentile': 99.0,
                'lambda_phys': 0.5,
                'lambda_mag': 0.5,
                'sure_beta_min': 0.50,
                'sure_beta_max': 0.98,
                'sure_beta_early': 0.85,
                'sure_beta_late': 0.97,
                'sure_beta_tau': 3.0,
                'sure_beta_eta': 0.25,
                'sure_beta_response_new': 1.0,
                'sure_beta_response_late': 0.5,
            }.items():
                signature[key] = config.get(key, default)
        return signature

    def get_training_config_signature(self, config: dict) -> str:
        """Build a stable signature for reusing Original, Retrained, and MIA artifacts."""
        signature_params = self._get_training_signature_params(config)
        canonical = json.dumps(
            signature_params,
            sort_keys=True,
            ensure_ascii=True,
            separators=(',', ':'),
            default=str,
        )
        return hashlib.sha256(canonical.encode('utf-8')).hexdigest()[:16]

    def _generate_config_signature(self, config: dict, model_type: str = None) -> str:
        """Build a cache signature from the configuration and optional model type (original, retrained, or mia)."""
        signature = self.get_training_config_signature(config)
        if model_type == 'mia':
            mia_payload = {
                'training_signature': signature,
                'mia_seed': config.get('mia_seed', config.get('seed', 42)),
                'attack_model_type': 'target_member_gradient_boosting_v3',
            }
            canonical = json.dumps(mia_payload, sort_keys=True, separators=(',', ':'), default=str)
            signature = hashlib.sha256(canonical.encode('utf-8')).hexdigest()[:16]

        # Include the model type if supplied.
        if model_type:
            signature = f"{signature}_{model_type}"

        return signature

    def _get_cache_key(self, config: dict, model_type: str) -> str:
        """Return the cache key for an experiment configuration and model type."""
        return self._generate_config_signature(config, model_type)

    def save_models(self, config: dict, model_type: str,
                   client_models: List[torch.nn.Module],
                   server_models: List[torch.nn.Module],
                   metadata: dict = None) -> str:
        """Cache a trained model pair and its metadata; return the cache key."""
        cache_key = self._get_cache_key(config, model_type)

        # Assemble the cache entry.
        cache_data = {
            'config': config.copy(),
            'training_signature': self.get_training_config_signature(config),
            'model_type': model_type,
            'client_models': safe_model_copy_for_cache(client_models),
            'server_models': safe_model_copy_for_cache(server_models),
            'num_epochs': len(client_models),
            'metadata': metadata or {},
            'timestamp': time.time(),
        }

        # Save the entry in memory.
        self.memory_cache[cache_key] = cache_data

        # Persist the entry on disk.
        cache_file = os.path.join(self.cache_dir, f"{cache_key}.pkl")
        try:
            with open(cache_file, 'wb') as f:
                pickle.dump(cache_data, f)
            print(f"✓ Models saved to cache: {cache_key} (type: {model_type})")
        except Exception as e:
            print(f"⚠️ Failed to save models to disk: {e}")

        return cache_key

    def load_models(self, config: dict, model_type: str) -> Optional[Tuple[List[torch.nn.Module], List[torch.nn.Module], dict]]:
        """Return cached client/server models and metadata, or None if missing."""
        cache_key = self._get_cache_key(config, model_type)

        # Check the in-memory cache first.
        if cache_key in self.memory_cache:
            cache_data = self.memory_cache[cache_key]
            print(f"✓ Models loaded from memory cache: {cache_key} (type: {model_type})")
            return cache_data['client_models'], cache_data['server_models'], cache_data['metadata']

        # Check the on-disk cache.
        cache_file = os.path.join(self.cache_dir, f"{cache_key}.pkl")
        if os.path.exists(cache_file):
            try:
                with open(cache_file, 'rb') as f:
                    cache_data = pickle.load(f)

                # Save the entry in memory.
                self.memory_cache[cache_key] = cache_data

                print(f"✓ Models loaded from disk cache: {cache_key} (type: {model_type})")
                return cache_data['client_models'], cache_data['server_models'], cache_data['metadata']
            except Exception as e:
                print(f"⚠️ Failed to load models from disk: {e}")
                return None

        print(f"✗ No cache found for: {cache_key} (type: {model_type})")
        return None

    def save_mia_model(self, config: dict, attack_model: object,
                       shadow_client_loaders: list, shadow_test_loader,
                       metadata: dict = None) -> str:
        """Cache the MIA model, shadow loaders, and metadata; return the cache key."""
        cache_key = self._get_cache_key(config, 'mia')

        # Assemble the cache entry.
        cache_data = {
            'config': config.copy(),
            'training_signature': self.get_training_config_signature(config),
            'model_type': 'mia',
            'attack_model': safe_model_copy_for_cache(attack_model),
            'shadow_data_info': {
                'num_shadow_clients': len(shadow_client_loaders),
                'shadow_test_size': len(shadow_test_loader.dataset),
            },
            'metadata': metadata or {},
            'timestamp': time.time(),
        }

        # Save the entry in memory.
        self.mia_cache[cache_key] = cache_data

        # Persist the entry on disk.
        cache_file = os.path.join(self.cache_dir, f"{cache_key}.pkl")
        try:
            with open(cache_file, 'wb') as f:
                pickle.dump(cache_data, f)
            print(f"✓ MIA model saved to cache: {cache_key}")
        except Exception as e:
            print(f"⚠️ Failed to save MIA model to disk: {e}")

        return cache_key

    def load_mia_model(self, config: dict) -> Optional[Tuple[object, dict]]:
        """Return the cached MIA model and metadata, or None if missing."""
        cache_key = self._get_cache_key(config, 'mia')

        # Check the in-memory cache first.
        if cache_key in self.mia_cache:
            cache_data = self.mia_cache[cache_key]
            print(f"✓ MIA model loaded from memory cache: {cache_key}")
            return cache_data['attack_model'], cache_data['metadata']

        # Check the on-disk cache.
        cache_file = os.path.join(self.cache_dir, f"{cache_key}.pkl")
        if os.path.exists(cache_file):
            try:
                with open(cache_file, 'rb') as f:
                    cache_data = pickle.load(f)

                # Save the entry in memory.
                self.mia_cache[cache_key] = cache_data

                print(f"✓ MIA model loaded from disk cache: {cache_key}")
                return cache_data['attack_model'], cache_data['metadata']
            except Exception as e:
                print(f"⚠️ Failed to load MIA model from disk: {e}")
                return None

        print(f"✗ No MIA cache found for: {cache_key}")
        return None

    def has_cached_models(self, config: dict, model_type: str = None) -> bool:
        """Check whether the specified model type is cached, or any type if omitted."""
        if model_type:
            cache_key = self._get_cache_key(config, model_type)
            return cache_key in self.memory_cache or os.path.exists(
                os.path.join(self.cache_dir, f"{cache_key}.pkl"))
        else:
            # Check for any trained model.
            signature = self._generate_config_signature(config)
            for mt in ['original', 'retrained']:
                cache_key = f"{signature}_{mt}"
                if cache_key in self.memory_cache or os.path.exists(
                        os.path.join(self.cache_dir, f"{cache_key}.pkl")):
                    return True
            return False

    def release_training_signature_from_memory(self, training_signature: str) -> dict:
        """Evict one training signature from RAM while preserving disk caches."""
        removed = {'models': 0, 'mia': 0}
        for cache_name, removed_name in (
            ('memory_cache', 'models'),
            ('mia_cache', 'mia'),
        ):
            cache = getattr(self, cache_name, {})
            matching_keys = [
                key for key, payload in cache.items()
                if isinstance(payload, dict)
                and payload.get('training_signature') == training_signature
            ]
            for key in matching_keys:
                del cache[key]
            removed[removed_name] += len(matching_keys)
        return removed

    def has_cache(self, config: dict, model_type: str = None) -> bool:
        """Alias for has_cached_models."""
        return self.has_cached_models(config, model_type)

    def has_mia_cache(self, config: dict) -> bool:
        """Check whether an MIA model is cached for this configuration."""
        cache_key = self._get_cache_key(config, 'mia')
        return cache_key in self.mia_cache or os.path.exists(
            os.path.join(self.cache_dir, f"{cache_key}.pkl"))

    def clear_cache(self, specific_key: str = None):
        """Clear one cache entry or all trained-model entries."""
        if specific_key:
            # Clear the requested entry.
            if specific_key in self.memory_cache:
                del self.memory_cache[specific_key]

            cache_file = os.path.join(self.cache_dir, f"{specific_key}.pkl")
            if os.path.exists(cache_file):
                os.remove(cache_file)
                print(f"Cleared cache: {specific_key}")
        else:
            # Clear trained-model entries without touching the MIA cache.
            self.memory_cache.clear()
            for file in os.listdir(self.cache_dir):
                if 'mia' not in file and file.endswith('.pkl'):
                    os.remove(os.path.join(self.cache_dir, file))
            print("Cleared all training model caches")

    def clear_mia_cache(self, specific_key: str = None):
        """Clear one MIA cache entry or all MIA entries."""
        if specific_key:
            # Clear the requested entry.
            if specific_key in self.mia_cache:
                del self.mia_cache[specific_key]

            cache_file = os.path.join(self.cache_dir, f"{specific_key}.pkl")
            if os.path.exists(cache_file):
                os.remove(cache_file)
                print(f"Cleared MIA cache: {specific_key}")
        else:
            # Clear all MIA entries.
            self.mia_cache.clear()
            for file in os.listdir(self.cache_dir):
                if 'mia' in file and file.endswith('.pkl'):
                    os.remove(os.path.join(self.cache_dir, file))
            print("Cleared all MIA model caches")

    def get_cache_info(self) -> Dict:
        """Return information about the cache."""
        memory_cache_count = len(self.memory_cache)
        mia_cache_count = len(self.mia_cache)

        disk_cache_files = []
        mia_disk_cache_files = []
        if os.path.exists(self.cache_dir):
            disk_cache_files = [f for f in os.listdir(self.cache_dir) if f.endswith('.pkl')]
            mia_disk_cache_files = [f for f in disk_cache_files if 'mia' in f]

        return {
            'memory_cache_count': memory_cache_count,
            'mia_cache_count': mia_cache_count,
            'disk_cache_count': len(disk_cache_files),
            'mia_disk_cache_count': len(mia_disk_cache_files),
            'cache_dir': self.cache_dir,
        }

    def print_cache_info(self):
        """Print cache information."""
        info = self.get_cache_info()
        print("\n" + "=" * 50)
        print("MODEL CACHE INFO")
        print("=" * 50)
        print(f"Memory cache: {info['memory_cache_count']} models")
        print(f"MIA cache: {info['mia_cache_count']} models")
        print(f"Disk cache: {info['disk_cache_count']} files")
        print(f"Disk MIA cache: {info['mia_disk_cache_count']} files")
        print(f"Cache directory: {info['cache_dir']}")

        # Print individual cache entries.
        if info['memory_cache_count'] > 0 or info['mia_cache_count'] > 0:
            print("\nCached models:")

            if self.memory_cache:
                print("  Training models:")
                for key, data in self.memory_cache.items():
                    model_type = data.get('model_type', 'unknown')
                    num_epochs = data.get('num_epochs', 0)
                    print(f"    {key}: {model_type} ({num_epochs} epochs)")

            if self.mia_cache:
                print("  MIA models:")
                for key, data in self.mia_cache.items():
                    model_type = data.get('model_type', 'mia')
                    timestamp = time.strftime('%Y-%m-%d %H:%M:%S',
                                              time.localtime(data.get('timestamp', 0)))
                    print(f"    {key}: {model_type} (created: {timestamp})")

        print("=" * 50)


# Process-wide cache manager.
global_cache_manager = None


def get_cache_manager() -> ModelCacheManager:
    """Return the process-wide cache manager."""
    global global_cache_manager
    if global_cache_manager is None:
        global_cache_manager = ModelCacheManager()
    return global_cache_manager


def safe_model_copy_for_cache(model):
    """Copy a model safely for caching."""
    if hasattr(torch.cuda, 'empty_cache'):
        torch.cuda.empty_cache()

    # Deep-copy the model state.
    try:
        # Handle one model.
        if isinstance(model, torch.nn.Module):
            # A deep copy preserves the configured dynamic split.
            new_model = copy.deepcopy(model)

            # Move the copy to CPU to save GPU memory.
            new_model = new_model.cpu()

            return new_model
        # Handle a list of models.
        elif isinstance(model, list):
            return [safe_model_copy_for_cache(m) for m in model]
        else:
            return copy.deepcopy(model)
    except Exception as e:
        print(f"Warning: Failed to copy model for cache: {e}")
        return model
