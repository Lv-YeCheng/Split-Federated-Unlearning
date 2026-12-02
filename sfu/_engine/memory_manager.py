# memory_manager.py
"""Manage memory between experiments."""

import gc
import torch
import sys
import time


class MemoryManager:
    """Reclaim memory between experiment runs."""

    @staticmethod
    def get_memory_usage():
        """Report process and device memory usage."""
        try:
            import psutil
            import os
            process = psutil.Process(os.getpid())
            rss = process.memory_info().rss / 1024 / 1024  # MB
            vms = process.memory_info().vms / 1024 / 1024  # MB

            if torch.cuda.is_available():
                gpu_memory = torch.cuda.memory_allocated() / 1024 / 1024  # MB
                gpu_cached = torch.cuda.memory_reserved() / 1024 / 1024  # MB
            else:
                gpu_memory = 0
                gpu_cached = 0

            return {
                'ram_rss': rss,
                'ram_vms': vms,
                'gpu_allocated': gpu_memory,
                'gpu_reserved': gpu_cached
            }
        except ImportError:
            # psutil is not installed.
            return {}

    @staticmethod
    def print_memory_usage(label="Current"):
        """Print current memory usage."""
        usage = MemoryManager.get_memory_usage()
        if usage:
            print(f"\n{label} Memory Usage:")
            if 'ram_rss' in usage:
                print(f"  RAM RSS: {usage['ram_rss']:.2f} MB")
                print(f"  RAM VMS: {usage['ram_vms']:.2f} MB")
            if torch.cuda.is_available() and 'gpu_allocated' in usage:
                print(f"  GPU Allocated: {usage['gpu_allocated']:.2f} MB")
                print(f"  GPU Reserved: {usage['gpu_reserved']:.2f} MB")

    @staticmethod
    def cleanup_experiment_results(results):
        """Release large objects in the result dictionary returned by Split_Federated_Unlearning."""
        if not results:
            return

        print("\n" + "-" * 50)
        print("Cleaning up experiment results...")

        # Capture memory usage before cleanup.
        MemoryManager.print_memory_usage("Before cleanup")

        # Keys for large objects.
        large_keys = ['models', 'attack_model', 'test_loader', 'FL_params']

        for key in large_keys:
            if key in results:
                del results[key]
                print(f"  Removed: {key}")

        # Release leftover intermediate values.
        other_keys_to_check = [
            'excel_file', 'time_statistics', 'summary_stats',
            'client_loaders', 'shadow_client_loaders', 'shadow_test_loader'
        ]

        for key in list(results.keys()):
            if key not in ['excel_file', 'time_statistics', 'summary_stats']:
                # Keep summary statistics; remove intermediate data.
                try:
                    del results[key]
                    print(f"  Removed additional: {key}")
                except:
                    pass

        # Force Python garbage collection.
        gc.collect()

        # Clear the GPU cache when using CUDA.
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            print(f"  GPU cache cleared")

        # Capture memory usage after cleanup.
        MemoryManager.print_memory_usage("After cleanup")
        print("-" * 50)

    @staticmethod
    # memory_manager.py

    def safe_deep_cleanup():
        """Collect garbage and release cached tensors without touching module objects."""
        print("\n" + "=" * 50)
        print("SAFE DEEP MEMORY CLEANUP")
        print("=" * 50)

        # Run garbage collection first.
        for i in range(5):
            try:
                gc.collect()
            except:
                pass
            time.sleep(0.5)

        # Clear the GPU cache.
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                for i in range(3):
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                    time.sleep(0.2)
        except:
            pass

        # Release large temporary objects.
        try:
            # Remove data objects only, leaving module objects in place.
            cleanup_targets = [
                'all_global_client_models', 'all_global_server_models',
                'client_loaders', 'test_loader', 'shadow_client_loaders',
                'shadow_test_loader', 'attack_model', 'final_sfl_client_model',
                'final_sfl_server_model', 'final_unlearn_client_model'
            ]

            import __main__ as main_module
            for var_name in dir(main_module):
                if var_name in cleanup_targets:
                    try:
                        if hasattr(main_module, var_name):
                            delattr(main_module, var_name)
                            print(f"  Cleaned: {var_name}")
                    except:
                        pass
        except:
            pass

        # Run garbage collection again.
        try:
            gc.collect()
        except:
            pass

        print("=" * 50)

    @staticmethod
    def light_cleanup():
        """Perform light cleanup between experiment runs."""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        time.sleep(1)  # Give memory release a moment to complete.


def create_lightweight_results(original_results):
    """Return a compact result dictionary with essential statistics only."""
    if not original_results:
        return {}

    lightweight = {}

    # Keep only essential result fields.
    if 'excel_file' in original_results:
        lightweight['excel_file'] = original_results['excel_file']

    if 'time_statistics' in original_results:
        lightweight['time_statistics'] = original_results['time_statistics']

    if 'summary_stats' in original_results:
        lightweight['summary_stats'] = original_results['summary_stats']

    # Keep experiment metadata.
    if 'FL_params' in original_results:
        fl_params = original_results['FL_params']
        lightweight['experiment_info'] = {
            'dataset': getattr(fl_params, 'data_name', 'unknown'),
            'num_clients': getattr(fl_params, 'N_client', 0),
            'global_epochs': getattr(fl_params, 'global_epoch', 0),
            'forget_client': getattr(fl_params, 'forget_client_idx', -1),
            'unlearning_mode': getattr(fl_params, 'unlearning_mode', 'unknown'),
        }

    return lightweight