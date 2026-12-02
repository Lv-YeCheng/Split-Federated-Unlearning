import numpy as np
import torch
import torch.nn as nn





def sfl_train_attack_model(client_model, server_model, shadow_client_loaders, shadow_test_loader, FL_params):
    if getattr(FL_params, 'train_with_test', False):
        raise ValueError('MIA requires nonmembers that were excluded from target training')
    from torch.utils.data import ConcatDataset, DataLoader, Subset
    from .mia_core import split_pairs, extract_features, fit_attack
    member_data = shadow_client_loaders[FL_params.forget_client_idx].dataset
    nonmember_data = shadow_test_loader.dataset
    data = ConcatDataset([member_data, nonmember_data])
    labels = np.asarray([int(data[i][1]) for i in range(len(data))])
    ids = split_pairs(list(range(len(member_data))), list(range(len(member_data), len(data))),
                      labels, getattr(FL_params, 'seed', 42))
    device = next(client_model.parameters()).device
    def collect(stage):
        arrays = [extract_features((client_model, server_model),
            DataLoader(Subset(data, ids[stage+'_'+role]), batch_size=64, shuffle=False), device)
            for role in ('members', 'nonmembers')]
        return np.concatenate(arrays), np.r_[np.ones(len(arrays[0])), np.zeros(len(arrays[1]))]
    x, y = collect('fit'); xc, yc = collect('cal')
    attack = fit_attack(x, y, xc, yc, getattr(FL_params, 'seed', 42))
    # Bind evaluation to the original pools; callers cannot accidentally resample.
    attack.eval_data = Subset(data, ids['eval_members'] + ids['eval_nonmembers'])
    attack.eval_labels = np.r_[np.ones(len(ids['eval_members'])), np.zeros(len(ids['eval_nonmembers']))]
    attack.sample_indices = ids
    return attack


def sfl_attack(target_client_model, target_server_model, attack_model,
               client_loaders, test_loader, FL_params):
    from torch.utils.data import DataLoader
    from .mia_core import extract_features, metrics, PROTOCOL
    if getattr(attack_model, 'protocol', None) != PROTOCOL:
        raise ValueError('Legacy MIA cache: retrain the attack on the Original model')
    x = extract_features((target_client_model, target_server_model),
        DataLoader(attack_model.eval_data, batch_size=64, shuffle=False), next(target_client_model.parameters()).device)
    result = metrics(attack_model, x, attack_model.eval_labels, getattr(FL_params, 'seed', 42))
    return tuple(result['MIA_'+key] for key in ('precision', 'recall', 'accuracy', 'f1', 'ROC_AUC'))


def evaluate_sfl_privacy(client_model, server_model, client_loaders, test_loader, FL_params):
    """Evaluate privacy metrics for a split model.
    ;; Parameters
    ----------
    client_model : nn.Module
        Client model.
    server_model : nn.Module
        Server model.
    client_loaders : list of DataLoader
        Client data.
    test_loader : DataLoader
        Test data.
    FL_params : Arguments
        Experiment parameters.
    ;; Returns
    -------
    metrics : dict
        Privacy evaluation metrics."""
    print("\n" + "=" * 60)
    print("SFL Privacy Evaluation")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Compute activation statistics.
    activation_stats = {}

    client_model.eval()
    server_model.eval()
    client_model.to(device)
    server_model.to(device)

    all_activations = []

    with torch.no_grad():
        # Sample cut-layer activations.
        sample_loader = test_loader if len(test_loader) > 0 else client_loaders[0]
        for data, _ in sample_loader:
            if len(all_activations) > 10:  # Limit the number of examples.
                break

            data = data.to(device)
            activations = client_model(data)
            all_activations.append(activations.cpu())

    if all_activations:
        all_activations = torch.cat(all_activations, dim=0)

        # Compute activation statistics.
        activation_stats = {
            'mean': all_activations.mean().item(),
            'std': all_activations.std().item(),
            'min': all_activations.min().item(),
            'max': all_activations.max().item(),
            'shape': list(all_activations.shape)
        }

        print(f"Activation Statistics:")
        print(f"  Shape: {activation_stats['shape']}")
        print(f"  Mean: {activation_stats['mean']:.4f}")
        print(f"  Std: {activation_stats['std']:.4f}")
        print(f"  Range: [{activation_stats['min']:.4f}, {activation_stats['max']:.4f}]")

        # Estimate information leakage.
        info_leakage_risk = activation_stats['std'] / (abs(activation_stats['mean']) + 1e-8)
        print(f"\nInformation Leakage Risk: {info_leakage_risk:.4f}")
        if info_leakage_risk > 0.5:
            print("  Warning: High information leakage risk!")
        else:
            print("  Good: Low information leakage risk.")

    # Measure confidence in the model outputs.
    output_consistency = []

    with torch.no_grad():
        for i in range(min(3, len(client_loaders))):  # Test the first three clients.
            loader = client_loaders[i]
            data, _ = next(iter(loader))
            data = data.to(device)

            activations = client_model(data)
            outputs = server_model(activations)

            # Compute prediction entropy as an uncertainty measure.
            probs = torch.softmax(outputs, dim=1)
            entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=1).mean().item()
            output_consistency.append(entropy)

    avg_entropy = np.mean(output_consistency) if output_consistency else 0
    print(f"\nOutput Entropy (Uncertainty): {avg_entropy:.4f}")
    if avg_entropy > 1.0:
        print("  Good: High output uncertainty (better privacy)")
    else:
        print("  Warning: Low output uncertainty (potential privacy risk)")

    metrics = {
        'activation_stats': activation_stats,
        'output_entropy': avg_entropy,
        'info_leakage_risk': info_leakage_risk if 'info_leakage_risk' in locals() else 0
    }

    print("\n" + "=" * 60)

    return metrics
