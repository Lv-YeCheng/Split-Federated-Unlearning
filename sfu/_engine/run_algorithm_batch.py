"""Unlearning comparisons using saved initial_model baselines; never retrain here.

Direct execution defaults to CIFAR-100/ResNet-18 with seed 42 and all three
unlearning modes: client-only, server-only, and joint.
"""
import argparse
import copy
import gc
import hashlib
import json
import pickle
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .batch_mnist_protocol import (ALGORITHMS, DISTRIBUTIONS, MODES, matched_pairs,
                                  partition, select_checkpoints)
from .names import LEGACY_METHODS, LEGACY_MODES
from .task_provenance import task_metadata

ROOT = Path(__file__).resolve().parent
MIA_SUMMARY_COLUMNS = ('MIA_ROC_AUC', 'MIA_accuracy', 'MIA_precision',
                       'MIA_recall', 'MIA_f1')
PAPER_SUMMARY_SEEDS = (42,)
PAPER_SUMMARY_METRICS = (
    ('forget_train_accuracy', 'forget_train_accuracy'),
    ('retain_train_accuracy', 'retain_train_accuracy'),
    ('accuracy', 'test_accuracy'),
    ('class_0_accuracy', 'class_0_accuracy'),
    *((metric, metric) for metric in MIA_SUMMARY_COLUMNS),
)
DEFAULT_OUTPUT = ROOT / 'runs/comparisons/client/cifar100_resnet18'
DEFAULT_CNN_OUTPUT = ROOT / 'runs/comparisons/client/cifar10_cnn'
DEFAULT_ROUND_BUDGET = {'mnist': 40, 'cifar10': 40, 'cifar100': 40}
COMPARISON_KEYS = (
    'experiment_scope', 'comparison_config_id', 'dataset', 'model_family',
    'distribution', 'split_position', 'total_round_budget', 'mode',
)


def resolve_round_budget(args):
    """One iterative budget; instantaneous perturbation is checkpoint zero."""
    overrides = [getattr(args, key, None) for key in
                 ('total_rounds', 'unlearn_rounds', 'recovery_rounds')]
    overrides = [v for v in overrides if v is not None]
    if len(set(overrides)) > 1:
        raise ValueError('Use one total round budget; legacy round overrides must agree')
    budget = overrides[0] if overrides else DEFAULT_ROUND_BUDGET[args.dataset]
    if not isinstance(budget, int) or isinstance(budget, bool) or budget < 1:
        raise ValueError('Total unlearning round budget must be a positive integer')
    args.total_rounds = args.unlearn_rounds = args.recovery_rounds = budget
    args.fedosd_unlearn_rounds = max(1, budget // 2)
    args.fedosd_recovery_rounds = budget - args.fedosd_unlearn_rounds
    return args


def sync():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class StageTimer:
    def __init__(self):
        self.seconds = {'unlearning': 0.0, 'recovery': 0.0}
        self.stage = None
        self.started = None

    def switch(self, stage):
        sync()
        now = time.perf_counter()
        if self.stage is not None and self.started is not None:
            self.seconds[self.stage] += now-self.started
        self.stage, self.started = stage, now

    @contextmanager
    def exclude(self):
        stage = self.stage
        self.switch(None)
        try:
            yield
        finally:
            self.switch(stage)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def scalar_config(params):
    return {k:v for k,v in vars(params).items()
            if v is None or isinstance(v, (str, bool, int, float))}


def register_comparison_config(args, params, distribution, manifest, shared):
    """Persist a seed-independent description of the experimental conditions."""
    metadata = args.baseline_metadata
    baseline = {
        key: metadata[key] for key in (
            'architecture', 'settings', 'source_split', 'retrain_protocol', 'local_epochs',
            'total_clients', 'forget_client_idx', 'forget_client_ids', 'augmentation',
        ) if key in metadata
    }
    baseline['backend_config'] = {
        key: value for key, value in metadata.get('backend_config', {}).items()
        if key not in ('seed', 'data_root', 'output_root')
    }
    config = {
        'schema': 'sfu-comparison-v1',
        'task': 'class' if getattr(args, 'class_unlearning', False) else 'client',
        'distribution': distribution,
        'distribution_semantics': manifest.get('distribution_semantics', distribution),
        'synthetic': bool(args.synthetic),
        'split_sweep': bool(getattr(args, 'split_sweep', False)),
        'forget_threshold': float(args.forget_threshold),
        'baseline': baseline,
        # Client membership and any derived exclusive class can vary with the seed.
        'parameters': {k: v for k, v in scalar_config(params).items()
                       if k not in ('seed', 'forget_class')},
        'ablation_variants': getattr(args, 'ablation_variants', {}) or {},
        'include_post_perturbation': bool(getattr(args, 'include_post_perturbation_summary', False)),
        'mia_shadow_epochs': None if args.skip_mia else args.shadow_epochs,
    }
    canonical = json.dumps(config, sort_keys=True, separators=(',', ':'))
    config_id = 'cfg-' + hashlib.sha256(canonical.encode('utf-8')).hexdigest()
    write_json(shared / 'comparison_config.json', {'comparison_config_id': config_id, **config})
    return {'comparison_config_id': config_id, 'split_position': args.split,
            'total_round_budget': args.total_rounds, 'synthetic': bool(args.synthetic)}


def args_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    p.add_argument('--model-family', choices=('resnet18', 'cnn'), default='resnet18',
                   help=('Saved baseline architecture. cnn selects the CIFAR-10 compact-CNN '
                         'three-mode unlearning profile backed by initial_model2.'))
    p.add_argument('--dataset', choices=('mnist', 'cifar10', 'cifar100'), default='cifar100')
    p.add_argument(
        '--datasets', nargs='+', choices=('mnist', 'cifar10', 'cifar100'),
        default=['cifar100'],
        help='Datasets executed sequentially by the comparison entry; default: cifar100.',
    )
    p.add_argument('--split', type=int, default=2)
    p.add_argument('--distributions', nargs='+', choices=DISTRIBUTIONS, default=list(DISTRIBUTIONS))
    p.add_argument(
        '--modes', nargs='+', choices=MODES,
        default=['client_only', 'server_only', 'joint'],
        help='Unlearning modes to run; default: client_only server_only joint.',
    )
    p.add_argument('--algorithms', nargs='+', choices=ALGORITHMS, default=list(ALGORITHMS))
    p.add_argument('--seed', type=int, default=42)
    p.add_argument(
        '--seeds', nargs='+', type=int, default=[42],
        help='Saved baseline seeds; default: 42. Pass --seeds explicitly to override.',
    )
    p.add_argument('--initial-root', type=Path, default=ROOT / 'initial_model')
    p.add_argument('--original-rounds', type=int, default=None, help='Resolved from saved initial_model configuration')
    p.add_argument('--retrain-rounds', type=int, default=None, help='Resolved from saved initial_model configuration')
    p.add_argument('--local-epochs', type=int, default=1)
    p.add_argument('--total-rounds', type=int, help='Default: 40 iterative unlearning/recovery rounds; excludes Original/Retrain')
    p.add_argument('--recovery-rounds', type=int, help='Legacy alias for total-rounds')
    p.add_argument('--unlearn-rounds', type=int, help='Legacy alias for total-rounds')
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--lr', type=float, default=0.005)
    p.add_argument('--mode-degradation-lr', type=float, default=0.005)
    p.add_argument('--salun-lr', type=float, default=0.013,
                   help='SalUn masked random-label/retain-data update learning rate')
    p.add_argument('--salun-mask-ratio', type=float, default=0.5,
                   help='Global fraction of writable parameters selected by SalUn saliency')
    p.add_argument('--fedcare-unlearning-epochs', type=int, default=1,
                   help='Projected-gradient-ascent passes over the forget set')
    p.add_argument('--fedcare-unlearning-lr', type=float, default=1e-4)
    p.add_argument('--fedcare-recovery-rounds', type=int,
                   help='Optional consistency check: total round budget minus FedCARE ascent epochs')
    p.add_argument('--fedcare-recovery-lr', type=float, default=0.005)
    p.add_argument('--fedcare-generator-steps', type=int, default=100,
                   help='Data-free generator optimization steps; trained once per saved Original')
    p.add_argument('--fedcare-generator-lr', type=float, default=1e-3)
    p.add_argument('--fedcare-reference-batch-size', type=int, default=32)
    p.add_argument('--fedmemprune-lr', type=float, default=1e-4,
                   help='FedMemPrune retained-client Adam learning rate')
    p.add_argument('--fedmemprune-local-epochs', type=int, default=3,
                   help='FedMemPrune local retained-data epochs per global round')
    p.add_argument('--fedmemprune-iid-ratio', type=float, default=0.3)
    p.add_argument('--fedmemprune-noniid-ratio', type=float, default=0.4)
    p.add_argument('--fedmemprune-class-ratio', type=float, default=0.2)
    p.add_argument('--importance-method', choices=('fisher', 'wanda'), default='fisher',
                   help='SURE post-training parameter-importance estimator')
    p.add_argument('--sure-negation-target', choices=('channel', 'neuron'), default='neuron',
                   help='channel or scalar-weight perturbation inside selected layers')
    p.add_argument('--dual-r-gamma', dest='dual_r_gamma',
                   type=float, default=1.0,
                   help='D=R_F*(1-gamma*R_R); SURE uses the raw continuous gate without GMM')
    p.add_argument('--forget-threshold', type=float, default=5.0)
    p.add_argument('--shadow-epochs', type=int, default=50)
    p.add_argument('--skip-mia', action='store_true')
    p.add_argument('--skip-plots', action='store_true')
    p.add_argument('--synthetic', action='store_true', help='Smoke test only; never real dataset results')
    p.add_argument('--cpu', action='store_true')
    p.add_argument('--dry-run', action='store_true', help='Print code configuration only; write no files')
    p.add_argument('--resume', action='store_true', help='Unsupported without configuration verification; use fresh output')
    return p


def make_params(args, mode='joint', algorithm='federaser'):
    resolve_round_budget(args)
    if not 0.0 <= float(args.dual_r_gamma) <= 2.0:
        raise ValueError('--dual-r-gamma must be in [0, 2]')
    if not 0.0 < float(args.salun_mask_ratio) <= 1.0:
        raise ValueError('--salun-mask-ratio must be in (0, 1]')
    if float(args.salun_lr) <= 0.0:
        raise ValueError('--salun-lr must be positive')
    if not 1 <= args.fedcare_unlearning_epochs <= args.total_rounds:
        raise ValueError('FedCARE ascent epochs must be within the total unlearning round budget')
    fedcare_recovery_rounds = args.total_rounds - args.fedcare_unlearning_epochs
    if args.fedcare_recovery_rounds not in (None, fedcare_recovery_rounds):
        raise ValueError('FedCARE ascent epochs and recovery rounds must sum to the total budget')
    if args.fedcare_generator_steps < 1 or args.fedcare_reference_batch_size < 2:
        raise ValueError('FedCARE generator steps must be positive and batch size must be >= 2')
    if min(args.fedcare_unlearning_lr, args.fedcare_recovery_lr,
           args.fedcare_generator_lr) <= 0.0:
        raise ValueError('FedCARE learning rates must be positive')
    if args.fedmemprune_lr <= 0.0 or args.fedmemprune_local_epochs < 1:
        raise ValueError('FedMemPrune learning rate and local epochs must be positive')
    for ratio in (args.fedmemprune_iid_ratio, args.fedmemprune_noniid_ratio,
                  args.fedmemprune_class_ratio):
        if not 0.0 < float(ratio) <= 1.0:
            raise ValueError('FedMemPrune drop ratios must be in (0, 1]')
    from .SFL_Unlearn_main import SFL_Arguments
    return SFL_Arguments(
        data_name=args.dataset, model_family=getattr(args, 'model_family', 'resnet18'),
        client_model_layers=args.split, N_total_client=10, N_client=10,
        global_epoch=(args.original_rounds if args.original_rounds is not None else
                      (200 if args.dataset in ('cifar10', 'cifar100') else 50)),
        local_epoch=args.local_epochs,
        local_batch_size=args.batch_size, test_batch_size=getattr(args, 'eval_batch_size', args.batch_size),
        local_lr=args.lr, seed=args.seed, use_gpu=not args.cpu,
        cuda_state=not args.cpu, forget_client_idx=0, forget_class=-1,
        data_distribution='iid', unlearning_mode=mode, unlearning_algorithm=algorithm,
        if_unlearning=False, save_global_model_history=True, history_on_cpu=True,
        save_unlearning_update_history=False, use_history_alpha=False,
        eval_original_mia_each_epoch=False, eval_retrain_mia_each_epoch=False,
        eval_epoch_mia_each_epoch=False, use_custom_weights=True,
        weight_strategy='data_size', client_weights=None, save_interval=1,
        forget_local_epoch_ratio=1.0, not_finetune_rounds=args.recovery_rounds,
        not_recovery_mode='fedavg', not_fda_post_recovery_rounds=0,
        fedosd_unlearn_rounds=args.fedosd_unlearn_rounds, fedosd_posttrain_rounds=args.fedosd_recovery_rounds,
        mode_total_rounds=args.unlearn_rounds, mode_target_scope='client',
        mode_lambda=0.95, mode_degrade_rounds=args.unlearn_rounds, mode_main_lr=args.lr,
        mode_degradation_lr=args.mode_degradation_lr,
        salun_unlearn_rounds=args.unlearn_rounds, salun_lr=args.salun_lr,
        salun_mask_ratio=args.salun_mask_ratio,
        fedcare_unlearning_epochs=args.fedcare_unlearning_epochs,
        fedcare_unlearning_lr=args.fedcare_unlearning_lr,
        fedcare_recovery_rounds=fedcare_recovery_rounds,
        fedcare_recovery_lr=args.fedcare_recovery_lr,
        fedcare_generator_steps=args.fedcare_generator_steps,
        fedcare_generator_lr=args.fedcare_generator_lr,
        fedcare_reference_batch_size=args.fedcare_reference_batch_size,
        fedmemprune_rounds=args.total_rounds,
        fedmemprune_lr=args.fedmemprune_lr,
        fedmemprune_local_epochs=args.fedmemprune_local_epochs,
        fedmemprune_iid_drop_ratio=args.fedmemprune_iid_ratio,
        fedmemprune_noniid_drop_ratio=args.fedmemprune_noniid_ratio,
        fedmemprune_class_drop_ratio=args.fedmemprune_class_ratio,
        unlearning_round_budget=args.total_rounds,
        batch_strict_fixed_side=True,
        sure_importance_method=args.importance_method,
        sure_fisher_importance_mode='fisher_parameter_magnitude2',
        sure_weight_only_importance=True,
        sure_use_dual_R=True,
        sure_dual_R_gamma=args.dual_r_gamma,
        not_retain_R_beta=getattr(args, 'beta_r', 0.25),
        not_forget_R_beta=getattr(args, 'beta_f', 0.99),
        negation_target=args.sure_negation_target,
        alpha_negation_gate_mode='raw_r',
        negation_strategy='joint_once' if mode == 'joint' else 'single_end_once')


def loader(dataset, ids, batch_size, shuffle=False, seed=42):
    import torch
    from torch.utils.data import DataLoader, Subset
    return DataLoader(Subset(dataset, list(ids)), batch_size=batch_size, shuffle=shuffle,
                      num_workers=0, generator=torch.Generator().manual_seed(seed))


def load_data(args):
    import torch
    from torch.utils.data import ConcatDataset, TensorDataset
    if args.synthetic:
        g = torch.Generator().manual_seed(args.seed)
        num_classes = 100 if args.dataset == 'cifar100' else 10
        labels = np.repeat(np.arange(num_classes), 120)
        shape = (1, 28, 28) if args.dataset == 'mnist' else (3, 32, 32)
        return TensorDataset(torch.randn(len(labels), *shape, generator=g),
                             torch.as_tensor(labels, dtype=torch.long)), labels
    from .data_preprocess import data_set
    train, test = data_set(args.dataset)
    labels = np.concatenate([np.asarray(train.targets), np.asarray(test.targets)])
    return ConcatDataset([train, test]), labels


def evaluate(pair, data_loader, device):
    import torch
    import torch.nn.functional as F
    client, server = pair
    client.to(device).eval(); server.to(device).eval()
    count, correct, loss = 0, 0, 0.0
    class_n = class_ok = None
    with torch.no_grad():
        for x, y in data_loader:
            x, y = x.to(device), y.to(device)
            out = server(client(x))
            if not torch.isfinite(out).all():
                raise FloatingPointError('Non-finite model logits during performance evaluation')
            if out.ndim != 2 or out.shape[1] < 2:
                raise ValueError(f'Expected classification logits [batch, classes], got {tuple(out.shape)}')
            if class_n is None:
                class_n = np.zeros(out.shape[1], dtype=int)
                class_ok = np.zeros(out.shape[1], dtype=int)
            elif len(class_n) != out.shape[1]:
                raise ValueError('The number of output classes changed during evaluation')
            hit = out.argmax(1).eq(y)
            batch_loss = F.cross_entropy(out, y, reduction='sum')
            if not torch.isfinite(batch_loss):
                raise FloatingPointError('Non-finite performance loss')
            loss += batch_loss.item()
            count += len(y); correct += hit.sum().item()
            class_n += torch.bincount(y, minlength=len(class_n)).cpu().numpy()
            class_ok += torch.bincount(y[hit], minlength=len(class_ok)).cpu().numpy()
    if count == 0:
        raise ValueError('Empty performance evaluation set')
    return dict(accuracy=100*correct/count, loss=loss/count, sample_count=count,
                **{f'class_{k}_accuracy': 100*class_ok[k]/class_n[k] if class_n[k] else 'N/A'
                   for k in range(len(class_n))})


def features(pair, data_loader, device):
    from .mia_core import extract_features
    return extract_features(pair, data_loader, device)






def prepare_mia(original, data, labels, manifest, args, params, device, folder):
    from .mia_core import split_pairs, fit_attack, PROTOCOL
    info = split_pairs(manifest['clients'][0]['train'],
        manifest['mia_fit_nonmember'] + manifest['mia_eval_nonmember'], labels, args.seed)
    def collect(stage):
        a = features(original, loader(data, info[stage+'_members'], args.batch_size), device)
        b = features(original, loader(data, info[stage+'_nonmembers'], args.batch_size), device)
        return np.concatenate((a,b)), np.r_[np.ones(len(a)), np.zeros(len(b))]
    x, y = collect('fit')
    xc, yc = collect('cal')
    attack = fit_attack(x, y, xc, yc, args.seed)
    info.update(protocol=PROTOCOL, threshold=attack.threshold, member_ratio='1:1',
                selected_attack=attack.name, candidates=attack.report)
    write_json(folder/'mia_indices.json', info)
    with (folder/'mia_attacker.pkl').open('wb') as f:
        pickle.dump(attack, f)
    return attack, info




def mia_metrics(pair, attack, info, data, args, device):
    if attack is None:
        return dict.fromkeys(MIA_SUMMARY_COLUMNS, 'Not computed')
    a = features(pair, loader(data, info['eval_members'], args.batch_size), device)
    b = features(pair, loader(data, info['eval_nonmembers'], args.batch_size), device)
    x, y = np.concatenate((a, b)), np.r_[np.ones(len(a)), np.zeros(len(b))]
    from .mia_core import metrics
    return metrics(attack, x, y, args.seed)


def write_summary(rows, path, comparison=None):
    """Keep five ordered MIA metrics in Excel; detailed metadata stays in checkpoints."""
    import pandas as pd
    for row in rows:
        if row.get('model_path') and not Path(row['model_path']).is_file():
            raise FileNotFoundError(f"Summary checkpoint missing: {row['model_path']}")
    frame = pd.DataFrame(rows)
    if comparison is not None:
        for key, value in comparison.items():
            frame[key] = value
    columns = list(frame.columns)
    first = next((i for i, key in enumerate(columns) if key.startswith('MIA_')), len(columns))
    before = [key for key in columns[:first] if not key.startswith('MIA_')]
    after = [key for key in columns[first:] if not key.startswith('MIA_')]
    for key in MIA_SUMMARY_COLUMNS:
        if key not in frame:
            frame[key] = 'Not computed'
        else:
            frame[key] = frame[key].fillna('Not computed')
    frame.reindex(columns=before + list(MIA_SUMMARY_COLUMNS) + after).to_excel(path, index=False)


def _verified_comparisons(frame):
    if 'comparison_config_id' not in frame:
        return frame.iloc[0:0]
    return frame.loc[frame['comparison_config_id'].fillna('').astype(str).str.strip().ne('')]


def build_mean_std_abs_gap_summary(representative, seeds=PAPER_SUMMARY_SEEDS):
    """Build NoT-style cross-seed metrics: mean +/- std and absolute gap to Retrain."""
    import pandas as pd

    required = {'dataset', 'distribution', 'mode', 'algorithm', 'seed'}
    if representative.empty or not required.issubset(representative.columns):
        return pd.DataFrame()
    selected = _verified_comparisons(representative).copy()
    selected['_seed_numeric'] = pd.to_numeric(selected['seed'], errors='coerce')
    selected = selected[selected['_seed_numeric'].isin(tuple(seeds))]
    metrics = [
        (source, output) for source, output in PAPER_SUMMARY_METRICS
        if source in selected
    ]
    if selected.empty or not metrics:
        return pd.DataFrame()
    for source, _ in metrics:
        selected[source] = pd.to_numeric(selected[source], errors='coerce')

    reference_keys = [key for key in COMPARISON_KEYS if key in selected]
    group_keys = reference_keys + ['algorithm']
    rows = []
    grouped = selected.groupby(group_keys, dropna=False, sort=True)
    for identity, group in grouped:
        row = dict(zip(group_keys, identity))
        used_seeds = sorted(group['_seed_numeric'].dropna().astype(int).unique().tolist())
        row.update(
            seeds_used=', '.join(map(str, used_seeds)),
            seed_count=len(used_seeds),
            seed_complete=set(used_seeds) == set(seeds),
        )
        for source, output in metrics:
            values = group[source].dropna()
            row[f'{output}_mean'] = values.mean() if not values.empty else np.nan
            row[f'{output}_std'] = values.std(ddof=1) if len(values) > 1 else np.nan
            row[f'{output}_count'] = int(values.count())
        rows.append(row)
    result = pd.DataFrame(rows)
    if result.empty:
        return result

    references = result[result['algorithm'] == 'Retrain'].drop_duplicates(reference_keys)
    references = references.set_index(reference_keys)
    for index, row in result.iterrows():
        reference_key = tuple(row[key] for key in reference_keys)
        reference = references.loc[reference_key] if reference_key in references.index else None
        for source, output in metrics:
            mean = row.get(f'{output}_mean')
            std = row.get(f'{output}_std')
            reference_mean = (
                reference.get(f'{output}_mean') if reference is not None else np.nan
            )
            gap = (
                abs(float(mean) - float(reference_mean))
                if pd.notna(mean) and pd.notna(reference_mean) else np.nan
            )
            result.at[index, f'{output}_abs_gap_vs_retrain'] = gap
            decimals = 4 if source.startswith('MIA_') else 2
            if pd.notna(mean):
                std_text = f'{float(std):.{decimals}f}' if pd.notna(std) else 'N/A'
                gap_text = f'{float(gap):.{decimals}f}' if pd.notna(gap) else 'N/A'
                result.at[index, f'{output}_mean_std_gap'] = (
                    f'{float(mean):.{decimals}f} ± {std_text} ({gap_text})'
                )
            else:
                result.at[index, f'{output}_mean_std_gap'] = 'N/A'
    return result


def consolidate_overall_summary(output_root, experiment_scope='client', seeds=PAPER_SUMMARY_SEEDS):
    """Combine per-run summaries into one cross-configuration workbook."""
    import pandas as pd

    output_root = Path(output_root)
    summary_paths = sorted(output_root.rglob('summary.xlsx')) if output_root.exists() else []
    frames = []
    for path in summary_paths:
        try:
            frame = pd.read_excel(path)
        except Exception as exc:
            print(f'Warning: cannot read summary for consolidation: {path}: {exc}', flush=True)
            continue
        if frame.empty:
            continue
        frame.insert(0, 'experiment_scope', experiment_scope)
        frame.insert(1, 'source_summary', str(path.relative_to(output_root)))
        frames.append(frame)
    if not frames:
        print(f'No summary.xlsx files found under {output_root}; overall summary not written.', flush=True)
        return None

    all_rows = pd.concat(frames, ignore_index=True, sort=False)
    if 'comparison_config_id' not in all_rows:
        all_rows['comparison_config_id'] = None
    all_rows['comparison_config_status'] = 'legacy_unverified'
    all_rows.loc[_verified_comparisons(all_rows).index, 'comparison_config_status'] = 'verified'
    for column, aliases in (('mode', LEGACY_MODES), ('retrain_mode', LEGACY_MODES),
                            ('algorithm', LEGACY_METHODS)):
        if column in all_rows:
            all_rows[column] = all_rows[column].replace(aliases)
    valid = all_rows.copy()
    valid['_legacy_source'] = valid['source_summary'].where(
        valid['comparison_config_status'] == 'legacy_unverified', ''
    )
    if 'status' in valid:
        valid = valid[valid['status'].fillna('OK').astype(str).str.upper() != 'FAILED']
    if 'checkpoint' in valid:
        priority = {
            'validation_best': 0,
            'loaded_reference': 0,
            'final': 1,
            'constraint_not_met': 2,
            'post_perturbation': 3,
        }
        valid['_selection_priority'] = valid['checkpoint'].map(priority).fillna(9)
    else:
        valid['_selection_priority'] = 9
    if 'constraint_met' in valid:
        constraint = valid['constraint_met'].astype(str).str.lower().map(
            {'true': 0, '1': 0, 'false': 1, '0': 1}
        ).fillna(0)
    else:
        constraint = pd.Series(0, index=valid.index)
    valid['_constraint_priority'] = constraint

    identity = [key for key in (*COMPARISON_KEYS, 'seed', 'algorithm', '_legacy_source')
                if key in valid]
    sort_columns = identity + ['_constraint_priority', '_selection_priority']
    representative = (
        valid.sort_values(sort_columns, kind='stable')
        .drop_duplicates(identity, keep='first')
        .drop(columns=['_constraint_priority', '_selection_priority'], errors='ignore')
    )

    numeric_candidates = [
        'validation_accuracy', 'accuracy', 'loss', 'forget_val_accuracy', 'retain_val_accuracy',
        'forget_train_accuracy', 'retain_train_accuracy',
        'forget_class_accuracy_before', 'forget_class_accuracy_after',
        'retain_class_accuracy_before', 'retain_class_accuracy_after',
        'class_0_accuracy', 'class_1_9_mean_accuracy',
        'MIA_ROC_AUC', 'MIA_accuracy', 'MIA_precision', 'MIA_recall', 'MIA_f1',
        'unlearning_seconds', 'recovery_seconds', 'total_unlearning_recovery_seconds',
        'extra_storage_MB', 'cost_actual_rounds', 'cost_projected_rounds',
        'fixed_communication_bytes', 'fixed_computation_flops',
        'recovery_communication_bytes', 'recovery_computation_flops',
        'actual_communication_bytes', 'actual_communication_GB',
        'actual_computation_flops', 'actual_computation_TFLOPs',
        'projected_40_communication_bytes', 'projected_40_communication_GB',
        'projected_40_computation_flops', 'projected_40_computation_TFLOPs',
    ]
    numeric_columns = []
    numeric_representative = representative.copy()
    for key in numeric_candidates:
        if key not in representative:
            continue
        converted = pd.to_numeric(representative[key], errors='coerce')
        if converted.notna().any():
            numeric_representative[key] = converted
            numeric_columns.append(key)

    group_keys = [key for key in (*COMPARISON_KEYS, 'algorithm') if key in representative]
    verified = _verified_comparisons(numeric_representative)
    if not verified.empty and group_keys and numeric_columns:
        grouped = verified.groupby(group_keys, dropna=False)[numeric_columns].agg(['mean', 'std', 'count'])
        grouped.columns = ['_'.join(filter(None, map(str, col))) for col in grouped.columns]
        grouped = grouped.reset_index()
    else:
        grouped = pd.DataFrame()

    if seeds is None:
        seeds = tuple(sorted(pd.to_numeric(representative['seed'], errors='coerce')
                             .dropna().astype(int).unique()))
    paper_metrics = build_mean_std_abs_gap_summary(representative, seeds=seeds)

    gap_rows = []
    if all(key in representative for key in (
        'dataset', 'seed', 'distribution', 'mode', 'algorithm'
    )):
        verified_rows = _verified_comparisons(representative)
        match_keys = [key for key in (*COMPARISON_KEYS, 'seed') if key in verified_rows]
        retrain = verified_rows[verified_rows['algorithm'] == 'Retrain']
        retrain = retrain.drop_duplicates(match_keys).set_index(match_keys)
        for _, row in verified_rows.iterrows():
            key = tuple(row[k] for k in match_keys)
            if key not in retrain.index:
                continue
            reference = retrain.loc[key]
            result = row.drop(labels='_legacy_source').to_dict()
            for metric in numeric_columns:
                lhs = pd.to_numeric(pd.Series([row.get(metric)]), errors='coerce').iloc[0]
                rhs = pd.to_numeric(pd.Series([reference.get(metric)]), errors='coerce').iloc[0]
                result[f'{metric}_gap_vs_retrain'] = lhs - rhs if pd.notna(lhs) and pd.notna(rhs) else np.nan
            gap_rows.append(result)
    gaps = pd.DataFrame(gap_rows)

    if 'status' in all_rows:
        status = all_rows.assign(status=all_rows['status'].fillna('OK')).groupby(
            [key for key in (*COMPARISON_KEYS, 'algorithm', 'status') if key in all_rows],
            dropna=False,
        ).size().reset_index(name='row_count')
    else:
        status = pd.DataFrame({'status': ['OK'], 'row_count': [len(all_rows)]})

    destination = output_root / 'overall_final_summary.xlsx'
    destination.parent.mkdir(parents=True, exist_ok=True)
    overview = pd.DataFrame([
        {'item': 'experiment_scope', 'value': experiment_scope},
        {'item': 'seeds', 'value': ', '.join(map(str, sorted(
            pd.to_numeric(representative.get('seed', pd.Series(dtype=float)), errors='coerce')
            .dropna().astype(int).unique().tolist()
        )))},
        {'item': 'datasets', 'value': ', '.join(sorted(
            representative.get('dataset', pd.Series(dtype=str)).dropna().astype(str).unique()
        ))},
        {'item': 'distributions', 'value': ', '.join(sorted(
            representative.get('distribution', pd.Series(dtype=str)).dropna().astype(str).unique()
        ))},
        {'item': 'modes', 'value': ', '.join(sorted(
            representative.get('mode', pd.Series(dtype=str)).dropna().astype(str).unique()
        ))},
        {'item': 'algorithms', 'value': ', '.join(sorted(
            representative.get('algorithm', pd.Series(dtype=str)).dropna().astype(str).unique()
        ))},
        {'item': 'source_summary_count', 'value': len(summary_paths)},
        {'item': 'representative_result_count', 'value': len(representative)},
        {'item': 'unverified_legacy_rows', 'value': int(
            all_rows['comparison_config_status'].eq('legacy_unverified').sum()
        )},
        {'item': 'grouped_statistics', 'value': 'mean, standard deviation, and count within each verified configuration'},
        {'item': 'summary_seeds', 'value': ', '.join(map(str, seeds))},
        {'item': 'paper_summary_format', 'value': 'mean ± sample standard deviation (absolute gap versus Retrain mean)'},
    ])
    with pd.ExcelWriter(destination, engine='openpyxl') as writer:
        overview.to_excel(writer, sheet_name='experiment_overview', index=False)
        representative.drop(columns='_legacy_source').to_excel(writer, sheet_name='final_results', index=False)
        all_rows.to_excel(writer, sheet_name='all_checkpoints', index=False)
        if not grouped.empty:
            grouped.to_excel(writer, sheet_name='grouped_means', index=False)
        if not paper_metrics.empty:
            paper_metrics.to_excel(writer, sheet_name='mean_std_abs_gap', index=False)
        if not gaps.empty:
            gaps.to_excel(writer, sheet_name='gaps_vs_retrain', index=False)
        status.to_excel(writer, sheet_name='run_status', index=False)
    print(f'Overall summary written: {destination}', flush=True)
    return destination




def representation(pair, val_loader, device, folder):
    import torch
    import matplotlib
    matplotlib.use('Agg')
    from .representation_plotting import save_endpoint_pca
    from sklearn.decomposition import PCA
    folder.mkdir(parents=True, exist_ok=True)
    c_features, s_features, ys = [], [], []
    pair[0].to(device).eval(); pair[1].to(device).eval()
    classifier = pair[1].fc2 if hasattr(pair[1], 'fc2') else pair[1].fc
    handle = classifier.register_forward_pre_hook(
        lambda module, inputs: s_features.append(inputs[0].detach().cpu().numpy()))
    try:
        with torch.no_grad():
            for x, y in val_loader:
                z = pair[0](x.to(device))
                c_features.append(z.flatten(1).cpu().numpy())
                pair[1](z); ys.append(y.numpy())
    finally:
        handle.remove()
    labels = np.concatenate(ys)
    coords = [PCA(n_components=2, svd_solver='randomized', random_state=42).fit_transform(np.concatenate(f))
              for f in (c_features, s_features)]
    np.savez_compressed(folder/'pca_coordinates.npz', client=coords[0], server=coords[1], labels=labels)
    save_endpoint_pca(coords, labels, folder)


def save_model(path, pair, metadata):
    from .checkpoints import plain_metadata, save_tensor_checkpoint
    path.parent.mkdir(parents=True, exist_ok=True)
    save_tensor_checkpoint({
        'client': {k:v.detach().cpu() for k,v in pair[0].state_dict().items()},
        'server': {k:v.detach().cpu() for k,v in pair[1].state_dict().items()},
        'metadata': plain_metadata(metadata),
    }, path)


def export_run(name, mode, distribution, pairs, epochs, stages, params, args,
               data, manifest, attack, attack_info, folder, costs):
    import pandas as pd
    device = 'cuda' if params.use_gpu and params.cuda_state else 'cpu'
    batch_size = getattr(args, 'eval_batch_size', args.batch_size)
    val = loader(data, manifest['validation'], batch_size)
    test = loader(data, manifest['performance_test'], batch_size)
    forget_probe = loader(data, manifest['clients'][0]['probe'], batch_size)
    retain_probe = loader(data, sum((c['probe'] for c in manifest['clients'][1:]), []), batch_size)
    forget_val = loader(data, manifest['forget_validation'], batch_size)
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (pair, epoch, stage) in enumerate(zip(pairs, epochs, stages)):
        row = dict(dataset=args.dataset, epoch=int(epoch), stage=stage,
                   split='validation', split_position=args.split,
                   **evaluate(pair, val, device))
        for prefix, dl in (('forget_train', forget_probe), ('retain_train', retain_probe)):
            ev = evaluate(pair, dl, device)
            row.update({prefix+'_accuracy':ev['accuracy'], prefix+'_loss':ev['loss'],
                        prefix+'_sample_count':ev['sample_count']})
        row['forget_val_accuracy'] = evaluate(pair, forget_val, device)['accuracy']
        if getattr(args, 'class_unlearning', False):
            row['retain_val_accuracy'] = evaluate(pair, loader(data, manifest['retain_validation'], batch_size), device)['accuracy']
        row['forget_class'] = manifest['forget_class']
        row['eligible'] = (
            name in ('Original', 'Retrain')
            or int(epoch) > 0
        )
        rows.append(row)
    for pair in pairs:
        pair[0].cpu(); pair[1].cpu()
    pd.DataFrame(rows).to_excel(folder/(name+'.xlsx'), index=False)
    summaries = []
    class_unlearning = getattr(args, 'class_unlearning', False)
    provenance = task_metadata('class' if class_unlearning else 'client')
    threshold = float(args.forget_threshold)
    selections = select_checkpoints(rows, name, distribution, threshold,
                                    class_unlearning=class_unlearning)
    if (
        getattr(args, 'include_post_perturbation_summary', False)
        and name not in ('Original', 'Retrain')
        and rows
        and rows[0].get('stage') == 'unlearning'
        and not any(kind == 'post_perturbation' for kind, _, _ in selections)
    ):
        selections.append((
            'post_perturbation',
            0,
            rows[0]['forget_val_accuracy'] <= threshold
            if distribution == 'mix_class' else True,
        ))
    if getattr(args, 'split_sweep', False) and name not in ('Original', 'Retrain'):
        if distribution == 'mix_class':
            eligible = [i for i, row in enumerate(rows)
                        if row['eligible'] and row['forget_val_accuracy'] <= threshold]
            if eligible:
                selections = [('validation_best', max(
                    eligible, key=lambda i: (rows[i]['accuracy'], -i)), True)]
            else:
                fallback_pool = [i for i, row in enumerate(rows) if row['eligible']]
                fallback = min(
                    fallback_pool,
                    key=lambda i: (
                        rows[i]['forget_val_accuracy'],
                        -rows[i]['accuracy'],
                        i,
                    ),
                ) if fallback_pool else len(rows) - 1
                selections = [('constraint_not_met', fallback, False)]
        if not any(kind == 'final' for kind, _, _ in selections):
            selections.append(('final', len(rows) - 1,
                               rows[-1]['forget_val_accuracy'] <= threshold if distribution == 'mix_class' else True))
        selections.append(('post_perturbation', 0,
                           rows[0]['forget_val_accuracy'] <= threshold if distribution == 'mix_class' else True))
    for kind, i, qualified in selections:
        pair, validation = pairs[i], rows[i]
        row = dict(algorithm=name, mode=mode, dataset=args.dataset,
                   model_family=getattr(args, 'model_family', 'resnet18'),
                   distribution=distribution, seed=args.seed, split_position=args.split,
                   distribution_semantics=manifest['distribution_semantics'],
                   sure_granularity=(costs.get('perturbation_granularity', 'channel')
                       if (name == 'SURE' or name in getattr(args, 'ablation_variants', {}))
                       else 'N/A'),
                   checkpoint=kind, constraint_met=qualified, epoch=validation['epoch'],
                   forget_val_accuracy=validation['forget_val_accuracy'],
                   forget_class=manifest['forget_class'],
                   forget_validation_scope=manifest['forget_validation_scope'],
                   stage=validation['stage'], validation_accuracy=validation['accuracy'],
                   split='test', **evaluate(pair, test, device), **costs)
        if class_unlearning:
            row['retain_val_accuracy'] = validation['retain_val_accuracy']
        row.update({k:v for k,v in validation.items() if k.startswith(('forget_train_', 'retain_train_'))})
        row.update(mia_metrics(pair, attack, attack_info, data, args, device))
        if getattr(args, 'class_unlearning', False):
            row.update(forget_class_accuracy_before=manifest['forget_class_accuracy_before'],
                       retain_class_accuracy_before=manifest['retain_class_accuracy_before'],
                       forget_class_accuracy_after=evaluate(pair, loader(data, manifest['forget_test'], batch_size), device)['accuracy'],
                       retain_class_accuracy_after=evaluate(pair, loader(data, manifest['retain_test'], batch_size), device)['accuracy'])
        path = folder/'models'/name/(kind+'.pt')
        row['model_path'] = str(path.resolve())
        save_model(path, pair, {**getattr(args, 'baseline_metadata', {}), **row, **provenance})
        if kind != 'final' and not args.skip_plots:
            plot_folder = folder/'representations'/name
            if getattr(args, 'split_sweep', False):
                plot_folder = plot_folder/kind
            representation(pair, val, device, plot_folder)
        pair[0].cpu(); pair[1].cpu()
        summaries.append(row)
    # Keep a last checkpoint for auditing, but constrained groups have one summary row.
    save_model(folder/'models'/name/'last.pt', pairs[-1],
               dict(getattr(args, 'baseline_metadata', {}), algorithm=name, mode=mode,
                    epoch=int(epochs[-1]), stage=stages[-1], **provenance))
    if getattr(args, 'split_sweep', False):
        write_summary(summaries, folder/(name + '_checkpoints.xlsx'))
        selected = [row for row in summaries if row['checkpoint'] == 'validation_best']
        if selected:
            return selected
        return [dict(algorithm=name, mode=mode, distribution=distribution, seed=args.seed,
                     split_position=args.split, status='NO_QUALIFIED_CHECKPOINT',
                     constraint_met=False, checkpoint='none',
                     selection_rule=f'forget class validation accuracy <= {threshold}%',
                     note='Diagnostic checkpoint metrics are in the separate *_checkpoints.xlsx file')]
    return summaries


def cpu_history(result):
    for key in ('all_global_client_models', 'all_global_server_models'):
        for model in result[key]:
            model.cpu()
    for key in ('best_model', 'final_model'):
        for side in ('client', 'server'):
            result[key][side].cpu()
    return result


def check_fixed(pairs, original, mode, name):
    import torch
    if mode == 'joint':
        return
    side = 1 if mode == 'client_only' else 0
    reference = original[side].state_dict()
    for i, pair in enumerate(pairs):
        # FedEraser's round zero is its historical starting point, not an output.
        if name == 'FedEraser' and i == 0:
            continue
        for key, value in pair[side].state_dict().items():
            if not torch.equal(value.cpu(), reference[key].cpu()):
                raise AssertionError(f'{name}: fixed side changed at checkpoint {i}: {key}')


def algorithm_run(name, mode, history, initial, original, loaders, val, params, args, folder):
    import torch
    from .checkpoints import load_tensor_checkpoint, save_tensor_checkpoint
    from . import SFL_Unlearn_base as ub
    from .SFL_Unlearn_main import set_all_seeds
    set_all_seeds(args.seed)
    p = copy.copy(params)
    p._update_unlearning_flags(mode)
    p.if_unlearning = True
    p.if_retrain = False
    p.initial_client_model_for_update_history = initial[0]
    p.initial_server_model_for_update_history = initial[1]
    p.final_original_client_model_for_unlearning = original[0]
    p.final_original_server_model_for_unlearning = original[1]
    if hasattr(args, 'historical_learning_rates'):
        p.historical_learning_rates = args.historical_learning_rates
    timer = StageTimer()
    p.batch_stage_timer = timer
    variant = getattr(args, 'ablation_variants', {}).get(name)
    prerequisites = folder/'algorithm_state'/name
    if variant is not None:
        name = variant['algorithm']
        for key, value in variant.get('parameters', {}).items():
            setattr(p, key, value)
    if name == 'SURE':
        p.collect_ablation_diagnostics = True
        p.ablation_negation_diagnostics = {}
        p.ablation_recovery_gate_diagnostics = {}
    prerequisites.mkdir(parents=True, exist_ok=True)
    if name == 'FedCARE':
        shared_fedcare = folder.parents[1] / 'shared_baselines' / str(p.data_distribution) / 'algorithm_state' / 'FedCARE'
        p.fedcare_generator_cache_path = str(shared_fedcare / 'generator.pt')
    # Disk footprint of persisted algorithm prerequisites, excluding evaluation checkpoints.
    history_bytes = 0
    if name in ('FedEraser', 'FedRecovery'):
        if history is None:
            from .initial_model_bridge import MissingTrainingHistory
            raise MissingTrainingHistory('Missing genuine Original training history; no retraining fallback')
        # Historical reconstruction uses at most the requested number of chunks.
        p.save_interval = max(1, int(np.ceil((len(history[0])-1) / args.unlearn_rounds)))
        p.history_unlearn_rounds = args.unlearn_rounds
        if hasattr(history[0], 'store'):
            paths = history[0].store.paths
            history_bytes = sum(path.stat().st_size for path in paths)
            write_json(prerequisites/'history_source.json', {
                'files': [str(path.resolve()) for path in paths],
                'bytes_required': history_bytes, 'loading': 'lazy; shared read-only input, not copied',
                'historical_epochs': len(paths)-1, 'reconstruction_chunks_at_most': args.unlearn_rounds})
        else:
            torch.save({'client': [m.state_dict() for m in history[0][:-1]],
                        'server': [m.state_dict() for m in history[1][:-1]]}, prerequisites/'history.pt')
    timer.switch('recovery' if name == 'Finetune' else 'unlearning')
    try:
        if name == 'Finetune':
            current = tuple(copy.deepcopy(m) for m in original)
            pairs, epochs = [tuple(copy.deepcopy(m).cpu() for m in current)], [0]
            weights = [len(dl.dataset) for i, dl in enumerate(loaders) if i != p.forget_client_idx]
            weights = [w/sum(weights) for w in weights]
            base_lr = float(p.local_lr)
            for epoch in range(1, args.recovery_rounds+1):
                p.local_lr = ub.unlearning_learning_rate(epoch, args.recovery_rounds, base_lr)
                cs, ss = ub.sfl_global_train_once_with_mode(
                    *current, loaders, None, p, mode=mode, client_weights=weights)
                current = (ub.sfl_fedavg(cs, weights) if mode != 'server_only' else current[0],
                           ub.sfl_fedavg(ss, weights) if mode != 'client_only' else current[1])
                pairs.append(tuple(copy.deepcopy(m).cpu() for m in current)); epochs.append(epoch)
            p.local_lr = base_lr
            stages = ['recovery']*len(pairs)
        else:
            p.unlearning_algorithm = {
                'MoDe': 'mode', 'SalUn': 'salun',
                'FedCARE': 'fedcare', 'FedMemPrune': 'fedmemprune'
            }.get(name, name.lower())
            if name == 'SURE':
                if variant is None or 'use_history_alpha' not in variant.get('parameters', {}):
                    p.use_history_alpha = True
                p.sure_online_alpha = True
                if variant is None or 'not_recovery_mode' not in variant.get('parameters', {}):
                    p.not_recovery_mode = 'retain_R'
                p.negation_strategy = 'joint_once' if mode == 'joint' else 'single_end_once'
            prepare_importance = (
                name == 'SURE'
                or bool(getattr(p, 'prepare_sure_importance_for_recovery', False))
            )
            if prepare_importance:
                p.sure_online_alpha = True
                shared_importance_path = None
                if bool(getattr(args, 'reuse_ablation_importance', False)):
                    importance_method = str(
                        getattr(p, 'sure_importance_method', 'fisher')
                    ).strip().lower()
                    importance_detail = str(
                        getattr(p, 'sure_fisher_importance_mode', 'N/A')
                        if importance_method == 'fisher' else 'wanda'
                    ).strip().lower()
                    cache_tag = ''.join(
                        character if character.isalnum() else '_'
                        for character in f'{importance_method}_{importance_detail}'
                    )
                    shared_importance_path = (
                        args.output / 'shared_baselines' / str(p.data_distribution)
                        / f'importance_R_{cache_tag}.pt'
                    )
                if shared_importance_path is not None and shared_importance_path.is_file():
                    r_state = load_tensor_checkpoint(shared_importance_path)
                    for side, detail in r_state.items():
                        setattr(p, f'sure_temporal_{side}_R_cache', detail['R_cache'])
                        setattr(p, f'sure_temporal_{side}_alpha_cache', {})
                        setattr(p, f'sure_temporal_{side}_alpha_info', detail['infos'])
                else:
                    if getattr(args, 'class_unlearning', False):
                        from .run_algorithm_batch2 import class_fisher_state
                        r_state = class_fisher_state(p, original, args)
                    else:
                        ub.initialize_sure_online_state(
                            p,
                            {i: args.original_rounds for i in range(len(loaders))},
                        )
                        r_state = ub.finalize_sure_online_state(p, *original, client_loaders=loaders)
                    if shared_importance_path is not None:
                        shared_importance_path.parent.mkdir(parents=True, exist_ok=True)
                        save_tensor_checkpoint(r_state, shared_importance_path)
                with timer.exclude():
                    save_tensor_checkpoint(r_state, prerequisites/'importance_R.pt')
                    if shared_importance_path is not None:
                        write_json(prerequisites/'importance_source.json', {
                            'path': str(shared_importance_path.resolve()),
                            'shared_read_only': True,
                            'importance': 'parameter-weighted Fisher theta^2 F',
                        })
            with timer.exclude():
                write_json(prerequisites/'effective_parameters.json', scalar_config(p))
            if getattr(args, 'ablation_variants', None):
                # Fisher scans must not advance the subsequent recovery data order.
                set_all_seeds(args.seed)
                for i, data_loader in enumerate(loaders):
                    if data_loader.generator is not None:
                        data_loader.generator.manual_seed(args.seed + i)
            inputs = history if name in ('FedEraser', 'FedRecovery') else ([original[0]], [original[1]])
            cs, ss, epochs = ub.sfl_unlearning_with_mode(
                *inputs, loaders, val, val, p)
            pairs = list(zip(cs, ss))
            if name == 'SalUn':
                with timer.exclude():
                    mask_state = getattr(p, 'salun_mask_state', None)
                    if mask_state:
                        torch.save(mask_state, prerequisites/'saliency_mask.pt')
                        write_json(prerequisites/'saliency_diagnostics.json',
                                   getattr(p, 'salun_mask_diagnostics', {}))
            if name == 'FedCARE':
                with timer.exclude():
                    write_json(prerequisites/'fedcare_diagnostics.json',
                               getattr(p, 'fedcare_diagnostics', {}))
            if name == 'FedMemPrune':
                with timer.exclude():
                    mask_state = getattr(p, 'fedmemprune_mask_state', None)
                    if mask_state:
                        torch.save(mask_state, prerequisites/'redundant_mask.pt')
                    write_json(prerequisites/'fedmemprune_diagnostics.json',
                               getattr(p, 'fedmemprune_diagnostics', {}))
            if name == 'FedRecovery':
                with timer.exclude():
                    write_json(prerequisites/'history_steps.json', {'historical_end_epochs':epochs})
                epochs = list(range(1, len(pairs)+1))
            if name in ('NoT', 'SURE'):
                stages = ['unlearning'] + ['recovery']*(len(pairs)-1)
            elif name == 'FedOSD':
                stages = ['unlearning' if e <= args.fedosd_unlearn_rounds else 'recovery' for e in epochs]
            elif name == 'FedCARE':
                unlearning_count = int(getattr(p, 'fedcare_unlearning_checkpoint_count', 1))
                stages = ['unlearning' if i < unlearning_count else 'recovery'
                          for i in range(len(pairs))]
            elif name == 'FedMemPrune':
                unlearning_count = int(getattr(
                    p, 'fedmemprune_unlearning_checkpoint_count', 1
                ))
                stages = ['unlearning' if i < unlearning_count else 'recovery'
                          for i in range(len(pairs))]
            else:
                stages = ['unlearning']*len(pairs)
    finally:
        timer.switch(None)
    check_fixed(pairs, original, mode, name)
    storage = (history_bytes + sum(f.stat().st_size for f in prerequisites.glob('*.pt')))/1_000_000
    has_recovery = name in ('NoT','SURE','Finetune','FedOSD','FedCARE','FedMemPrune')
    costs = {'extra_storage_MB': storage,
             'total_round_budget': args.total_rounds,
             'storage_scope':'required prerequisite files including referenced shared history; not RAM/VRAM; do not sum shared history across algorithms',
             'referenced_history_MB': history_bytes/1_000_000,
             'unlearning_seconds': timer.seconds['unlearning'] if name != 'Finetune' else 'N/A',
             'recovery_seconds':timer.seconds['recovery'] if has_recovery else 'N/A',
             'cost_scope':'complete run; repeated checkpoint rows must not be summed'}
    if getattr(args, 'class_unlearning', False) and hasattr(args, 'class_fisher_loaders'):
        p.cost_importance_sample_count = sum(
            len(data_loader.dataset) for data_loader in args.class_fisher_loaders
        )
    from .experiment_costs import estimate_algorithm_cost
    cost_estimate = estimate_algorithm_cost(
        name, mode, original, loaders, p, args, epochs
    )
    costs.update(cost_estimate)
    write_json(prerequisites/'cost_estimate.json', cost_estimate)
    if name == 'SURE':
        if variant is not None:
            costs.update(ablation_base=name, **variant['parameters'])
        diagnostics = p.ablation_negation_diagnostics
        if mode == 'joint':
            selected_layer_count = sum(
                len(detail.get('selected_layers', []))
                for detail in diagnostics.values()
            )
            valid_diagnostics = (
                len(diagnostics) == 1
                and set(diagnostics).issubset({'client', 'server'})
                and selected_layer_count == 1
            )
        else:
            expected_side = 'client' if mode == 'client_only' else 'server'
            valid_diagnostics = set(diagnostics) == {expected_side}
        if not valid_diagnostics:
            raise ValueError(
                'Joint mode requires exactly one Fisher-based perturbation layer; '
                'fallback or multi-endpoint perturbation detected'
            )
        write_json(prerequisites/'negation_diagnostics.json', diagnostics)
        recovery_gate_diagnostics = getattr(p, 'ablation_recovery_gate_diagnostics', {})
        write_json(prerequisites/'recovery_gate_diagnostics.json', recovery_gate_diagnostics)
        costs.update(
            importance_method=getattr(p, 'sure_importance_method', 'fisher'),
            perturbation_granularity=getattr(p, 'negation_target', 'channel'),
            perturbation_formula=(
                'HardLayerNegation'
                if getattr(p, 'fixed_negation_alpha', None) == -1
                and getattr(p, 'negation_target', 'neuron') == 'layer'
                else 'NewFormula'
            ),
            perturbation_gate_mode=getattr(p, 'alpha_negation_gate_mode', 'raw_r'),
            dual_R_perturbation_gate=getattr(p, 'sure_use_dual_R', True),
            dual_R_gamma=getattr(p, 'sure_dual_R_gamma', 1.0),
            selected_layers=json.dumps({k: v['selected_layers'] for k, v in diagnostics.items()}),
            perturbation_delta_l2=sum(v['delta_l2'] ** 2 for v in diagnostics.values()) ** .5,
            perturbation_relative_l2=(sum(v['delta_l2'] ** 2 for v in diagnostics.values()) ** .5 /
                                      (sum(v['reference_l2'] ** 2 for v in diagnostics.values()) ** .5 + 1e-12)),
            perturbation_norm_scope='writable endpoints',
            negation_diagnostics_path=str((prerequisites/'negation_diagnostics.json').resolve()),
            recovery_gate_diagnostics_path=str((prerequisites/'recovery_gate_diagnostics.json').resolve()),
        )
    elif name == 'SalUn':
        diagnostics = getattr(p, 'salun_mask_diagnostics', {})
        costs.update(
            salun_mask_ratio_requested=getattr(p, 'salun_mask_ratio', 0.5),
            salun_mask_ratio_actual=diagnostics.get('mask_ratio_actual', 'N/A'),
            salun_selected_parameters=diagnostics.get('selected_parameters', 'N/A'),
            salun_total_writable_parameters=diagnostics.get('total_writable_parameters', 'N/A'),
            salun_learning_rate=getattr(p, 'salun_lr', 0.013),
            salun_protocol=diagnostics.get('protocol', 'N/A'),
        )
    elif name == 'FedCARE':
        diagnostics = getattr(p, 'fedcare_diagnostics', {})
        generator = diagnostics.get('generator', {})
        generator_path = Path(getattr(p, 'fedcare_generator_cache_path', ''))
        generator_storage = (generator_path.stat().st_size / 1_000_000
                             if generator_path.is_file() else 0.0)
        generator_training_seconds = float(generator.get('training_seconds', 0.0) or 0.0)
        if bool(generator.get('loaded_from_cache', False)):
            costs['unlearning_seconds'] += generator_training_seconds
        costs['extra_storage_MB'] += generator_storage
        costs['cost_scope'] = (
            'complete run including the shared data-free generator; '
            'do not sum shared generator storage across modes'
        )
        costs.update(
            fedcare_protocol=diagnostics.get('protocol', 'N/A'),
            fedcare_target_scope=diagnostics.get('target_scope', 'N/A'),
            fedcare_projected_ascent_steps=diagnostics.get('projected_ascent_steps', 'N/A'),
            fedcare_projected_conflict_steps=diagnostics.get('projected_conflict_steps', 'N/A'),
            fedcare_recovery_parameter_scope=diagnostics.get('recovery_parameter_scope', 'N/A'),
            fedcare_rollback_conflict_rounds=diagnostics.get('rollback_conflict_rounds', 'N/A'),
            fedcare_generator_steps=generator.get('training_steps', 'N/A'),
            fedcare_generator_training_seconds=generator_training_seconds,
            fedcare_generator_storage_MB=generator_storage,
            fedcare_generator_loaded_from_cache=generator.get('loaded_from_cache', 'N/A'),
            fedcare_source_status=generator.get('source_status_at_implementation', 'N/A'),
            fedcare_diagnostics_path=str((prerequisites/'fedcare_diagnostics.json').resolve()),
        )
    elif name == 'FedMemPrune':
        diagnostics = getattr(p, 'fedmemprune_diagnostics', {})
        costs.update(
            fedmemprune_protocol=diagnostics.get('protocol', 'N/A'),
            fedmemprune_target_scope=diagnostics.get('target_scope', 'N/A'),
            fedmemprune_drop_ratio_requested=diagnostics.get('drop_ratio_requested', 'N/A'),
            fedmemprune_drop_ratio_actual=diagnostics.get('drop_ratio_actual', 'N/A'),
            fedmemprune_eligible_parameters=diagnostics.get('eligible_parameters', 'N/A'),
            fedmemprune_reset_parameters=diagnostics.get('reset_parameters', 'N/A'),
            fedmemprune_selected_by_side=json.dumps(
                diagnostics.get('selected_by_side', {}), ensure_ascii=False
            ),
            fedmemprune_learning_rate=diagnostics.get('learning_rate', 'N/A'),
            fedmemprune_local_epochs=diagnostics.get('local_epochs', 'N/A'),
            fedmemprune_reference_paper=diagnostics.get('reference_paper', 'N/A'),
            fedmemprune_reference_repository=diagnostics.get('reference_repository', 'N/A'),
            fedmemprune_diagnostics_path=str(
                (prerequisites/'fedmemprune_diagnostics.json').resolve()
            ),
        )
    if getattr(args, 'class_unlearning', False) and name == 'SURE':
        costs['shared_importance_seconds'] = args.class_fisher_seconds
        costs['unlearning_seconds'] += args.class_fisher_seconds
        costs['cost_scope'] = 'complete run plus shared Fisher estimation charged once per mode; do not sum shared costs'
        costs['class_forget_strength'] = args.class_forget_strength
        costs['sure_importance_method'] = args.importance_method
        costs['sure_fisher_importance_mode'] = (
            args.fisher_mode if args.importance_method == 'fisher' else 'N/A'
        )
    return pairs, epochs, stages, costs


def distribution_args(args, distribution):
    """The saved checkpoint configuration, not current training defaults, wins."""
    from .initial_model_bridge import resolve_args
    return resolve_args(args, distribution)


def run_group(args, distribution):
    from .initial_model_bridge import (load_references, load_saved_data,
                                     load_training_history, MissingTrainingHistory, preflight_group)
    import torch
    from .SFL_Unlearn_main import set_all_seeds
    args = preflight_group(args, distribution)
    shared = args.output/'shared_baselines'/distribution
    if shared.exists() and any(shared.iterdir()):
        raise FileExistsError(f'Preserve previous results: {shared}')
    references = load_references(args)
    full_retrain = bool(getattr(args, 'split_sweep', False))
    training_data, data, labels, manifest = load_saved_data(args)
    initial = references['Initialization'][0]
    original = references['Original'][0]
    set_all_seeds(args.seed)
    params = make_params(args)
    params.cuda_state = torch.cuda.is_available() and not args.cpu
    params.data_distribution = distribution
    params.batch_data_distribution = distribution
    params.forget_class = manifest['forget_class']
    params.optimizer_momentum = args.optimizer_momentum
    params.optimizer_weight_decay = args.optimizer_weight_decay
    shared.mkdir(parents=True, exist_ok=True)
    write_json(shared/'effective_parameters.json', scalar_config(params))
    comparison = register_comparison_config(args, params, distribution, manifest, shared)
    write_json(shared/'data_indices.json', manifest)
    write_json(shared/'baseline_protocol.json', {
        'source': str(args.source_folder.resolve()),
        'model_family': getattr(args, 'model_family', 'resnet18'),
        'architecture': args.baseline_metadata.get('architecture'),
        'original_best_epoch': references['Original'][1]['epoch'],
        'retrain_best_epoch': references['Retrain'][1]['epoch'] if 'Retrain' in references else None,
        'retrain_best_epochs_by_mode': {mode: references['Retrain' if mode == 'joint' or full_retrain else 'Retrain_' + mode][1]['epoch']
                                       for mode in args.modes} if 'Retrain' in references else {},
        'baseline_training_executed': False,
        'retrain_reference': ('full bilateral Retrain, repartitioned; NOT a constrained single-side reference' if full_retrain else
                              'independently trained Retrain_client_only / Retrain_server_only; joint=full Retrain'),
        'evaluation_split': args.split,
        'constrained_distributions': ['mix_class', 'semi_iid', 'extreme_noniid'],
        'forget_class': manifest['forget_class'],
        'selection': 'for exclusive classes, threshold target accuracy; maximize overall validation accuracy',
        'forget_threshold_percent': args.forget_threshold,
        'unlearning_round_budget': args.total_rounds,
        'training_preprocessing': 'same training transform as initial_model',
        'evaluation_preprocessing': 'deterministic; same normalization as initial_model',
        'learning_rate': 'saved initial learning rate; algorithm-specific update rules retained',
        'mia_nonmember_scope': manifest.get('mia_nonmember_scope', 'original saved MIA pools'),
        'cost_accounting': {
            'actual': 'logical communication bytes and analytical FLOPs for all executed rounds',
            'projected_40': 'one-off cost kept once; iterative per-round cost extended to 40 rounds',
            'excluded': ['validation', 'MIA', 'checkpoint I/O', 'Excel generation'],
            'server_roles': 'no communication is counted between aggregation server and split server',
            'original': 'loaded reference; communication and computation costs marked N/A',
            'retrain': 'full training cost reconstructed from the saved training configuration',
        },
    })
    device = 'cuda' if params.cuda_state else 'cpu'
    def training_loaders():
        return [loader(training_data, c['train'], args.batch_size, True, args.seed+i)
                for i,c in enumerate(manifest['clients'])]
    val = loader(data, manifest['validation'], args.eval_batch_size)
    attack, attack_info = None, {}
    if not args.skip_mia:
        try:
            attack, attack_info = prepare_mia(original, data, labels, manifest, args, params, device, shared)
        except ValueError as exc:
            if 'Insufficient class-matched MIA samples' not in str(exc):
                raise
            write_json(shared/'mia_unavailable.json', {'reason': str(exc)})
            print(f'MIA unavailable: {exc}; performance/unlearning experiments continue', flush=True)
    history, history_error = None, None
    if any(name in args.algorithms for name in ('FedEraser', 'FedRecovery')):
        try:
            history = load_training_history(args, references['Original'])
        except MissingTrainingHistory as exc:
            history_error = str(exc)
            print(history_error, flush=True)
    for mode in args.modes:
        folder = args.output/mode/distribution
        if folder.exists() and any(folder.iterdir()):
            raise FileExistsError(f'Preserve previous results: {folder}')
        folder.mkdir(parents=True, exist_ok=True)
        rows, failures, skipped = [], [], []
        for name in ('Original', 'Retrain'):
            if name not in args.algorithms:
                continue
            from .initial_model_bridge import retrain_reference
            pair, reference_meta = references['Original'] if name == 'Original' else (
                references['Retrain'] if full_retrain else retrain_reference(references, mode))
            epoch = reference_meta['epoch']
            costs = {'extra_storage_MB': 0.0, 'unlearning_seconds': 'N/A',
                     'recovery_seconds': 'N/A', 'training_seconds': 'N/A',
                     'baseline_source': str(args.source_folder.resolve()),
                     'baseline_training_executed': False,
                     'hybrid_reference': False,
                     'retrain_mode': ('joint' if full_retrain else mode) if name == 'Retrain' else 'N/A',
                     'reference_scope': 'full_bilateral' if full_retrain else 'mode_matched',
                     'client_source_epoch': reference_meta.get('fixed_original_epoch', epoch) if name == 'Retrain' and mode == 'server_only' else epoch,
                     'server_source_epoch': reference_meta.get('fixed_original_epoch', epoch) if name == 'Retrain' and mode == 'client_only' else epoch}
            from .experiment_costs import estimate_loaded_baseline_cost
            baseline_rounds = (
                args.original_rounds if name == 'Original' else args.retrain_rounds
            )
            if baseline_rounds is None:
                baseline_rounds = args.baseline_metadata['settings']['rounds']
            costs.update(estimate_loaded_baseline_cost(
                name, mode, pair, training_loaders(), params, args, baseline_rounds
            ))
            rows += export_run(name, mode, distribution, [pair], [epoch], ['loaded_reference'],
                               params, args, data, manifest, attack, attack_info, folder, costs)
        write_summary(rows, folder/'summary.xlsx', comparison)
        for name in args.algorithms:
            if name in ('Original', 'Retrain'):
                continue
            print(f'\n===== seed={args.seed} / {distribution} / {mode} / {name} =====', flush=True)
            if name in ('FedEraser', 'FedRecovery') and history_error:
                entry = dict(algorithm=name, mode=mode, dataset=args.dataset,
                             model_family=getattr(args, 'model_family', 'resnet18'),
                             distribution=distribution, seed=args.seed,
                             status='SKIPPED_MISSING_HISTORY', error=history_error)
                skipped.append(entry); rows.append(entry)
                write_summary(rows, folder/'summary.xlsx', comparison)
                continue
            pairs = []
            try:
                pairs, epochs, stages, costs = algorithm_run(name, mode, history, initial, original,
                                                            training_loaders(), val, params, args, folder)
                rows += export_run(name, mode, distribution, pairs, epochs, stages, params, args,
                                   data, manifest, attack, attack_info, folder, costs)
            except (FloatingPointError, ValueError, RuntimeError) as exc:
                import traceback
                failure = dict(algorithm=name, mode=mode, dataset=args.dataset,
                               model_family=getattr(args, 'model_family', 'resnet18'),
                               distribution=distribution, seed=args.seed,
                               status='FAILED', error=str(exc))
                failures.append(failure); rows.append(failure)
                (folder/(name+'_error.txt')).write_text(traceback.format_exc(), encoding='utf-8')
                print(f'FAILED {name}: {exc}; continuing with next algorithm', flush=True)
            write_summary(rows, folder/'summary.xlsx', comparison)
            for pair in pairs:
                pair[0].cpu(); pair[1].cpu()
            del pairs
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        write_json(folder/('failed.json' if failures else 'completed.json'),
                   {'seed': args.seed, 'distribution': distribution, 'mode': mode,
                    'algorithms': args.algorithms, 'failures': failures, 'skipped': skipped})


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='replace')
    cli_args = sys.argv[1:]
    args = args_parser().parse_args(cli_args)
    output_was_explicit = any(
        token == '--output' or token.startswith('--output=') for token in cli_args
    )
    initial_root_was_explicit = any(
        token == '--initial-root' or token.startswith('--initial-root=') for token in cli_args
    )
    modes_were_explicit = any(
        token == '--modes' or token.startswith('--modes=') for token in cli_args
    )
    seed_was_explicit = any(
        token == '--seed' or token.startswith('--seed=') for token in cli_args
    )
    seeds_were_explicit = any(
        token == '--seeds' or token.startswith('--seeds=') for token in cli_args
    )
    dataset_was_explicit = any(
        token == '--dataset' or token.startswith('--dataset=') for token in cli_args
    )
    datasets_were_explicit = any(
        token == '--datasets' or token.startswith('--datasets=') for token in cli_args
    )
    # Direct execution follows the parser defaults: CIFAR-100 with ResNet-18,
    # seed 42, and client/server/joint unlearning modes.
    # The compact CIFAR-10 CNN profile remains available as an explicit option.
    if args.model_family == 'cnn':
        if not initial_root_was_explicit:
            args.initial_root = ROOT / 'initial_model2'
        if not output_was_explicit:
            args.output = DEFAULT_CNN_OUTPUT
        if not modes_were_explicit:
            args.modes = ['client_only', 'server_only', 'joint']
        if not seed_was_explicit and not seeds_were_explicit:
            args.seeds = [41, 42, 43]
        elif seed_was_explicit and not seeds_were_explicit:
            args.seeds = [args.seed]
        if not dataset_was_explicit and not datasets_were_explicit:
            args.dataset = 'cifar10'
            args.datasets = ['cifar10']
        requested_datasets = ([args.dataset] if dataset_was_explicit and not datasets_were_explicit
                              else list(args.datasets))
        if requested_datasets != ['cifar10']:
            raise ValueError('The compact CNN comparison supports only CIFAR-10')
    # Fixed SURE configuration for the comparison experiment. Ablation scripts
    # may still call make_params with their own gamma values.
    args.dual_r_gamma = 1.0
    if not 0.0 <= args.dual_r_gamma <= 2.0:
        raise ValueError('--dual-r-gamma must be in [0, 2]')
    if args.synthetic:
        args.output = args.output/'SYNTHETIC_SMOKE_ONLY'
    # Without a configuration signature, silently reusing older caches is unsafe.
    if args.resume:
        raise ValueError('Resume is disabled without configuration verification; use a fresh --output')
    seeds = args.seeds if args.seeds is not None else [args.seed]
    if len(seeds) != len(set(seeds)):
        raise ValueError('Seeds must be unique')
    datasets = [args.dataset] if dataset_was_explicit and not datasets_were_explicit else list(args.datasets)
    if len(datasets) != len(set(datasets)):
        raise ValueError('Datasets must be unique')
    jobs = []
    for dataset in datasets:
        for seed in seeds:
            seed_args = copy.copy(args)
            seed_args.dataset = dataset
            seed_args.seed = seed
            seed_args.output = args.output/str(seed)/dataset.upper()
            resolve_round_budget(seed_args)
            for distribution in args.distributions:
                try:
                    effective = distribution_args(seed_args, distribution)
                except FileNotFoundError as exc:
                    if not args.dry_run:
                        raise
                    print(f'Unavailable: {exc}', flush=True)
                    continue
                print(f'{dataset} / seed={seed} / {distribution}: source={effective.source_folder}, '
                      f'model_family={args.model_family}, architecture={effective.baseline_metadata.get("architecture")}, '
                      f'split={effective.split}, batch={effective.batch_size}, lr={effective.lr}, '
                      f'local_epochs={effective.local_epochs}, total_unlearning_budget={effective.total_rounds}; '
                      f'FedOSD={effective.fedosd_unlearn_rounds}+{effective.fedosd_recovery_rounds}; NO baseline training', flush=True)
                jobs.append((seed_args, distribution))
    if args.dry_run:
        return
    from .initial_model_bridge import preflight_group
    for seed_args, distribution in jobs:
        preflight_group(seed_args, distribution)
    try:
        for seed_args, distribution in jobs:
            run_group(seed_args, distribution)
    finally:
        consolidate_overall_summary(args.output, experiment_scope='client', seeds=args.seeds)


if __name__ == '__main__':
    main()
