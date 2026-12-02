"""Class-0 unlearning with saved Original models and fresh class Retrain baselines."""
import argparse
import copy
import gc
import json
import math
from pathlib import Path
from types import SimpleNamespace
import traceback
import time

import numpy as np
import torch

from . import initial_model as baseline
from . import initial_model_bridge as bridge
from . import run_algorithm_batch as batch
from .task_provenance import task_metadata


DEFAULT_OUTPUT = batch.ROOT / 'runs' / 'comparisons/class'
ALGORITHMS = ('Original', 'Retrain', 'Finetune', 'MoDe', 'NoT',
              'SalUn', 'FedOSD', 'FedCARE', 'FedMemPrune', 'SURE')


def class_fisher_state(params, original, args):
    """Estimate R by true class, independently of the physical client partition."""
    from . import SFL_Unlearn_base as ub
    if args.class_fisher_cache is None:
        with params.batch_stage_timer.exclude():
            batch.sync()
            started = time.perf_counter()
            ub.initialize_sure_online_state(params, {k: args.original_rounds for k in range(10)})
            state = ub.finalize_sure_online_state(params, *original, client_loaders=args.class_fisher_loaders)
            batch.sync()
            args.class_fisher_seconds = time.perf_counter() - started
        args.class_fisher_cache = copy.deepcopy(state)
    state = copy.deepcopy(args.class_fisher_cache)
    for side in ('client', 'server'):
        cache = state[side]['R_cache']
        target = cache.pop(0)
        target['R_state'] = {k: (v * args.class_forget_strength).clamp(0, 1)
                             for k, v in target['R_state'].items()}
        # -1 denotes no withdrawn physical client; only the target R uses this key.
        cache[-1] = target
        infos = state[side]['infos']
        infos[-1] = infos.pop(0)
        setattr(params, f'sure_temporal_{side}_R_cache', cache)
        setattr(params, f'sure_temporal_{side}_alpha_cache', {})
        setattr(params, f'sure_temporal_{side}_alpha_info', infos)
    state['protocol'] = {'grouping': 'class', 'target_class': 0,
                         'target_cache_key': -1, 'strength': args.class_forget_strength,
                         'importance_batch_size': 1,
                         'estimator': ('per_sample_empirical_fisher'
                                       if args.importance_method == 'fisher'
                                       else 'wanda_weight_activation_rms')}
    return state


def partition_class_data(manifest, labels, seed):
    retained = copy.deepcopy(manifest)
    by_class = [[] for _ in range(10)]
    for client in retained['clients']:
        for index in client['train']:
            by_class[int(labels[index])].append(index)
        client['train'] = [i for i in client['train'] if int(labels[i]) != 0]
        client['probe'] = [i for i in client['probe'] if int(labels[i]) != 0]
    if any(not ids for ids in by_class):
        raise ValueError('Class-level comparison requires training samples for every class')
    active = [i for i, c in enumerate(retained['clients']) if c['train']]
    if not active:
        raise ValueError('No retained training data')
    rng = np.random.RandomState(seed)
    probes = []
    for ids in by_class:
        probes.append(rng.choice(ids, max(1, int(len(ids)*.1)), replace=False).tolist())
    # Evaluation-only view for the shared exporter/MIA; never used for training.
    evaluation = copy.deepcopy(manifest)
    evaluation['clients'] = [{'train': by_class[0], 'probe': probes[0]},
                             {'train': sum(by_class[1:], []), 'probe': sum(probes[1:], [])}]
    evaluation.update(forget_class=0, forget_validation_scope='global_class_0',
                      forget_validation=[i for i in manifest['validation'] if int(labels[i]) == 0],
                      retain_validation=[i for i in manifest['validation'] if int(labels[i]) != 0],
                      forget_test=[i for i in manifest['performance_test'] if int(labels[i]) == 0],
                      retain_test=[i for i in manifest['performance_test'] if int(labels[i]) != 0])
    for key in ('forget_validation', 'retain_validation', 'forget_test', 'retain_test'):
        if not evaluation[key]:
            raise ValueError(f'Empty {key}')
    return retained, evaluation, by_class, active


def run_group(args, distribution, *, output_group=None):
    args = bridge.resolve_args(args, distribution)
    root = output_group if output_group is not None else args.output / str(args.seed) / args.dataset.upper()
    shared = root / 'shared_baselines' / distribution
    refs = bridge.load_references(args)
    train, data, labels, manifest = bridge.load_saved_data(args)
    retained, evaluation, by_class, active = partition_class_data(manifest, labels, args.seed)
    original, initial = refs['Original'][0], refs['Initialization'][0]
    shared.mkdir(parents=True)
    (shared / 'models').mkdir()
    batch.write_json(shared / 'source_config.json', args.baseline_metadata)
    batch.write_json(shared / 'retained_data_indices.json', retained)
    batch.write_json(shared / 'evaluation_indices.json', evaluation)
    batch.write_json(shared / 'protocol.json', {
        'target': 'global_class_0', 'source': str(args.source_folder.resolve()),
        'original_best_epoch': refs['Original'][1]['epoch'],
        'physical_retained_clients': active, 'settings': args.baseline_metadata['settings'],
        'retrain': 'fresh initialization; remove class 0 only; fixed Original endpoint in single-side modes',
        'class_forget_strength': args.class_forget_strength,
        'importance_method': args.importance_method,
        'fisher_mode': args.fisher_mode,
        'sure_parameters': {
            'dual_R_gamma': args.dual_r_gamma,
            'retain_R_beta': getattr(args, 'beta_r', 0.25),
            'forget_R_beta': getattr(args, 'beta_f', 0.99),
        },
        'mode_parameters': {
            'mode_lambda': 0.95,
        },
        'importance_grouping': 'true_class; per_sample',
        'selection': 'class-0 validation threshold then retained validation accuracy',
        'forget_threshold_percent': args.forget_threshold,
        'unlearning_round_budget': args.total_rounds,
        'metrics_before_after_scope': 'class 0 vs classes 1-9 on fixed test samples',
        'class_capable_algorithms': ['SalUn', 'FedOSD', 'FedCARE', 'FedMemPrune'],
        'cost_accounting': {
            'actual': 'logical communication bytes and analytical FLOPs for all executed rounds',
            'projected_40': 'one-off cost kept once; iterative per-round cost extended to 40 rounds',
            'excluded': ['validation', 'MIA', 'checkpoint I/O', 'Excel generation'],
            'server_roles': 'no communication is counted between aggregation server and split server',
            'original': 'loaded reference; communication and computation costs marked N/A',
            'retrain': 'fresh class-constrained training cost reconstructed from its training configuration',
        },
    })
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    val = batch.loader(data, manifest['validation'], args.eval_batch_size)
    for kind in ('forget', 'retain'):
        evaluation[kind+'_class_accuracy_before'] = batch.evaluate(
            original, batch.loader(data, evaluation[kind+'_test'], args.eval_batch_size), device)['accuracy']

    params = batch.make_params(args)
    params.cuda_state = device.type == 'cuda'
    params.class_unlearning = True
    params.data_distribution = distribution
    params.batch_data_distribution = distribution
    params.forget_client_idx = -1
    params.forget_class = 0
    params.mode_target_scope = 'class'
    params.mode_lambda = 0.95
    params.optimizer_momentum = args.optimizer_momentum
    params.optimizer_weight_decay = args.optimizer_weight_decay
    params.sure_fisher_importance_mode = args.fisher_mode
    params.sure_importance_method = args.importance_method
    # Fixed SURE configuration for the class-unlearning comparison.
    params.sure_use_dual_R = True
    params.sure_dual_R_gamma = args.dual_r_gamma
    params.not_retain_R_beta = getattr(args, 'beta_r', 0.25)
    params.not_forget_R_beta = getattr(args, 'beta_f', 0.99)
    params.class_forget_strength = args.class_forget_strength
    comparison = batch.register_comparison_config(args, params, distribution, manifest, shared)
    params.class_forget_loader = batch.loader(train, by_class[0], args.batch_size, True, args.seed)
    params.N_client = len(active)
    params.N_total_client = len(active)
    args.class_fisher_cache = None
    args.class_fisher_loaders = [batch.loader(data, ids, 1) for ids in by_class]
    attack, attack_info = None, {}
    if not args.skip_mia:
        try:
            attack, attack_info = batch.prepare_mia(original, data, labels, evaluation, args, params, device, shared)
        except ValueError as exc:
            if 'Insufficient class-matched MIA samples' not in str(exc):
                raise
            batch.write_json(shared / 'mia_unavailable.json', {'reason': str(exc)})

    retrains = {}
    if 'Retrain' in args.algorithms:
        options = SimpleNamespace(seed=args.seed, cpu=args.cpu, save_original_history=False)
        for mode in args.modes:
            start = initial if mode == 'joint' else (
                (initial[0], original[1]) if mode == 'client_only' else (original[0], initial[1]))
            metadata = dict(args.baseline_metadata, retrain_mode=mode, active_clients=active,
                            unlearning_target='class', forget_class=0,
                            forget_client_ids=[], forget_client_idx=-1,
                            fixed_original_epoch=refs['Original'][1]['epoch'],
                            retrain_protocol='class_constrained_training', **task_metadata('class'))
            pair, meta, seconds = baseline.train_baseline('Retrain_'+mode, start, train, retained,
                val, metadata, options, shared, device)
            batch.check_fixed([pair], original, mode, 'Retrain')
            retrains[mode] = (pair, meta, seconds)
    failures = []
    for mode in args.modes:
        folder = root / mode / distribution
        folder.mkdir(parents=True)
        rows = []
        for name in args.algorithms:
            pairs = []
            try:
                if name in ('Original', 'Retrain'):
                    pair, meta, seconds = ((*refs['Original'], 0.0) if name == 'Original' else retrains[mode])
                    pairs, epochs, stages = [pair], [meta['epoch']], ['loaded_reference']
                    costs = {'training_seconds': seconds, 'unlearning_seconds': 'N/A',
                             'recovery_seconds': 'N/A', 'extra_storage_MB': 0.0,
                             'hybrid_reference': False, 'unlearning_target': 'class_0'}
                    from .experiment_costs import estimate_loaded_baseline_cost
                    if name == 'Original':
                        cost_loaders = [
                            batch.loader(train, client['train'], args.batch_size,
                                         True, args.seed + index)
                            for index, client in enumerate(manifest['clients'])
                        ]
                        baseline_rounds = args.original_rounds
                    else:
                        cost_loaders = [
                            batch.loader(train, retained['clients'][index]['train'],
                                         args.batch_size, True, args.seed + index)
                            for index in active
                        ]
                        baseline_rounds = args.retrain_rounds
                    if baseline_rounds is None:
                        baseline_rounds = args.baseline_metadata['settings']['rounds']
                    costs.update(estimate_loaded_baseline_cost(
                        name, mode, pair, cost_loaders, params, args, baseline_rounds
                    ))
                else:
                    loaders = [batch.loader(train, retained['clients'][i]['train'], args.batch_size,
                                            True, args.seed+i) for i in active]
                    pairs, epochs, stages, costs = batch.algorithm_run(name, mode, None, initial,
                        original, loaders, val, params, args, folder)
                rows.extend(batch.export_run(name, mode, distribution, pairs, epochs, stages,
                    params, args, data, evaluation, attack, attack_info, folder, costs))
            except Exception as exc:
                failure = dict(algorithm=name, mode=mode, dataset=args.dataset,
                               distribution=distribution, seed=args.seed,
                               status='FAILED', error=str(exc))
                failures.append(failure)
                rows.append(failure)
                (folder / (name+'_error.txt')).write_text(traceback.format_exc(), encoding='utf-8')
                print(f'FAILED {name}/{mode}: {exc}', flush=True)
            batch.write_summary(rows, folder / 'summary.xlsx', comparison)
            for pair in pairs:
                for model in pair:
                    model.cpu()
            gc.collect()
        local_failures = [f for f in failures if f['mode'] == mode]
        batch.write_json(folder / ('failed.json' if local_failures else 'completed.json'),
                         {'failures': local_failures, 'algorithms': args.algorithms})
    batch.write_json(shared / ('failed.json' if failures else 'completed.json'), {'failures': failures})
    return failures


def main(argv=None):
    import sys
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='replace')
    parser = batch.args_parser()
    parser.description = __doc__
    parser.set_defaults(dataset='cifar10', datasets=['mnist', 'cifar10'], split=2,
                        seed=42, seeds=[41, 42, 43],
                        distributions=['dirichlet_0.5','dirichlet_0.1'],
                        modes=['client_only','server_only','joint'], algorithms=list(ALGORITHMS), output=DEFAULT_OUTPUT)
    parser.add_argument('--class-forget-strength', type=float, default=1.0,
                        help='SURE target R multiplier before clipping to [0,1]; 1 preserves mapped R')
    parser.add_argument('--fisher-mode', choices=['fisher2','fisher_parameter_magnitude2'],
                        default='fisher_parameter_magnitude2')
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(raw_argv)
    # This comparison uses one fixed SURE setting across every mode/distribution.
    args.dual_r_gamma = 1.0
    args.class_unlearning = True
    if any(d not in ('dirichlet_0.5','dirichlet_0.1') for d in args.distributions):
        parser.error('This entry supports Dirichlet 0.5/0.1 only')
    if set(args.algorithms) - set(ALGORITHMS):
        parser.error(f'Select supported class-unlearning algorithms: {ALGORITHMS}')
    if not math.isfinite(args.class_forget_strength) or args.class_forget_strength < 0:
        parser.error('class-forget-strength must be finite and nonnegative')
    if args.resume:
        parser.error('Use fresh output; resume is not supported')
    seeds = args.seeds or [args.seed]
    dataset_was_explicit = any(
        token == '--dataset' or token.startswith('--dataset=') for token in raw_argv
    )
    datasets_were_explicit = any(
        token == '--datasets' or token.startswith('--datasets=') for token in raw_argv
    )
    datasets = [args.dataset] if dataset_was_explicit and not datasets_were_explicit else list(args.datasets)
    for values in (datasets, seeds, args.distributions, args.modes, args.algorithms):
        if len(values) != len(set(values)):
            parser.error('Datasets, seeds, distributions, modes and algorithms must be unique')
    jobs = []
    for dataset in datasets:
        for seed in seeds:
            for distribution in args.distributions:
                job = copy.copy(args)
                job.dataset = dataset
                job.seed = seed
                batch.resolve_round_budget(job)
                effective = bridge.resolve_args(job, distribution)
                root = args.output / str(seed) / dataset.upper()
                for folder in [root/'shared_baselines'/distribution] + [root/m/distribution for m in args.modes]:
                    if folder.exists() and any(folder.iterdir()):
                        raise FileExistsError(f'Preserve existing results: {folder}')
                for name in ('Initialization', 'Original'):
                    if not (effective.source_folder/'models'/(name+'.pt')).is_file():
                        raise FileNotFoundError(f'Missing {name} in {effective.source_folder}')
                for name in ('completed.json', 'data_indices.json'):
                    if not (effective.source_folder/name).is_file():
                        raise FileNotFoundError(f'Missing {name} in {effective.source_folder}')
                print(f'{dataset}/{seed}/{distribution}: split={effective.split}, '
                      f'retrain rounds={effective.original_rounds}, lr={effective.lr}, '
                      f'batch={effective.batch_size}', flush=True)
                jobs.append((job, distribution))
    if args.dry_run:
        return
    failures = []
    try:
        for job, distribution in jobs:
            failures.extend(run_group(job, distribution))
    finally:
        batch.consolidate_overall_summary(args.output, experiment_scope='class_0', seeds=seeds)
    if failures:
        raise RuntimeError(f'{len(failures)} class-unlearning runs failed; inspect failed.json files')


if __name__ == '__main__':
    main()
