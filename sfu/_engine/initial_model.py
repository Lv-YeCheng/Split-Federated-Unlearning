"""Reusable Original/Retrain baselines; edit SETTINGS below, then run this file.

Selection uses validation accuracy (earliest tie), never test accuracy.
Full and independently trained constrained single-side Retrain are exported.
No MIA or unlearning is performed. Original history is saved by default for
history-dependent downstream algorithms; --no-save-original-history opts out.
"""
import argparse
import copy
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset

from .batch_mnist_protocol import DISTRIBUTIONS, partition
from .run_algorithm_batch import args_parser, evaluate, load_data, loader, make_params
from .paths import data_root


ROOT = Path(__file__).resolve().parent
SETTINGS = {
    'seed': 42,
    'datasets': ['cifar100'],
    'distributions': list(DISTRIBUTIONS),
    'output': ROOT / 'initial_model',
    'save_original_history': True,
    'mnist': {'rounds': 50, 'split': 1, 'batch_size': 32, 'lr': 0.005},
    'cifar10': {'rounds': 200, 'split': 2, 'batch_size': 128, 'lr': 0.05,
                'warmup_rounds': 0, 'minimum_lr': 0.001,
                'use_first_maxpool': True, 'single_local_update_per_epoch': False,
                'weight_decay': 5e-4, 'schedule': 'constant_then_cosine',
                'constant_fraction': 0.8},
    'cifar10_hard': {'rounds': 1000, 'lr': 0.005, 'minimum_lr': 0.0002,
                    'weight_decay': 1e-4, 'schedule': 'exponential',
                    'lr_decay': 0.999, 'warmup_rounds': 0},
    'cifar100': {'rounds': 200, 'split': 2, 'batch_size': 128, 'lr': 0.05,
                 'warmup_rounds': 0, 'minimum_lr': 0.001,
                 'use_first_maxpool': True, 'single_local_update_per_epoch': False,
                 'weight_decay': 5e-4, 'schedule': 'constant_then_cosine',
                 'constant_fraction': 0.8},
    'cifar100_hard': {'rounds': 1000, 'lr': 0.005, 'minimum_lr': 0.0002,
                      'weight_decay': 1e-4, 'schedule': 'exponential',
                      'lr_decay': 0.999, 'warmup_rounds': 0},
    'cifar10_cnn': {'rounds': 100, 'split': 2, 'batch_size': 128, 'lr': 0.05,
                    'warmup_rounds': 0, 'minimum_lr': 0.001,
                    'use_first_maxpool': False, 'single_local_update_per_epoch': False,
                    'weight_decay': 5e-4, 'schedule': 'constant_then_cosine',
                    'constant_fraction': 0.8, 'norm_type': 'groupnorm'},
    'cifar10_cnn_hard': {'rounds': 500, 'lr': 0.005, 'minimum_lr': 0.0002,
                         'weight_decay': 1e-4, 'schedule': 'exponential',
                         'lr_decay': 0.998, 'warmup_rounds': 0},
}


def backend():
    from . import cifar10_backend
    return cifar10_backend


def cifar100_backend():
    from . import cifar100_backend as module
    return module


def image_backend(dataset):
    if dataset == 'cifar10':
        return backend()
    if dataset == 'cifar100':
        return cifar100_backend()
    raise ValueError(f'No image backend for dataset: {dataset}')


def cifar_config(settings, seed, cpu=False, dataset='cifar10', total_clients=10):
    api = image_backend(dataset)
    config_class = api.CIFRA10NewConfig if dataset == 'cifar10' else api.CIFAR100NewConfig
    return config_class(
        data_root=str(data_root()), total_clients=total_clients,
        clients_per_round=total_clients,
        validation_size=5000, train_fraction=1.0, dirichlet_min_samples=64,
        client_model_layers=settings['split'], norm_type=settings.get('norm_type', 'groupnorm'),
        group_norm_groups=32, global_rounds=settings['rounds'], local_epochs=1,
        use_first_maxpool=settings.get('use_first_maxpool', False),
        local_batch_size=settings['batch_size'], test_batch_size=256,
        initial_lr=settings['lr'], minimum_lr=settings['minimum_lr'],
        momentum=0.9, weight_decay=settings.get('weight_decay', 5e-4),
        single_local_update_per_epoch=settings.get('single_local_update_per_epoch', False),
        lr_decay=settings.get('lr_decay', 0.999),
        recalibrate_batchnorm_after_fedavg=False, seed=seed, use_gpu=not cpu)


def learning_rate(epoch, settings, dataset):
    if dataset == 'mnist':
        return settings['lr']
    if settings.get('schedule') == 'exponential':
        return max(settings['minimum_lr'], settings['lr'] * settings['lr_decay'] ** (epoch - 1))
    if settings.get('schedule') == 'hybrid_update_cosine':
        hold = settings['switch_epoch']
        if epoch <= hold:
            return settings['lr']
        progress = min(1.0, (epoch - hold) / max(1, settings['rounds'] - hold))
        return settings['minimum_lr'] + (settings['tail_lr'] - settings['minimum_lr']) * (
            1 + math.cos(math.pi * progress)) / 2
    if settings.get('schedule') == 'constant_then_cosine':
        hold = int(settings['rounds'] * settings.get('constant_fraction', 0.8))
        if epoch <= hold:
            return settings['lr']
        progress = min(1.0, (epoch - hold) / max(1, settings['rounds'] - hold))
        return settings['minimum_lr'] + (settings['lr'] - settings['minimum_lr']) * (
            1 + math.cos(math.pi * progress)) / 2
    warmup = min(settings['warmup_rounds'], settings['rounds'])
    if epoch <= warmup:
        return settings['lr'] * epoch / max(warmup, 1)
    progress = (epoch - warmup) / max(1, settings['rounds'] - warmup)
    return settings['minimum_lr'] + (settings['lr'] - settings['minimum_lr']) * (
        1 + math.cos(math.pi * progress)) / 2


def write_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                               default=lambda x: x.item() if isinstance(x, np.generic) else str(x)),
                    encoding='utf-8')
    temp.replace(path)


def write_excel(path, sheets):
    temp = path.with_name(path.stem + '.tmp.xlsx')
    with pd.ExcelWriter(temp, engine='openpyxl') as writer:
        for name, rows in sheets.items():
            pd.DataFrame(rows).to_excel(writer, sheet_name=name, index=False)
    temp.replace(path)


def save_checkpoint(path, pair, metadata):
    from .checkpoints import plain_metadata, save_tensor_checkpoint
    # Copy tensors: never move/mutate the live training pair to serialize it.
    payload = {side: {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
               for side, model in zip(('client', 'server'), pair)}
    payload['metadata'] = plain_metadata(metadata)
    temp = path.with_suffix('.tmp')
    save_tensor_checkpoint(payload, temp)
    temp.replace(path)


def build_pair(metadata):
    if metadata['dataset'] == 'cifar10':
        config = cifar_config(metadata['settings'], metadata['seed'], cpu=True, dataset='cifar10')
        if metadata.get('model_family', 'resnet18') == 'cnn':
            return backend().build_split_cnn(config)
        return backend().build_split_resnet18(config)
    if metadata['dataset'] == 'cifar100':
        config = cifar_config(metadata['settings'], metadata['seed'], cpu=True, dataset='cifar100')
        return cifar100_backend().build_split_resnet18(config)
    from .model_initiation import model_init
    return tuple(model_init('mnist', side, metadata['settings']['split'])
                 for side in ('client', 'server'))


def load_initial_checkpoint(path, device='cpu'):
    """Load trusted checkpoints from this script with their correct architecture."""
    from .checkpoints import load_tensor_checkpoint
    from .names import normalize_checkpoint_names
    payload = load_tensor_checkpoint(path)
    metadata = normalize_checkpoint_names(payload['metadata'])
    # Deserialization must not consume the unlearning run's random stream.
    with torch.random.fork_rng(devices=[]):
        pair = build_pair(metadata)
    for side, model in zip(('client', 'server'), pair):
        model.load_state_dict(payload[side], strict=True)
        model.to(device).eval()
    return pair, metadata


def custom_cifar_partition(indices, labels, distribution, seed):
    from .data_preprocess import data_init_mix_class, data_init_semi_iid
    params = SimpleNamespace(data_name='cifar10', seed=seed, cuda_state=False,
                             N_client=10, N_total_client=10, forget_client_idx=0,
                             test_batch_size=128, local_batch_size=128)
    allocate = data_init_mix_class if distribution == 'mix_class' else data_init_semi_iid
    buckets, info = allocate(params, allocation_dataset=[(0, int(labels[i])) for i in indices])
    return [[int(indices[i]) for i in bucket] for bucket in buckets], info


def prepare_data(dataset, distribution, settings, options):
    seed = options.seed
    if dataset == 'mnist':
        args = SimpleNamespace(dataset=dataset, synthetic=options.synthetic, seed=seed)
        data, labels = load_data(args)
        manifest = partition(labels, distribution, seed, data_name='mnist')
        manifest['index_namespace'] = 'official_train_then_official_test_concatenated'
        val_ids = sum((c['val'] for c in manifest['clients']), [])
        return data, data, data, manifest, val_ids, manifest['performance_test']

    api = image_backend(dataset)
    total_clients = int(getattr(options, 'total_clients', 10))
    if total_clients < 2:
        raise ValueError('total_clients must be at least 2')
    config = cifar_config(settings, seed, options.cpu, dataset=dataset,
                          total_clients=total_clients)
    num_classes = 10 if dataset == 'cifar10' else 100
    if options.synthetic:
        g = torch.Generator().manual_seed(seed)
        base_samples_per_class = 120 if dataset == 'cifar10' else 20
        required_training_samples = total_clients * config.dirichlet_min_samples
        required_total_samples = required_training_samples + (200 if dataset == 'cifar10' else 500)
        samples_per_class = max(
            base_samples_per_class,
            int(math.ceil(required_total_samples / num_classes)),
        )
        labels = np.tile(np.arange(num_classes), samples_per_class)
        train = TensorDataset(torch.randn(len(labels), 3, 32, 32, generator=g),
                              torch.tensor(labels, dtype=torch.long))
        eval_train = train
        test_labels = np.tile(np.arange(num_classes), 10 if dataset == 'cifar10' else 2)
        test = TensorDataset(torch.randn(len(test_labels), 3, 32, 32, generator=g),
                             torch.tensor(test_labels, dtype=torch.long))
        val_size = 200 if dataset == 'cifar10' else 500
    else:
        from torchvision.datasets import CIFAR10, CIFAR100
        augment, deterministic = api.build_transforms()
        dataset_class = CIFAR10 if dataset == 'cifar10' else CIFAR100
        train = dataset_class(config.data_root, train=True, transform=augment, download=True)
        eval_train = dataset_class(config.data_root, train=True, transform=deterministic, download=False)
        test = dataset_class(config.data_root, train=False, transform=deterministic, download=True)
        labels = np.asarray(train.targets)
        val_size = config.validation_size
    train_ids, val_ids = api.stratified_train_validation_indices(labels, val_size, seed)
    info = {}
    if distribution == 'iid':
        buckets = api.partition_iid(train_ids, total_clients, seed)
    elif distribution == 'extreme_noniid':
        if dataset == 'cifar100':
            buckets, info = api.partition_extreme_ten_classes(
                train_ids, labels, total_clients, seed
            )
        else:
            buckets = api.partition_extreme_one_class(
                train_ids, labels, total_clients, seed
            )
    elif distribution in ('semi_iid', 'mix_class'):
        if dataset == 'cifar100':
            allocate = api.partition_mix_class if distribution == 'mix_class' else api.partition_semi_iid
            buckets, info = allocate(train_ids, labels, total_clients, seed)
        else:
            if total_clients != 10:
                raise ValueError(
                    f'{distribution} currently supports exactly 10 CIFAR-10 clients'
                )
            buckets, info = custom_cifar_partition(train_ids, labels, distribution, seed)
    else:
        buckets = api.partition_dirichlet(train_ids, labels, total_clients,
                    float(distribution.split('_')[1]), config.dirichlet_min_samples, seed)
    api.validate_partition(buckets, train_ids)
    rng = np.random.RandomState(seed)
    clients = []
    for bucket in buckets:
        probe = []
        for k in range(num_classes):
            ids = np.asarray([i for i in bucket if labels[i] == k], dtype=int)
            rng.shuffle(ids)
            probe.extend(ids[:max(1, int(math.ceil(len(ids)*0.1)))].tolist())
        clients.append({'train': list(map(int, bucket)), 'probe': probe})
    manifest = {'clients': clients, 'validation': list(map(int, val_ids)),
                'performance_test': list(range(len(test))), 'allocation_info': info,
                'index_namespace': 'train/probe/validation: official_train; performance_test: official_test',
                'distribution': distribution, 'seed': seed}
    return train, eval_train, test, manifest, list(val_ids), list(range(len(test)))


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def constrained_round(pair, loaders, active, settings, dataset, mode, device, lr):
    """Train only the reset side; retain gradients through the fixed server."""
    if mode not in ('client_only', 'server_only'):
        raise ValueError(f'Invalid constrained retrain mode: {mode}')
    side = 0 if mode == 'client_only' else 1
    accumulator = backend().StateAccumulator()
    total = sum(len(loaders[i].dataset) for i in active)
    weighted_loss = 0.0
    for client_id in active:
        local = copy.deepcopy(pair)
        for index, model in enumerate(local):
            model.to(device).train(index == side)
            model.requires_grad_(index == side)
        optimizer = torch.optim.SGD(local[side].parameters(), lr=lr, momentum=0.9,
                                    weight_decay=settings.get('weight_decay', 1e-4))
        epoch_update = dataset in ('cifar10', 'cifar100') and settings.get('single_local_update_per_epoch', False)
        optimizer.zero_grad(set_to_none=True)
        count, loss_sum = 0, 0.0
        for inputs, targets in loaders[client_id]:
            inputs, targets = inputs.to(device), targets.to(device)
            if not epoch_update:
                optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(local[1](local[0](inputs)), targets)
            n = targets.size(0)
            (loss * (n / len(loaders[client_id].dataset)) if epoch_update else loss).backward()
            if not epoch_update:
                optimizer.step()
            loss_sum += loss.item() * n
            count += n
        if epoch_update and count:
            optimizer.step()
        weight = len(loaders[client_id].dataset) / total
        accumulator.add(local[side].cpu().state_dict(), weight)
        weighted_loss += weight * loss_sum / max(count, 1)
        del optimizer, local
    updated = list(pair)
    updated[side] = accumulator.load_into(copy.deepcopy(pair[side]).cpu())
    return tuple(updated), weighted_loss


def train_baseline(name, initial, data, manifest, val_loader, metadata, options, folder, device):
    dataset, settings = metadata['dataset'], metadata['settings']
    api = backend() if dataset == 'mnist' else image_backend(dataset)
    api.set_seed(options.seed)
    pair = copy.deepcopy(initial)
    mode = metadata.get('retrain_mode', 'joint') if name != 'Original' else 'joint'
    if mode != 'joint':
        frozen = 1 if mode == 'client_only' else 0
        pair[frozen].eval().requires_grad_(False)
    total_clients = int(metadata.get('total_clients', len(manifest['clients'])))
    if len(manifest['clients']) != total_clients:
        raise ValueError('Manifest client count does not match metadata')
    forget_clients = set(map(int, metadata.get(
        'forget_client_ids', [metadata.get('forget_client_idx', 0)]
    )))
    default_active = (list(range(total_clients)) if name == 'Original' else
                      [i for i in range(total_clients) if i not in forget_clients])
    active = list(map(int, metadata.get('active_clients', default_active)))
    if not active or len(active) != len(set(active)):
        raise ValueError(f'{name}: active client list is empty or contains duplicates')
    if any(i < 0 or i >= total_clients for i in active):
        raise ValueError(f'{name}: active client index is out of range')
    if name != 'Original' and forget_clients.intersection(active):
        raise ValueError(f'{name}: forgotten clients must not participate in retraining')
    loaders = [loader(data, c['train'], settings['batch_size'], bool(c['train']), options.seed+i)
               for i, c in enumerate(manifest['clients'])]
    if dataset == 'mnist':
        args = args_parser().parse_args([])
        args.dataset, args.split, args.seed = dataset, settings['split'], options.seed
        args.original_rounds, args.local_epochs = settings['rounds'], 1
        args.lr, args.batch_size, args.cpu = settings['lr'], settings['batch_size'], options.cpu
        params = make_params(args)
        params.save_global_model_history = False
        from .SFL_base import _run_sfl_one_global_epoch
    else:
        config = cifar_config(settings, options.seed, options.cpu, dataset=dataset,
                              total_clients=total_clients)
    rows, best_score, best_meta, total_time = [], -math.inf, None, 0.0
    path = folder / 'models' / (name + '.pt')
    keep_history = name == 'Original' and getattr(options, 'save_original_history', SETTINGS['save_original_history'])
    history_index = {'format_version': 1, 'seed': options.seed, 'dataset': dataset,
                     'distribution': metadata['distribution'], 'complete': False,
                     'records': [{'epoch': 0, 'file': 'epoch_00000.pt', 'learning_rate': None}]}
    for epoch in range(1, settings['rounds']+1):
        lr = learning_rate(epoch, settings, dataset)
        if dataset in ('cifar10', 'cifar100') and settings.get('schedule') == 'hybrid_update_cosine':
            config.single_local_update_per_epoch = epoch <= settings['switch_epoch']
        sync(device)
        started = time.perf_counter()
        if mode != 'joint':
            pair, train_loss = constrained_round(pair, loaders, active, settings, dataset, mode, device, lr)
        elif dataset == 'mnist':
            result = _run_sfl_one_global_epoch(*pair, loaders, params, active,
                client_weights=[len(c['train']) for c in manifest['clients']],
                phase='original' if name == 'Original' else 'retrain', epoch=epoch)
            pair = result['global_client_model'], result['global_server_model']
            train_loss = result['avg_server_loss']
            del result
        else:
            client, server, train_loss = api.run_global_round(*pair, loaders, active, config, device, lr)
            pair = client, server
        sync(device)
        elapsed = time.perf_counter() - started
        total_time += elapsed
        metrics = evaluate(pair, val_loader, device)
        row = {'epoch': epoch, 'learning_rate': lr, 'train_loss': train_loss,
               'training_seconds': elapsed, 'cumulative_training_seconds': total_time,
               **{'validation_' + k: v for k, v in metrics.items()}}
        rows.append(row)
        if dataset in ('cifar10', 'cifar100'):
            row['local_update_mode'] = 'epoch' if config.single_local_update_per_epoch else 'batch'
            row['norm_type'] = config.norm_type
        if keep_history:
            save_checkpoint(folder / 'history' / f'epoch_{epoch:05d}.pt', pair,
                            dict(metadata, algorithm=name, epoch=epoch, active_clients=active,
                                 learning_rate=lr, local_epochs=1,
                                 client_sample_counts=[len(dl.dataset) for dl in loaders]))
            history_index['records'].append({'epoch': epoch, 'file': f'epoch_{epoch:05d}.pt',
                                             'learning_rate': lr})
            write_json(folder / 'history' / 'index.json', history_index)
        if metrics['accuracy'] > best_score:
            best_score = metrics['accuracy']
            best_meta = dict(metadata, algorithm=name, epoch=epoch,
                             validation_accuracy=best_score, active_clients=active,
                             selection='highest_validation_accuracy_earliest_tie')
            save_checkpoint(path, pair, best_meta)
        write_excel(folder / (name + '.xlsx'), {'epochs': rows})
        print(f'{dataset}/{metadata["distribution"]} {name} {epoch}/{settings["rounds"]}'
              f' val={metrics["accuracy"]:.2f}% best={best_score:.2f}%', flush=True)
    del pair
    if keep_history:
        history_index.update(complete=True, selected_original_epoch=best_meta['epoch'])
        write_json(folder / 'history' / 'index.json', history_index)
    return load_initial_checkpoint(path)[0], best_meta, total_time


def run_group(dataset, distribution, options):
    model_family = getattr(options, 'model_family', 'resnet18')
    settings_key = 'cifar10_cnn' if dataset == 'cifar10' and model_family == 'cnn' else dataset
    settings = dict(SETTINGS[settings_key])
    if dataset in ('cifar10', 'cifar100') and distribution in ('extreme_noniid', 'dirichlet_0.01'):
        hard_key = ('cifar10_cnn_hard' if dataset == 'cifar10' and model_family == 'cnn'
                    else dataset + '_hard')
        settings.update(SETTINGS[hard_key])
    settings.update(getattr(options, 'settings_override', {}))
    if dataset in ('cifar10', 'cifar100') and getattr(options, 'use_first_maxpool', False):
        settings['use_first_maxpool'] = True
    if options.rounds is not None:
        settings['rounds'] = options.rounds
    total_clients = int(getattr(options, 'total_clients', 10))
    forget_client_ids = list(map(int, getattr(options, 'forget_client_ids', [0])))
    if not forget_client_ids or len(forget_client_ids) != len(set(forget_client_ids)):
        raise ValueError('forget_client_ids must be a non-empty unique list')
    if any(i < 0 or i >= total_clients for i in forget_client_ids):
        raise ValueError('forget_client_ids contains an out-of-range client')
    folder = options.output / str(options.seed) / dataset.upper() / distribution
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f'Refusing to overwrite existing results: {folder}')
    (folder / 'models').mkdir(parents=True, exist_ok=True)
    metadata = {'format_version': 2, 'retrain_protocol': 'independent_constrained_training',
                'dataset': dataset, 'distribution': distribution,
                'settings': settings, 'seed': options.seed, 'synthetic': options.synthetic,
                'model_family': model_family,
                'local_epochs': 1, 'total_clients': total_clients,
                'forget_client_idx': forget_client_ids[0],
                'forget_client_ids': forget_client_ids,
                'retain_client_ids': [i for i in range(total_clients)
                                      if i not in set(forget_client_ids)],
                'architecture': (('CIFRA10-NEW.CNN.GroupNorm.32-64-128'
                                  if model_family == 'cnn'
                                  else 'CIFRA10-NEW.ResNet18.GroupNorm.no_maxpool')
                                 if dataset == 'cifar10'
                                 else ('CIFAR100-NEW.ResNet18.GroupNorm.no_maxpool'
                                       if dataset == 'cifar100' else 'model_initiation.mnist')),
                'historical_update_records_saved': False,
                'global_history_saved': bool(getattr(options, 'save_original_history', SETTINGS['save_original_history'])),
                'test_used_for_selection': False}
    if dataset in ('cifar10', 'cifar100'):
        if model_family != 'cnn' and settings.get('use_first_maxpool', False):
            prefix = 'CIFRA10-NEW' if dataset == 'cifar10' else 'CIFAR100-NEW'
            metadata['architecture'] = prefix + '.ResNet18.GroupNorm.with_maxpool'
        if settings.get('norm_type') == 'batchnorm':
            metadata['architecture'] = metadata['architecture'].replace('GroupNorm', 'BatchNorm')
        metadata['backend_config'] = asdict(cifar_config(
            settings, options.seed, options.cpu, dataset=dataset,
            total_clients=total_clients
        ))
        metadata['lr_schedule'] = settings.get('schedule', 'cosine')
        metadata['augmentation'] = (f'RandomCrop(32,padding=4), RandomHorizontalFlip, '
                                    f'{dataset.upper()} normalization')
    write_json(folder / 'config.json', metadata)
    train, eval_train, test, manifest, val_ids, test_ids = prepare_data(
        dataset, distribution, settings, options)
    write_json(folder / 'data_indices.json', manifest)
    counts = [{'client': i, 'train_samples': len(c['train']), 'probe_samples': len(c['probe'])}
              for i, c in enumerate(manifest['clients'])]
    batch = 256 if dataset in ('cifar10', 'cifar100') else settings['batch_size']
    val_loader, test_loader = loader(eval_train, val_ids, batch), loader(test, test_ids, batch)
    forget_set = set(forget_client_ids)
    probe_groups = (
        [c['probe'] for i, c in enumerate(manifest['clients']) if i in forget_set],
        [c['probe'] for i, c in enumerate(manifest['clients']) if i not in forget_set],
    )
    probes = [loader(eval_train, sum(group, []), batch) for group in probe_groups]
    device = torch.device('cuda' if torch.cuda.is_available() and not options.cpu else 'cpu')
    (backend() if dataset == 'mnist' else image_backend(dataset)).set_seed(options.seed)
    initial = build_pair(metadata)
    save_checkpoint(folder / 'models' / 'Initialization.pt', initial, dict(metadata, epoch=0))
    if metadata['global_history_saved']:
        (folder / 'history').mkdir(exist_ok=True)
        save_checkpoint(folder / 'history' / 'epoch_00000.pt', initial, dict(metadata, epoch=0))
    original, om, ot = train_baseline('Original', initial, train, manifest, val_loader,
                                     metadata, options, folder, device)
    rows = []
    combinations = [('Original', original, om['epoch'], om['epoch'], ot, False)]
    if not getattr(options, 'original_only', False):
        retrain, rm, rt = train_baseline('Retrain', initial, train, manifest, val_loader,
                                        dict(metadata, retrain_mode='joint'), options, folder, device)
        combinations.append(('Retrain', retrain, rm['epoch'], rm['epoch'], rt, False))
        for mode in ('client_only', 'server_only'):
            start = ((initial[0], original[1]) if mode == 'client_only'
                     else (original[0], initial[1]))
            name = 'Retrain_' + mode
            constrained, cm, ct = train_baseline(
                name, start, train, manifest, val_loader,
                dict(metadata, retrain_mode=mode, fixed_original_epoch=om['epoch'],
                     initialization_source='Initialization.pt'), options, folder, device)
            ce, se = ((cm['epoch'], om['epoch']) if mode == 'client_only'
                      else (om['epoch'], cm['epoch']))
            combinations.append((name, constrained, ce, se, ct, False))
    for name, pair, ce, se, seconds, hybrid in combinations:
        # Evaluate the assembled function; do not reuse its component metrics.
        val = evaluate(pair, val_loader, device)
        result = evaluate(pair, test_loader, device)
        forget, retain = [evaluate(pair, p, device) for p in probes]
        rows.append({'algorithm': name, 'hybrid_reference': hybrid,
                     'client_source_epoch': ce, 'server_source_epoch': se,
                     'validation_accuracy': val['accuracy'], 'validation_loss': val['loss'],
                     **result, 'forget_train_accuracy': forget['accuracy'],
                     'forget_train_loss': forget['loss'], 'forget_probe_count': forget['sample_count'],
                     'retain_train_accuracy': retain['accuracy'], 'retain_train_loss': retain['loss'],
                     'retain_probe_count': retain['sample_count'], 'training_seconds': seconds,
                     'timing_note': 'Independent training time for this baseline',
                     'retrain_mode': name.replace('Retrain_', '') if name.startswith('Retrain_')
                                     else ('joint' if name == 'Retrain' else 'N/A')})
    write_excel(folder / 'summary.xlsx', {'summary': rows, 'client_samples': counts,
        'protocol': [{'key': k, 'value': str(v)} for k, v in metadata.items()]})
    write_json(folder / 'completed.json', {'models': [x[0] for x in combinations]})


def main(argv=None, ordinary_cifar_only=False, default_model_family='resnet18',
         default_output=None, cifar_only=False):
    # Existing allocation helpers print Unicode symbols even on GBK consoles.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=SETTINGS['seed'])
    parser.add_argument('--seeds', nargs='+', type=int, help='Train a separate baseline group for each seed')
    distributions = ([d for d in DISTRIBUTIONS if d not in ('extreme_noniid', 'dirichlet_0.01')]
                     if ordinary_cifar_only else DISTRIBUTIONS)
    output = (default_output if default_output is not None else
              (ROOT / 'ls_initial_model' if ordinary_cifar_only else SETTINGS['output']))
    only_cifar = ordinary_cifar_only or cifar_only
    parser.add_argument('--datasets', nargs='+',
                        choices=('cifar10',) if only_cifar else ('mnist', 'cifar10', 'cifar100'),
                        default=['cifar10'] if only_cifar else SETTINGS['datasets'])
    parser.add_argument('--distributions', nargs='+', choices=distributions,
                        default=distributions if ordinary_cifar_only else SETTINGS['distributions'])
    parser.add_argument('--output', type=Path, default=output)
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--synthetic', action='store_true')
    history_flags = parser.add_mutually_exclusive_group()
    history_flags.add_argument('--save-original-history', dest='save_original_history', action='store_true',
                               help='Save global history for FedEraser/FedRecovery; can use many GB')
    history_flags.add_argument('--no-save-original-history', dest='save_original_history', action='store_false')
    parser.set_defaults(save_original_history=SETTINGS['save_original_history'])
    parser.add_argument('--rounds', type=int, help='Explicit override for quick checks; otherwise use SETTINGS')
    parser.add_argument('--dry-run', action='store_true')
    options = parser.parse_args(argv)
    options.model_family = default_model_family
    if options.rounds is not None and options.rounds < 1:
        parser.error('--rounds must be positive')
    if options.synthetic and options.output == output:
        options.output = output.with_name(output.name + '_smoke')
    if options.dry_run:
        print(json.dumps({'options': vars(options), 'settings': SETTINGS}, indent=2, default=str))
        return
    seeds = options.seeds if options.seeds is not None else [options.seed]
    if len(seeds) != len(set(seeds)):
        parser.error('Seeds must be unique')
    for dataset in options.datasets:
        for seed in seeds:
            seed_options = copy.copy(options)
            seed_options.seed = seed
            for distribution in options.distributions:
                run_group(dataset, distribution, seed_options)


if __name__ == '__main__':
    main()
