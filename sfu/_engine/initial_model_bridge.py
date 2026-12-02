"""Read-only bridge from initial_model artifacts to comparison/ablation runs."""
import copy
from collections.abc import Sequence
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, TensorDataset
from .paths import data_root

CONSTRAINED_DISTRIBUTIONS = ('mix_class', 'semi_iid', 'extreme_noniid')


class MissingTrainingHistory(RuntimeError):
    """A best checkpoint cannot substitute for the actual training trajectory."""


def retrain_reference(references, mode):
    """Return the independently trained reference, never a post-hoc splice."""
    if mode not in ('client_only', 'server_only', 'joint'):
        raise ValueError(f'Unknown retrain reference mode: {mode}')
    return references['Retrain' if mode == 'joint' else 'Retrain_' + mode]


def source_folder(args, distribution):
    return Path(args.initial_root) / str(args.seed) / args.dataset.upper() / distribution


def resolve_args(args, distribution):
    folder = source_folder(args, distribution)
    path = folder / 'config.json'
    if not path.exists():
        raise FileNotFoundError(f'Missing initial_model configuration: {path}; no training fallback')
    config = json.loads(path.read_text(encoding='utf-8'))
    for key, expected in (('seed', args.seed), ('dataset', args.dataset), ('distribution', distribution)):
        if config.get(key) != expected:
            raise ValueError(f'{path}: {key} mismatch: {config.get(key)!r} != {expected!r}')
    if bool(config.get('synthetic', False)) != bool(args.synthetic):
        raise ValueError('Synthetic/real baseline mismatch; synthetic models need --synthetic')
    requested_family = getattr(args, 'model_family', 'resnet18')
    saved_family = config.get('model_family', 'resnet18')
    if saved_family != requested_family:
        raise ValueError(
            f'{path}: model_family mismatch: saved={saved_family!r}, requested={requested_family!r}'
        )
    group = copy.copy(args)
    settings = config['settings']
    if (getattr(args, 'load_retrain_references', True)
            and not (getattr(args, 'class_unlearning', False) or getattr(args, 'split_sweep', False))
            and config.get('retrain_protocol') != 'independent_constrained_training'):
        raise ValueError(f'{folder}: missing independently trained single-side Retrain; regenerate baselines')
    group.split = int(settings['split'])
    if getattr(args, 'split_sweep', False):
        from .model_initiation import resolve_client_model_layers
        resolve_client_model_layers(args.dataset, settings['split'])
        group.split = resolve_client_model_layers(args.dataset, args.split)
    from .run_algorithm_batch import resolve_round_budget
    resolve_round_budget(group)
    group.original_rounds = group.retrain_rounds = int(settings['rounds'])
    group.local_epochs = int(config.get('local_epochs', 1))
    group.batch_size, group.lr = int(settings['batch_size']), float(settings['lr'])
    group.mode_degradation_lr = group.lr
    backend = config.get('backend_config', {})
    is_cifar = args.dataset in ('cifar10', 'cifar100')
    group.eval_batch_size = int(backend.get('test_batch_size', 256 if is_cifar else group.batch_size))
    group.optimizer_momentum = float(backend.get('momentum', .9))
    group.optimizer_weight_decay = float(backend.get('weight_decay', 5e-4 if is_cifar else 1e-4))
    group.baseline_metadata = config
    group.source_folder = folder
    return group


def reference_names(args):
    if getattr(args, 'class_unlearning', False) or not getattr(args, 'load_retrain_references', True):
        return ('Initialization', 'Original')
    if getattr(args, 'split_sweep', False):
        return ('Initialization', 'Original', 'Retrain')
    return ('Initialization', 'Original', 'Retrain', 'Retrain_client_only', 'Retrain_server_only')


def load_references(args):
    from .initial_model import load_initial_checkpoint
    folder = args.source_folder
    if not (folder / 'completed.json').exists():
        raise FileNotFoundError(f'Baseline group is incomplete: {folder}/completed.json is missing')
    result = {}
    for name in reference_names(args):
        path = folder / 'models' / (name + '.pt')
        pair, meta = load_initial_checkpoint(path)
        for key in ('seed', 'dataset', 'distribution', 'settings', 'architecture'):
            if meta.get(key) != args.baseline_metadata.get(key):
                raise ValueError(f'Checkpoint provenance mismatch: {path}: {key}')
        result[name] = (pair, meta)
        if name.startswith('Retrain'):
            if meta.get('epoch', 0) < 1 or meta.get('active_clients') != list(range(1, 10)):
                raise ValueError(f'{path}: invalid retained-only training provenance')
            if name != 'Retrain':
                mode = name[len('Retrain_'):]
                if meta.get('retrain_mode') != mode or meta.get('fixed_original_epoch') != result['Original'][1]['epoch']:
                    raise ValueError(f'{path}: invalid constrained Retrain provenance')
                side = 1 if mode == 'client_only' else 0
                frozen = pair[side].state_dict()
                original = result['Original'][0][side].state_dict()
                if frozen.keys() != original.keys() or any(not torch.equal(v, original[k]) for k, v in frozen.items()):
                    raise ValueError(f'{path}: frozen side differs from Original')
    if 'Retrain' not in result:
        if result['Original'][1]['epoch'] < 1:
            raise ValueError('Original must be a trained checkpoint')
        return result
    if result['Original'][1]['epoch'] < 1 or result['Retrain'][1]['epoch'] < 1:
        raise ValueError('Original/Retrain must be trained validation-selected checkpoints')
    if result['Retrain'][1].get('active_clients') != list(range(1, 10)):
        raise ValueError('Retrain must exclude client 0 and use clients 1-9')
    if getattr(args, 'split_sweep', False):
        result = {name: repartition_reference(value, args.split) for name, value in result.items()}
        args.baseline_metadata = copy.deepcopy(result['Original'][1])
    return result


def repartition_reference(reference, split):
    """Repartition the exact full network; never splice independently trained parts."""
    from .initial_model import build_pair
    pair, metadata = reference
    updated = copy.deepcopy(metadata)
    source_split = int(metadata['settings']['split'])
    updated['source_split'] = source_split
    updated['settings']['split'] = split
    if metadata['dataset'] in ('cifar10', 'cifar100'):
        # Server ModuleList indices are local: concatenate modules before slicing.
        client, server = copy.deepcopy(pair)
        blocks = list(client.blocks) + list(server.blocks)
        if len(blocks) != 8 or not 1 <= split <= 9:
            raise ValueError('Expected split ResNet18 with eight residual blocks')
        client.blocks = torch.nn.ModuleList(blocks[:split - 1])
        server.blocks = torch.nn.ModuleList(blocks[split - 1:])
        client.client_model_layers = server.client_model_layers = split
        result = (client, server)
    else:
        if pair[0].state_dict().keys() & pair[1].state_dict().keys():
            raise ValueError('Ambiguous MNIST state names')
        state = {**pair[0].state_dict(), **pair[1].state_dict()}
        with torch.random.fork_rng(devices=[]):
            result = build_pair(updated)
        for model in result:
            model.load_state_dict({k: state[k] for k in model.state_dict()}, strict=True)
    for model in (*pair, *result):
        model.cpu().eval()
    shape = (2, 1, 28, 28) if metadata['dataset'] == 'mnist' else (2, 3, 32, 32)
    inputs = torch.randn(shape, generator=torch.Generator().manual_seed(42))
    with torch.no_grad():
        expected = pair[1](pair[0](inputs))
        actual = result[1](result[0](inputs))
    if not torch.allclose(expected, actual, atol=1e-6, rtol=1e-5):
        raise ValueError(f'Repartition changed full-model predictions: split={split}')
    updated['repartition_verified'] = True
    return result, updated


def preflight_group(args, distribution):
    """Check required files and output safety before starting any expensive work."""
    group = resolve_args(args, distribution)
    required = [group.source_folder/'completed.json', group.source_folder/'data_indices.json']
    names = reference_names(group)
    required += [group.source_folder/'models'/(name+'.pt') for name in names]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError('Incomplete initial_model baseline (no training fallback): ' + ', '.join(missing))
    destinations = [group.output/'shared_baselines'/distribution]
    destinations += [group.output/mode/distribution for mode in group.modes]
    for folder in destinations:
        if folder.exists() and any(folder.iterdir()):
            raise FileExistsError(f'Preserve previous results: {folder}; choose a fresh --output')
    return group


def load_saved_data(args):
    """Load datasets and saved identities, never repartition training samples.

    CIFAR performance uses the complete official test set as initial_model did.
    Its MIA nonmembers come from that same never-trained set; attack fit/cal/eval
    identities remain disjoint. Performance/MIA set overlap is evaluation-only.
    """
    from .initial_model import image_backend
    from .run_algorithm_batch import load_data
    manifest = json.loads((args.source_folder / 'data_indices.json').read_text(encoding='utf-8'))
    if manifest.get('seed') != args.seed or manifest.get('distribution') != args.baseline_metadata['distribution']:
        raise ValueError('Saved data manifest does not match the requested seed/distribution')
    if args.dataset == 'mnist':
        train, labels = load_data(args)
        evaluation = train
        validation = sum((c['val'] for c in manifest['clients']), [])
    else:
        num_classes = 10 if args.dataset == 'cifar10' else 100
        api = image_backend(args.dataset)
        if args.synthetic:
            g = torch.Generator().manual_seed(args.seed)
            samples_per_class = 120 if args.dataset == 'cifar10' else 20
            test_samples_per_class = 10 if args.dataset == 'cifar10' else 2
            train_labels = np.tile(np.arange(num_classes), samples_per_class)
            test_labels = np.tile(np.arange(num_classes), test_samples_per_class)
            train = TensorDataset(torch.randn(len(train_labels), 3, 32, 32, generator=g),
                                  torch.tensor(train_labels, dtype=torch.long))
            eval_train = train
            test = TensorDataset(torch.randn(len(test_labels), 3, 32, 32, generator=g),
                                 torch.tensor(test_labels, dtype=torch.long))
        else:
            from torchvision.datasets import CIFAR10, CIFAR100
            dataset_class = CIFAR10 if args.dataset == 'cifar10' else CIFAR100
            augment, deterministic = api.build_transforms()
            root = data_root()
            train = dataset_class(str(root), train=True, transform=augment, download=False)
            eval_train = dataset_class(str(root), train=True, transform=deterministic, download=False)
            test = dataset_class(str(root), train=False, transform=deterministic, download=False)
            train_labels, test_labels = np.asarray(train.targets), np.asarray(test.targets)
        labels = np.concatenate((train_labels, test_labels))
        evaluation = ConcatDataset([eval_train, test])
        validation = list(manifest['validation'])
        # Translate official-test IDs to a distinct namespace for joint MIA pools.
        manifest['performance_test'] = [len(train) + i for i in manifest['performance_test']]
        manifest['mia_fit_nonmember'] = list(manifest['performance_test'])
        manifest['mia_eval_nonmember'] = []
        manifest['index_namespace'] = 'official_train_then_official_test_concatenated'
        manifest['mia_nonmember_scope'] = 'official_test; overlaps performance evaluation only; fit/cal/eval split by mia_core'
    clients = manifest['clients']
    if len(clients) != 10:
        raise ValueError('Exactly 10 saved clients are required')
    train_ids = sum((c['train'] for c in clients), [])
    if len(train_ids) != len(set(train_ids)) or not all(c['train'] for c in clients):
        raise ValueError('Duplicate training identities or empty client')
    if any(i < 0 or i >= len(train) for i in train_ids):
        raise ValueError('Training index out of range')
    heldout = validation + manifest['performance_test']
    if set(train_ids).intersection(heldout) or set(validation).intersection(manifest['performance_test']):
        raise ValueError('Training/validation/test leakage')
    if any(i < 0 or i >= len(evaluation) for i in heldout):
        raise ValueError('Evaluation index out of range')
    for client in clients:
        if not client['probe'] or not set(client['probe']).issubset(client['train']):
            raise ValueError('Invalid fixed training probe')
    manifest['validation'] = validation
    distribution = args.baseline_metadata['distribution']
    manifest.setdefault('distribution_semantics', distribution)
    target_labels = set(map(int, labels[clients[0]['train']]))
    if distribution in CONSTRAINED_DISTRIBUTIONS:
        retained_labels = set(map(int, labels[sum((c['train'] for c in clients[1:]), [])]))
        exclusive = sorted(target_labels - retained_labels)
        expected = 10 if args.dataset == 'cifar100' and distribution == 'extreme_noniid' else 1
        if len(exclusive) != expected:
            raise ValueError(f'{distribution}: expected {expected} exclusive client-0 classes, found {exclusive}')
        manifest['forget_class'] = exclusive[0]
        manifest['forget_classes'] = exclusive
        manifest['forget_validation'] = [i for i in validation if int(labels[i]) in exclusive]
        manifest['forget_validation_scope'] = 'exclusive_target_classes_in_global_validation'
    else:
        manifest['forget_class'] = -1
        manifest['forget_validation'] = clients[0].get('val', [i for i in validation if int(labels[i]) in target_labels])
        manifest['forget_validation_scope'] = ('client0_validation' if args.dataset == 'mnist'
                                                else 'global_validation_classes_present_on_client0')
    if not manifest['forget_validation']:
        raise ValueError('No validation samples for the forgetting target; cannot apply selection rule')
    return train, evaluation, labels, manifest


class _DiskHistory:
    def __init__(self, paths, metadata):
        self.paths, self.metadata = paths, metadata
        self.cached_epoch, self.cached_pair = None, None

    def read(self, epoch):
        from .initial_model import load_initial_checkpoint
        if epoch != self.cached_epoch:
            pair, meta = load_initial_checkpoint(self.paths[epoch])
            if meta.get('epoch') != epoch or any(meta.get(k) != self.metadata.get(k)
                    for k in ('seed', 'dataset', 'distribution', 'settings', 'architecture')):
                raise ValueError(f'Invalid history provenance: {self.paths[epoch]}')
            self.cached_epoch, self.cached_pair = epoch, pair
        return self.cached_pair


class HistoricalModels(Sequence):
    """List-like interface with at most one cached CPU checkpoint pair."""
    def __init__(self, store, side):
        self.store, self.side = store, side

    def __len__(self):
        return len(self.store.paths)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self))) ]
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        return copy.deepcopy(self.store.read(index)[self.side])


def load_training_history(args, original):
    """Optional genuine epoch checkpoints; missing history is not reconstructed."""
    from .initial_model import load_initial_checkpoint
    best_epoch = original[1]['epoch']
    paths = [args.source_folder / 'history' / f'epoch_{epoch:05d}.pt' for epoch in range(best_epoch + 1)]
    if not all(path.exists() for path in paths):
        raise MissingTrainingHistory(
            'FedEraser/FedRecovery require genuine Original history through its selected epoch. '
            'This baseline has no complete history/epoch_XXXXX.pt sequence. '
            'No retraining or synthetic-history fallback is allowed. '
            'For future baselines use sfu train --save-history.')
    index_path = args.source_folder / 'history' / 'index.json'
    index = json.loads(index_path.read_text(encoding='utf-8')) if index_path.exists() else None
    if index is not None:
        if not index.get('complete') or any(index.get(k) != args.baseline_metadata.get(k)
                                           for k in ('seed', 'dataset', 'distribution')):
            raise ValueError(f'Incomplete/mismatched training history index: {index_path}')
        rates = {int(row['epoch']): row['learning_rate'] for row in index['records'] if row['epoch'] > 0}
        if not all(i in rates for i in range(1, best_epoch+1)):
            raise ValueError('Missing historical learning rates')
        args.historical_learning_rates = [rates[i] for i in range(1, best_epoch+1)]
    store = _DiskHistory(paths, args.baseline_metadata)
    cs, ss = HistoricalModels(store, 0), HistoricalModels(store, 1)
    for model, reference in zip((cs[-1], ss[-1]), original[0]):
        if any(not torch.equal(v, reference.state_dict()[k]) for k, v in model.state_dict().items()):
            raise ValueError('Final historical checkpoint differs from selected Original')
    return cs, ss
