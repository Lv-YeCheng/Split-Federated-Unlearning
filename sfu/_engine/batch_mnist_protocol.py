"""Deterministic data and selection protocol for the requested MNIST batch."""
import numpy as np


DISTRIBUTIONS = ('iid', 'semi_iid', 'mix_class', 'extreme_noniid',
                 'dirichlet_0.5', 'dirichlet_0.1', 'dirichlet_0.01')
MODES = ('client_only', 'server_only', 'joint')
ALGORITHMS = ('Original', 'Retrain', 'Finetune', 'NoT', 'FedEraser',
              'FedRecovery', 'FedOSD', 'MoDe', 'SalUn', 'FedCARE',
              'FedMemPrune', 'SURE')


def partition(labels, distribution, seed=42, min_size=30, data_name='mnist'):
    """Allocate unique samples first, then split each client's classes 7/2/1."""
    labels = np.asarray(labels)
    if distribution not in DISTRIBUTIONS:
        raise ValueError(distribution)
    rng = np.random.RandomState(seed)
    allocation_info = {}
    for attempt in range(1000):
        if distribution in ('mix_class', 'semi_iid'):
            from types import SimpleNamespace
            from .data_preprocess import data_init_mix_class, data_init_semi_iid
            params = SimpleNamespace(data_name=data_name, seed=seed, cuda_state=False,
                                     N_client=10, N_total_client=10, forget_client_idx=0,
                                     test_batch_size=32, local_batch_size=32)
            allocate = data_init_mix_class if distribution == 'mix_class' else data_init_semi_iid
            clients, allocation_info = allocate(
                params, allocation_dataset=[(0, int(k)) for k in labels])
            if min(map(len, clients)) < min_size:
                raise ValueError(f'Existing {distribution} allocation has too few client samples')
            break
        clients = [[] for _ in range(10)]
        for k in range(10):
            ids = np.flatnonzero(labels == k)
            rng.shuffle(ids)
            if distribution == 'extreme_noniid':
                owners, chunks = [k], [ids]
            elif distribution == 'iid':
                # Rotate remainder recipients to balance total sizes as well as classes.
                owners = np.roll(np.arange(10), -(sum(map(len, clients)) % 10)).tolist()
                chunks = np.array_split(ids, 10)
            else:
                owners = list(range(10))
                probs = rng.dirichlet(np.full(10, float(distribution.split('_')[1])))
                counts = rng.multinomial(len(ids), probs)
                chunks = np.split(ids, np.cumsum(counts)[:-1])
            for owner, chunk in zip(owners, chunks):
                clients[owner].extend(chunk.tolist())
        if min(map(len, clients)) >= min_size:
            break
    else:
        raise ValueError('Cannot satisfy minimum client size; no silent IID fallback')
    result = {'distribution': distribution, 'seed': seed, 'allocation_info': allocation_info,
              'distribution_semantics': ('iid_class_balanced' if distribution == 'iid' else distribution),
              'allocation_attempt': attempt + 1, 'minimum_client_size': min_size,
              'clients': []}
    for ids in clients:
        entry = {key: [] for key in ('train', 'val', 'test', 'probe')}
        for k in range(10):
            group = np.array([i for i in ids if labels[i] == k], dtype=int)
            rng.shuffle(group)
            a, b = int(len(group)*0.7), int(len(group)*0.2)
            # Rare classes can have an empty validation split; never duplicate samples.
            entry['train'].extend(group[:a].tolist())
            entry['val'].extend(group[a:a+b].tolist())
            entry['test'].extend(group[a+b:].tolist())
            if a:
                entry['probe'].extend(group[:max(1, int(np.ceil(a*0.1)))].tolist())
        if not entry['train'] or not entry['val'] or not entry['test']:
            raise ValueError('Client has empty 7/2/1 split; increase minimum client size')
        result['clients'].append(entry)
    # Reserve disjoint parts of the test allocation BEFORE inspecting any model.
    test_ids = sum((c['test'] for c in result['clients']), [])
    pools = {key: [] for key in ('performance_test', 'mia_fit_nonmember', 'mia_eval_nonmember')}
    for k in range(10):
        ids = np.array([i for i in test_ids if labels[i] == k], dtype=int)
        rng.shuffle(ids)
        for key, chunk in zip(pools, np.array_split(ids, 3)):
            pools[key].extend(chunk.tolist())
    result.update(pools)
    return result


def matched_pairs(member_ids, nonmember_ids, labels, seed=42, cap=1000):
    rng = np.random.RandomState(seed)
    labels = np.asarray(labels)
    members, nonmembers = [], []
    for k in range(10):
        m = np.array([i for i in member_ids if labels[i] == k], dtype=int)
        n = np.array([i for i in nonmember_ids if labels[i] == k], dtype=int)
        rng.shuffle(m); rng.shuffle(n)
        size = min(len(m), len(n))
        members.extend(m[:size].tolist()); nonmembers.extend(n[:size].tolist())
    if len(members) > cap:
        choice = rng.choice(len(members), cap, replace=False)
        members = [members[i] for i in choice]
        nonmembers = [nonmembers[i] for i in choice]
    if not members:
        raise ValueError('No class-matched MIA pairs')
    return members, nonmembers


def select_checkpoints(rows, algorithm, distribution, threshold=5.0, class_unlearning=False):
    if not rows:
        raise ValueError('No checkpoints')
    candidates = list(range(len(rows)))
    # Do not select an untouched/random starting point as a completed unlearning result.
    if algorithm not in ('Original', 'Retrain'):
        candidates = [i for i in candidates if rows[i].get('eligible', True)]
    constrained = (class_unlearning or distribution in ('mix_class', 'semi_iid', 'extreme_noniid')) and algorithm not in ('Original', 'Retrain')
    accuracy_key = 'retain_val_accuracy' if class_unlearning and constrained else 'accuracy'
    eligible_candidates = list(candidates)
    if constrained:
        candidates = [i for i in candidates if rows[i]['forget_val_accuracy'] <= threshold]
    if not candidates:
        if constrained and eligible_candidates:
            fallback = min(
                eligible_candidates,
                key=lambda i: (
                    rows[i]['forget_val_accuracy'],
                    -rows[i][accuracy_key],
                    i,
                ),
            )
            return [('constraint_not_met', fallback, False)]
        return [('constraint_not_met', len(rows)-1, False)]
    best = max(candidates, key=lambda i: (rows[i][accuracy_key], -i))
    selected = [('validation_best', best, True)]
    if algorithm not in ('Original', 'Retrain') and not constrained:
        selected.append(('final', len(rows)-1, True))
    return selected
