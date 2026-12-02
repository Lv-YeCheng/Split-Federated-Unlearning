# data_preprocess.py
# -*- coding: utf-8 -*-
"""
Created on Thu Aug 27 09:39:07 2020

@author: user
"""
import torch
import random
from torch.utils.data import DataLoader, Dataset
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, TensorDataset
from torchvision import datasets, transforms
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, MinMaxScaler
from sklearn.compose import ColumnTransformer
from sklearn import preprocessing
from sklearn.model_selection import train_test_split

import torchvision.datasets.mnist as mnist_module
from .paths import data_root

# Use the configured mirror for MNIST downloads.
mnist_module.MNIST.resources = [
    ('https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz', 'f68b3c2dcbeaaa9fbdd348bbdeb94873'),
    ('https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz', 'd53e105ee54ea40749a09fcbcd1e9432'),
    ('https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz', '9fb629c4189551a2d022fa330f9573f3'),
    ('https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz', 'ec29112dd5afa0611ce80d1b7f02629c')
]

# Use the same mirror for FashionMNIST if available.
mnist_module.FashionMNIST.resources = [
    ('https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/train-images-idx3-ubyte.gz',
     '8d4fb7e6c68d591d4c3dfef9ec88bf0d'),
    ('https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/train-labels-idx1-ubyte.gz',
     '25c81989df5df7cebe510f9e37c1b643'),
    ('https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/t10k-images-idx3-ubyte.gz',
     'bef4ecab320f06d8554ea6380940ec79'),
    ('https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/t10k-labels-idx1-ubyte.gz',
     'bb300cfdad3c16e7a12a480ee83cd310')
]


# Seed workers created by the data loader.
def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def allocate_evenly(total_num, num_bins):
    """Split total_num items among num_bins bins as evenly as possible."""
    if num_bins <= 0:
        return []

    base = total_num // num_bins
    remainder = total_num % num_bins

    allocations = [base] * num_bins
    for i in range(remainder):
        allocations[i] += 1

    return allocations

def data_init_mix_class(FL_params, mode='sfl', forget_class=None, allocation_dataset=None):
    """Build a mix-class partition, then sample participating clients.
    ;; Allocate the forgotten class evenly across a pool scaled by the ratio
    of total to selected clients. Select exactly one holder to participate.
    Distribute other classes randomly; scale the 2-6 participating-client
    range by the same ratio for the full pool. Avoid empty clients.
    ;; The selected clients must cover all classes, with one selected client
    per class in the client count (10 clients for a 10-class dataset).
    forget_client_idx is the position in the selected list.
    ;; With allocation_dataset, return indices into that dataset and skip
    the global 70/20/10 split so the caller can split each client locally."""

    # Check dataset support.
    if FL_params.data_name not in ['mnist', 'cifar10']:
        raise ValueError(f"Dataset {FL_params.data_name} does not support mix-class partitioning")

    num_classes = 10

    g = torch.Generator()
    g.manual_seed(FL_params.seed)

    kwargs = {
        'num_workers': 0 if FL_params.cuda_state else 0,
        'pin_memory': True if FL_params.cuda_state else False,
        'worker_init_fn': seed_worker,
        'generator': g
    }

    # Load the source dataset.
    if allocation_dataset is None:
        trainset, testset = data_set(FL_params.data_name)
        combined_dataset = torch.utils.data.ConcatDataset([trainset, testset])
    else:
        combined_dataset = allocation_dataset
    total_size = len(combined_dataset)

    # Split the data 70/20/10.
    train_ratio = 0.7
    val_ratio = 0.2
    test_ratio = 0.1

    train_size = int(train_ratio * total_size)
    val_size = int(val_ratio * total_size)
    test_size = total_size - train_size - val_size
    if allocation_dataset is not None:
        train_size, val_size, test_size = total_size, 0, 0

    print(f"\nMix-class dataset split:")
    print(f"Total samples: {total_size}")
    print(f"Training: {train_size} (70%)")
    print(f"Validation: {val_size} (20%)")
    print(f"Test: {test_size} (10%)")

    # Randomly split the dataset.
    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
        combined_dataset,
        [train_size, val_size, test_size],
        generator=g
    )

    # Build validation and test loaders.
    val_loader = DataLoader(
        val_dataset,
        batch_size=FL_params.test_batch_size,
        shuffle=False,
        **kwargs
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=FL_params.test_batch_size,
        shuffle=False,
        **kwargs
    )

    # Partition settings.
    if forget_class is None:
        forget_class = FL_params.forget_client_idx % num_classes
    else:
        forget_class = forget_class % num_classes

    selected_clients_count = FL_params.N_client
    total_clients_count = FL_params.N_total_client
    forget_client_new_idx = FL_params.forget_client_idx

    if selected_clients_count > total_clients_count:
        raise ValueError("N_client cannot exceed N_total_client")

    if not (0 <= forget_client_new_idx < selected_clients_count):
        raise ValueError("forget_client_idx must be in [0, N_client)")

    # Require as many selected clients as classes.
    if selected_clients_count != num_classes:
        raise ValueError(
            f"This dataset has {num_classes} classes and requires N_client == {num_classes}, "
            f"but N_client is {selected_clients_count}"
        )

    rng = np.random.RandomState(FL_params.seed)

    # Scale the assignment rules to the full client pool.
    client_scale = total_clients_count / selected_clients_count
    min_total_clients_per_class = max(2, int(np.floor(2 * client_scale)))
    max_total_clients_per_class = min(total_clients_count, int(np.ceil(6 * client_scale)))

    if min_total_clients_per_class > max_total_clients_per_class:
        min_total_clients_per_class = max_total_clients_per_class

    # Scale the forgotten-class holder count from one selected client.
    forget_holder_count = max(1, int(total_clients_count / selected_clients_count))
    forget_holder_count = min(forget_holder_count, total_clients_count)

    # Leave enough non-target clients to select nine participants.
    if total_clients_count - forget_holder_count < selected_clients_count - 1:
        raise ValueError(
            f"Too few clients to satisfy the selection rule: forget_holder_count={forget_holder_count}, "
            f"remaining non-target clients={total_clients_count - forget_holder_count}, "
            f"required at least {selected_clients_count - 1}"
        )

    print(f"\n{'=' * 60}")
    print("Mix-class partition: allocate across the full pool, then select participants")
    print(f"{'=' * 60}")
    print(f"Forgotten class: {forget_class}")
    print(f"Forgotten client position in selected list: {forget_client_new_idx}")
    print(f"Total clients: {total_clients_count}")
    print(f"Selected clients: {selected_clients_count}")
    print(f"Classes: {num_classes}")
    print(f"Client scaling ratio (total/selected): {client_scale:.4f}")
    print(f"Clients holding the forgotten class: {forget_holder_count}")
    print(f"Scaled client count per other class: {min_total_clients_per_class} - {max_total_clients_per_class}")
    print(f"{'=' * 60}")

    # Partition helpers.
    def normalize_label(label):
        if isinstance(label, torch.Tensor):
            label = label.item()
        elif isinstance(label, np.ndarray):
            label = int(label)
        else:
            label = int(label)
        return label % num_classes

    def get_label_from_train_subset(subset_idx):
        _, label = train_dataset[subset_idx]
        return normalize_label(label)

    def rebuild_client_classes(indices):
        if len(indices) == 0:
            return set()
        return set(get_label_from_train_subset(idx) for idx in indices)

    # Collect training indices by class.
    label_indices = {i: [] for i in range(num_classes)}
    for idx in range(len(train_dataset)):
        _, label = train_dataset[idx]
        label = normalize_label(label)
        label_indices[label].append(idx)

    print(f"\nTraining samples before allocation:")
    total_samples = 0
    for class_label in range(num_classes):
        print(f"Class {class_label}: {len(label_indices[class_label])} samples")
        total_samples += len(label_indices[class_label])
    print(f"Total samples: {total_samples}")

    # Use all training data without downsampling.
    sampled_indices = {}
    for class_label in range(num_classes):
        sampled_indices[class_label] = label_indices[class_label].copy()
        rng.shuffle(sampled_indices[class_label])
        print(f"Class {class_label}: keeping all {len(sampled_indices[class_label])} samples")

    # Initialize the full client pool.
    all_client_indices_list = [[] for _ in range(total_clients_count)]
    all_client_classes_list = [set() for _ in range(total_clients_count)]

    # Select holders for the forgotten class.
    all_global_clients = list(range(total_clients_count))
    rng.shuffle(all_global_clients)
    forget_holder_clients = sorted(all_global_clients[:forget_holder_count])
    non_forget_only_clients = sorted(all_global_clients[forget_holder_count:])

    print(f"\nAssigning the forgotten class to {len(forget_holder_clients)} clients:")
    print(f"  {forget_holder_clients}")

    # Split the forgotten class evenly among its holders.
    forget_class_samples = sampled_indices[forget_class]
    actual_forget_holder_count = min(len(forget_class_samples), len(forget_holder_clients))
    forget_holder_clients = forget_holder_clients[:actual_forget_holder_count]
    non_forget_only_clients = [i for i in range(total_clients_count) if i not in forget_holder_clients]

    if len(forget_holder_clients) == 0:
        raise ValueError("No client can hold the forgotten class")

    if len(non_forget_only_clients) < selected_clients_count - 1:
        raise ValueError(
            f"Too few non-target clients to select {selected_clients_count - 1} participants"
        )

    forget_allocations = allocate_evenly(
        total_num=len(forget_class_samples),
        num_bins=len(forget_holder_clients)
    )

    start_idx = 0
    for i, client_idx in enumerate(forget_holder_clients):
        count = forget_allocations[i]
        end_idx = start_idx + count
        assigned = forget_class_samples[start_idx:end_idx]

        all_client_indices_list[client_idx].extend(assigned)
        all_client_classes_list[client_idx].add(forget_class)

        start_idx = end_idx

    print(f"\nEven allocation for forgotten class {forget_class}:")
    for i, client_idx in enumerate(forget_holder_clients):
        print(f"Client {client_idx}: {forget_allocations[i]} samples of the forgotten class")

    # Allocate the other nine classes.
    other_classes = [c for c in range(num_classes) if c != forget_class]

    # Assign each retained class a non-target anchor client.
    if len(non_forget_only_clients) < len(other_classes):
        raise ValueError(
            f"Too few non-target clients to assign distinct anchors to the nine retained classes. "
            f"non_forget_only_clients={len(non_forget_only_clients)}"
        )

    rng.shuffle(non_forget_only_clients)
    anchor_clients = {}
    for idx, class_label in enumerate(other_classes):
        anchor_clients[class_label] = non_forget_only_clients[idx]

    # Track class counts per client to balance assignment.
    client_category_count = {i: len(all_client_classes_list[i]) for i in range(total_clients_count)}

    for class_label in other_classes:
        class_samples = sampled_indices[class_label]
        if len(class_samples) == 0:
            continue

        anchor_client = anchor_clients[class_label]

        # Sample a client count within the scaled range.
        num_clients = rng.randint(
            min_total_clients_per_class,
            max_total_clients_per_class + 1
        )
        num_clients = min(num_clients, total_clients_count)

        available_clients = list(range(total_clients_count))
        available_clients.sort(key=lambda x: client_category_count[x])

        # Always include the anchor client.
        selected_clients = [anchor_client]
        for cid in available_clients:
            if cid == anchor_client:
                continue
            if len(selected_clients) >= num_clients:
                break
            selected_clients.append(cid)

        selected_clients = list(dict.fromkeys(selected_clients))
        num_clients = len(selected_clients)

        samples_per_client = len(class_samples) // num_clients
        remainder = len(class_samples) % num_clients

        start_idx = 0
        for i, client_idx in enumerate(selected_clients):
            end_idx = start_idx + samples_per_client
            if i < remainder:
                end_idx += 1

            assigned = class_samples[start_idx:end_idx]
            if len(assigned) > 0:
                all_client_indices_list[client_idx].extend(assigned)
                all_client_classes_list[client_idx].add(class_label)
                client_category_count[client_idx] = len(all_client_classes_list[client_idx])

            start_idx = end_idx

        print(
            f"Class {class_label}: assigned {len(class_samples)} samples to {num_clients} clients "
            f"(scaled range: {min_total_clients_per_class}-{max_total_clients_per_class}, "
            f"selected clients: {selected_clients}, anchor: {anchor_client})"
        )

    # Fill empty clients.
    empty_clients = [i for i in range(total_clients_count) if len(all_client_indices_list[i]) == 0]

    if empty_clients:
        print(f"\nWarning: found {len(empty_clients)} empty clients: {empty_clients}")
        print("Moving samples from nonempty clients...")

        for empty_client in empty_clients:
            moved = False

            donor_candidates = sorted(
                [i for i in range(total_clients_count) if len(all_client_indices_list[i]) > 1],
                key=lambda x: len(all_client_indices_list[x]),
                reverse=True
            )

            for donor in donor_candidates:
                donor_samples = all_client_indices_list[donor]

                movable = []
                for idx in donor_samples:
                    label = get_label_from_train_subset(idx)

                    # Clients outside the holder pool may not receive forgotten-class samples.
                    if empty_client not in forget_holder_clients and label == forget_class:
                        continue

                    movable.append(idx)

                if len(movable) == 0:
                    continue

                move_count = min(100, max(1, len(movable) // 10))
                chosen_pos = rng.choice(len(movable), size=move_count, replace=False)
                taken = [movable[p] for p in chosen_pos]
                taken_set = set(taken)

                all_client_indices_list[donor] = [
                    idx for idx in all_client_indices_list[donor] if idx not in taken_set
                ]
                all_client_indices_list[empty_client].extend(taken)

                all_client_classes_list[donor] = rebuild_client_classes(all_client_indices_list[donor])
                all_client_classes_list[empty_client] = rebuild_client_classes(all_client_indices_list[empty_client])

                print(f"From client {donor} to empty client {empty_client}: moved {len(taken)} samples")
                moved = True
                break

            if not moved:
                raise ValueError(f"Could not assign samples to global client {empty_client}")

    empty_clients = [i for i in range(total_clients_count) if len(all_client_indices_list[i]) == 0]
    if empty_clients:
        raise ValueError(f"Clients still empty: {empty_clients}")
    else:
        print(f"All {total_clients_count} clients have data")

    # Build datasets for the full client pool.
    all_client_datasets = []
    for client_idx in range(total_clients_count):
        indices = all_client_indices_list[client_idx]
        rng.shuffle(indices)

        client_dataset = torch.utils.data.Subset(train_dataset, indices)
        all_client_datasets.append(client_dataset)

        classes = sorted(list(all_client_classes_list[client_idx]))
        print(f"Created global client {client_idx}: {len(indices)} samples, classes {classes}")

    print(f"\nCreated {len(all_client_datasets)} global clients")

    # Select the participating clients from the full pool.
    all_client_class_sets = [set(classes) for classes in all_client_classes_list]
    non_forget_class_set = set(other_classes)

    def covers_all_non_forget_classes(selected_global_ids):
        union_classes = set()
        for gid in selected_global_ids:
            union_classes.update(all_client_class_sets[gid])
        return non_forget_class_set.issubset(union_classes)

    # Choose exactly one holder as the forgotten client.
    forget_client_global_idx = int(rng.choice(forget_holder_clients))

    # Choose nine non-target clients covering the remaining classes.
    selected_non_forget_globals = None

    max_trials = 3000
    for _ in range(max_trials):
        sampled_others = rng.choice(
            non_forget_only_clients,
            size=selected_clients_count - 1,
            replace=False
        ).tolist()

        if covers_all_non_forget_classes(sampled_others):
            selected_non_forget_globals = sampled_others
            break

    # Fall back to greedy selection if random sampling fails.
    if selected_non_forget_globals is None:
        print("Warning: random selection did not cover all retained classes; using greedy selection")

        selected_set = set()
        covered = set()
        available = non_forget_only_clients.copy()

        while covered != non_forget_class_set:
            best_client = None
            best_gain = -1
            best_total_cover = -1

            missing = non_forget_class_set - covered

            for cid in available:
                gain_set = all_client_class_sets[cid] & missing
                gain = len(gain_set)
                total_cover = len(all_client_class_sets[cid] & non_forget_class_set)

                if gain > best_gain or (gain == best_gain and total_cover > best_total_cover):
                    best_client = cid
                    best_gain = gain
                    best_total_cover = total_cover

            if best_client is None or best_gain <= 0:
                raise ValueError("No selection of non-target clients covers all retained classes")

            selected_set.add(best_client)
            covered.update(all_client_class_sets[best_client] & non_forget_class_set)
            available.remove(best_client)

            if len(selected_set) > selected_clients_count - 1:
                break

        rng.shuffle(available)
        for cid in available:
            if len(selected_set) >= selected_clients_count - 1:
                break
            selected_set.add(cid)

        if len(selected_set) != selected_clients_count - 1:
            raise ValueError("Too few non-target clients after fallback selection")

        selected_non_forget_globals = list(selected_set)

        if not covers_all_non_forget_classes(selected_non_forget_globals):
            raise ValueError("The selected non-target clients do not cover all retained classes")

    # Assemble the final list of global client IDs.
    selected_global_indices = selected_non_forget_globals.copy()
    rng.shuffle(selected_global_indices)
    selected_global_indices.insert(forget_client_new_idx, forget_client_global_idx)

    print(f"\nSelected global client IDs: {selected_global_indices}")
    print(f"Forgotten client global ID: {forget_client_global_idx}")
    print(f"Forgotten client position in selected list: {forget_client_new_idx}")

    if allocation_dataset is not None:
        return (
            [[int(train_dataset.indices[i]) for i in all_client_indices_list[gid]]
             for gid in selected_global_indices],
            {'source': 'data_preprocess.data_init_mix_class',
             'selected_global_indices': selected_global_indices,
             'forget_class': int(forget_class),
             'forget_client_idx': int(forget_client_new_idx)},
        )

    # Build datasets for the selected clients.
    client_loaders = []
    selected_client_datasets = []
    selected_client_class_mapping = {}
    selected_client_class_details = {}
    selected_client_classes_list = []

    for new_idx, global_idx in enumerate(selected_global_indices):
        dataset = all_client_datasets[global_idx]
        selected_client_datasets.append(dataset)

        if len(dataset) == 0:
            raise ValueError(f"Selected client {new_idx} (global ID {global_idx}) has no samples")

        client_loader = DataLoader(
            dataset,
            FL_params.local_batch_size,
            shuffle=True,
            **kwargs
        )
        client_loaders.append(client_loader)

        client_classes = sorted(list(all_client_classes_list[global_idx]))
        selected_client_class_details[new_idx] = client_classes
        selected_client_classes_list.append(set(client_classes))

        if new_idx == forget_client_new_idx:
            selected_client_class_mapping[new_idx] = forget_class
            print(f"Selected client {new_idx} (global ID {global_idx}): forgotten client, classes {client_classes}")
        else:
            selected_client_class_mapping[new_idx] = -1
            print(f"Selected client {new_idx} (global ID {global_idx}): mix-class client, classes {client_classes}")

    # Validate the final participants.
    print(f"\n{'=' * 60}")
    print("Checking the selected client partition")
    print(f"{'=' * 60}")

    class_assigned_to = {i: [] for i in range(num_classes)}
    forget_holder_count_in_selected = 0

    for client_idx, classes in enumerate(selected_client_classes_list):
        for class_label in classes:
            class_assigned_to[class_label].append(client_idx)

        if forget_class in classes:
            forget_holder_count_in_selected += 1

    # Verify that exactly one client holds the forgotten class.
    if forget_holder_count_in_selected != 1:
        raise ValueError(f"Expected one selected forgotten-class holder, got {forget_holder_count_in_selected}")
    else:
        print("Exactly one selected client holds the forgotten class")

    # Verify that the selected clients cover all classes.
    missing_classes = []
    for class_label in range(num_classes):
        if len(class_assigned_to[class_label]) == 0:
            missing_classes.append(class_label)
        else:
            print(f"Class {class_label}: clients {class_assigned_to[class_label]}")

    if missing_classes:
        raise ValueError(f"The selected clients are missing classes: {missing_classes}")
    else:
        print(f"The selected clients cover all {num_classes} classes")

    # Verify that no selected client is empty.
    empty_clients = [i for i in range(selected_clients_count) if len(selected_client_datasets[i]) == 0]
    if empty_clients:
        raise ValueError(f"Cannot train with empty clients: {empty_clients}")
    else:
        print(f"All {selected_clients_count} selected clients have data")

    # Report partition statistics.
    print(f"\n{'=' * 60}")
    print("Final client partition statistics")
    print(f"{'=' * 60}")
    print(f"Total clients: {total_clients_count}")
    print(f"Selected clients: {len(selected_client_datasets)}")
    print(
        f"Forgotten client (selected ID {forget_client_new_idx}, global ID {forget_client_global_idx}):"
        f"{len(selected_client_datasets[forget_client_new_idx])} samples, "
        f"classes {selected_client_class_details[forget_client_new_idx]}"
    )

    total_other_samples = 0
    for i in range(len(selected_client_datasets)):
        if i != forget_client_new_idx:
            samples = len(selected_client_datasets[i])
            total_other_samples += samples
            print(
                f"Client {i} (global ID {selected_global_indices[i]}):"
                f"{samples} samples, classes {selected_client_class_details[i]}"
            )

    print(f"Samples on the other clients: {total_other_samples}")
    print(f"Total training samples on selected clients: {sum(len(ds) for ds in selected_client_datasets)}")
    print(f"{'=' * 60}\n")

    if mode == 'sfl':
        dataset_info = {
            'input_shape': get_input_shape(FL_params.data_name),
            'num_classes': get_num_classes(FL_params.data_name),
            'dataset_sizes': [len(ds) for ds in selected_client_datasets],
            'client_class_mapping': selected_client_class_mapping,
            'client_class_details': selected_client_class_details,
            'forget_class': forget_class,
            'is_mix_class': True,
            'train_size': len(train_dataset),
            'val_size': len(val_dataset),
            'test_size': len(test_dataset),

            # Preserve the selected-list index for legacy callers.
            'selected_indices': list(range(selected_clients_count)),

            # Global client ID.
            'selected_global_indices': selected_global_indices,
            'forget_client_new_idx': forget_client_new_idx,
            'forget_client_global_idx': forget_client_global_idx,

            # Forgotten-class holder metadata.
            'forget_holder_clients': forget_holder_clients,
            'forget_holder_count': len(forget_holder_clients),

            # No downsampling.
            'reduction_ratio': 1.0,
            'selection_ratio': selected_clients_count / total_clients_count,

            # Record the mix-class spread across the full client pool.
            'min_total_clients_per_class': min_total_clients_per_class,
            'max_total_clients_per_class': max_total_clients_per_class,
            'client_scale': client_scale
        }
        return client_loaders, val_loader, test_loader, dataset_info
    else:
        return client_loaders, val_loader, test_loader




def data_init_semi_iid(FL_params, mode='sfl', forget_class=None, allocation_dataset=None):
    """Build a semi-IID partition with controlled class coverage.
    ;; Allocate across the full client pool. Full-class clients hold all ten
    classes; other clients hold the nine retained classes. The default
    full-class pool size is N_total_client / N_client. Select one full-class
    client to forget and fill the rest from the retained-only pool."""

    # Check dataset support.
    if FL_params.data_name not in ['mnist', 'cifar10']:
        raise ValueError(f"Dataset {FL_params.data_name} does not support semi-IID partitioning")

    num_classes = 10

    g = torch.Generator()
    g.manual_seed(FL_params.seed)

    kwargs = {
        'num_workers': 0 if FL_params.cuda_state else 0,
        'pin_memory': True if FL_params.cuda_state else False,
        'worker_init_fn': seed_worker,
        'generator': g
    }

    # Allocation-only callers split each client afterward, without loading images.
    if allocation_dataset is None:
        trainset, testset = data_set(FL_params.data_name)
        combined_dataset = torch.utils.data.ConcatDataset([trainset, testset])
    else:
        combined_dataset = allocation_dataset
    total_size = len(combined_dataset)

    # Split the data 70/20/10.
    train_ratio = 0.7
    val_ratio = 0.2
    test_ratio = 0.1

    train_size = int(train_ratio * total_size)
    val_size = int(val_ratio * total_size)
    test_size = total_size - train_size - val_size

    if allocation_dataset is not None:
        train_size, val_size, test_size = total_size, 0, 0

    print(f"\nSemi-IID dataset split:")
    print(f"Total samples: {total_size}")
    print(f"Training: {train_size} (70%)")
    print(f"Validation: {val_size} (20%)")
    print(f"Test: {test_size} (10%)")

    # Randomly split the dataset.
    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
        combined_dataset,
        [train_size, val_size, test_size],
        generator=g
    )

    # Build validation and test loaders.
    val_loader = DataLoader(
        val_dataset,
        batch_size=FL_params.test_batch_size,
        shuffle=False,
        **kwargs
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=FL_params.test_batch_size,
        shuffle=False,
        **kwargs
    )

    # Partition settings.
    if forget_class is None:
        forget_class = FL_params.forget_client_idx % num_classes
    else:
        forget_class = forget_class % num_classes

    forget_client_new_idx = FL_params.forget_client_idx
    selected_clients_count = FL_params.N_client
    total_clients_count = FL_params.N_total_client

    if selected_clients_count > total_clients_count:
        raise ValueError("N_client cannot exceed N_total_client")

    if not (0 <= forget_client_new_idx < selected_clients_count):
        raise ValueError("forget_client_idx must be in [0, N_client)")

    if selected_clients_count != num_classes:
        raise ValueError(
            f"This dataset has {num_classes} classes and requires N_client == {num_classes}, "
            f"but N_client is {selected_clients_count}"
        )

    rng = np.random.RandomState(FL_params.seed)

    print(f"\n{'=' * 60}")
    print("Semi-IID partition: some clients have ten classes; the rest have nine")
    print(f"{'=' * 60}")
    print(f"Forgotten class: {forget_class}")
    print(f"Forgotten client position in selected list: {forget_client_new_idx}")
    print(f"Total clients: {total_clients_count}")
    print(f"Selected clients: {selected_clients_count}")
    print(f"Classes: {num_classes}")
    print(f"{'=' * 60}")

    # Partition helpers.
    def normalize_label(label):
        if isinstance(label, torch.Tensor):
            label = label.item()
        elif isinstance(label, np.ndarray):
            label = int(label)
        else:
            label = int(label)
        return label % num_classes

    def get_label_from_train_subset(subset_idx):
        _, label = train_dataset[subset_idx]
        return normalize_label(label)

    def rebuild_client_class_counts(indices):
        class_count = {}
        for idx in indices:
            label = get_label_from_train_subset(idx)
            class_count[label] = class_count.get(label, 0) + 1
        return class_count

    def get_client_class_set(class_count_dict):
        return set(class_count_dict.keys())

    def allocate_with_minimum(total_num, num_bins, rng_obj, min_per_bin=0):
        """Assign at least min_per_bin items to each bin, then distribute the remainder by Dirichlet weights."""
        if num_bins <= 0:
            return []

        required = num_bins * min_per_bin
        if total_num < required:
            raise ValueError(
                f"Cannot assign {min_per_bin} items to every bin: total_num={total_num}, num_bins={num_bins}"
            )

        allocations = np.full(num_bins, min_per_bin, dtype=int)
        remaining = total_num - required

        if remaining == 0:
            return allocations.tolist()

        weights = rng_obj.dirichlet(np.ones(num_bins))
        extra = np.floor(weights * remaining).astype(int)
        diff = remaining - int(extra.sum())

        if diff > 0:
            order = np.argsort(-weights)
            for i in range(diff):
                extra[order[i % num_bins]] += 1
        elif diff < 0:
            order = np.argsort(extra)[::-1]
            to_remove = -diff
            ptr = 0
            while to_remove > 0 and ptr < len(order):
                bid = order[ptr]
                if extra[bid] > 0:
                    extra[bid] -= 1
                    to_remove -= 1
                else:
                    ptr += 1

        allocations += extra
        return allocations.tolist()

    # Collect training indices by class.
    label_indices = {i: [] for i in range(num_classes)}
    for idx in range(len(train_dataset)):
        _, label = train_dataset[idx]
        label = normalize_label(label)
        label_indices[label].append(idx)

    print(f"\nTraining samples before allocation:")
    total_samples = 0
    for class_label in range(num_classes):
        print(f"Class {class_label}: {len(label_indices[class_label])} samples")
        total_samples += len(label_indices[class_label])
    print(f"Total samples: {total_samples}")

    # Use all training data.
    sampled_indices = {}
    for class_label in range(num_classes):
        sampled_indices[class_label] = label_indices[class_label].copy()
        rng.shuffle(sampled_indices[class_label])
        print(f"Class {class_label}: keeping all {len(sampled_indices[class_label])} samples")

    # Initialize the full client pool.
    all_client_indices_list = [[] for _ in range(total_clients_count)]
    all_client_class_counts = [{} for _ in range(total_clients_count)]

    # Build full-class and retained-only client pools.
    full_class_client_count = max(1, int(total_clients_count / selected_clients_count))
    full_class_client_count = min(full_class_client_count, total_clients_count)

    if total_clients_count - full_class_client_count < selected_clients_count - 1:
        raise ValueError(
            f"Too few clients for the selection rule: full_class_client_count={full_class_client_count}, "
            f"remaining non-target clients={total_clients_count - full_class_client_count}, "
            f"required at least {selected_clients_count - 1}"
        )

    all_global_clients = list(range(total_clients_count))
    rng.shuffle(all_global_clients)
    full_class_clients = sorted(all_global_clients[:full_class_client_count])
    non_forget_only_clients = sorted(all_global_clients[full_class_client_count:])
    other_classes = [c for c in range(num_classes) if c != forget_class]

    print(f"\nFull-class clients ({len(full_class_clients)}, including the forgotten class):")
    print(f"  {full_class_clients}")
    print(f"Retained-only clients (excluding the forgotten class): {len(non_forget_only_clients)}")

    # Check that each required client can receive a sample from each assigned class.
    if len(sampled_indices[forget_class]) < len(full_class_clients):
        raise ValueError(
            f"Too few forgotten-class examples to give one to every full-class client:"
            f"{len(sampled_indices[forget_class])} < {len(full_class_clients)}"
        )

    for class_label in other_classes:
        if len(sampled_indices[class_label]) < total_clients_count:
            raise ValueError(
                f"Too few examples of class {class_label} to give one to every client:"
                f"{len(sampled_indices[class_label])} < {total_clients_count}"
            )

    # Give the forgotten class only to full-class clients, at least one sample each.
    forget_class_samples = sampled_indices[forget_class]
    forget_allocations = allocate_with_minimum(
        total_num=len(forget_class_samples),
        num_bins=len(full_class_clients),
        rng_obj=rng,
        min_per_bin=1
    )

    start_idx = 0
    for i, client_idx in enumerate(full_class_clients):
        count = forget_allocations[i]
        end_idx = start_idx + count
        assigned = forget_class_samples[start_idx:end_idx]

        all_client_indices_list[client_idx].extend(assigned)
        all_client_class_counts[client_idx][forget_class] = len(assigned)
        start_idx = end_idx

    print(f"\nAllocating forgotten class {forget_class} to full-class clients only, at least one sample each:")
    for i, client_idx in enumerate(full_class_clients):
        print(f"Client {client_idx}: {forget_allocations[i]} samples of the forgotten class")

    # Give each client at least one sample of every retained class.
    for class_label in other_classes:
        class_samples = sampled_indices[class_label]
        allocations = allocate_with_minimum(
            total_num=len(class_samples),
            num_bins=total_clients_count,
            rng_obj=rng,
            min_per_bin=1
        )

        start_idx = 0
        for client_idx in range(total_clients_count):
            count = allocations[client_idx]
            end_idx = start_idx + count
            assigned = class_samples[start_idx:end_idx]

            all_client_indices_list[client_idx].extend(assigned)
            all_client_class_counts[client_idx][class_label] = (
                all_client_class_counts[client_idx].get(class_label, 0) + len(assigned)
            )

            start_idx = end_idx

        print(
            f"Class {class_label}: allocated {len(class_samples)} samples across all {total_clients_count} clients "
            f"(at least one per client)"
        )

    # Validate class coverage across the full client pool.
    print(f"\n{'=' * 60}")
    print("Checking client class coverage")
    print(f"{'=' * 60}")

    for client_idx in full_class_clients:
        class_set = get_client_class_set(all_client_class_counts[client_idx])
        if class_set != set(range(num_classes)):
            raise ValueError(
                f"Full-class client {client_idx} does not have all ten classes: {sorted(class_set)}"
            )

    for client_idx in non_forget_only_clients:
        class_set = get_client_class_set(all_client_class_counts[client_idx])
        expected_set = set(other_classes)
        if class_set != expected_set:
            raise ValueError(
                f"Retained-only client {client_idx} has {sorted(class_set)}, expected {sorted(expected_set)}"
            )

    print(f"All {len(full_class_clients)} full-class clients have ten classes")
    print(f"All {len(non_forget_only_clients)} retained-only clients have the nine retained classes")

    # Shuffle samples within each client.
    for client_idx in range(total_clients_count):
        rng.shuffle(all_client_indices_list[client_idx])
        all_client_class_counts[client_idx] = rebuild_client_class_counts(all_client_indices_list[client_idx])

    # Report class counts for the full client pool.
    print(f"\n{'=' * 60}")
    print("Class distributions by global client")
    print(f"{'=' * 60}")
    for client_idx in range(total_clients_count):
        total = len(all_client_indices_list[client_idx])
        print(f"\nGlobal client {client_idx} (total samples: {total}):")
        for class_label in range(num_classes):
            count = all_client_class_counts[client_idx].get(class_label, 0)
            if count > 0:
                print(f"Class {class_label}: {count} samples")

    # Build datasets for the full client pool.
    all_client_datasets = []
    for client_idx in range(total_clients_count):
        client_dataset = torch.utils.data.Subset(train_dataset, all_client_indices_list[client_idx])
        all_client_datasets.append(client_dataset)

    print(f"\nCreated {len(all_client_datasets)} global clients")

    # Select the participants.
    forget_client_global_idx = int(rng.choice(full_class_clients))
    selected_non_forget_globals = rng.choice(
        non_forget_only_clients,
        size=selected_clients_count - 1,
        replace=False
    ).tolist()

    selected_global_indices = selected_non_forget_globals.copy()
    rng.shuffle(selected_global_indices)
    selected_global_indices.insert(forget_client_new_idx, forget_client_global_idx)

    print(f"\nSelected global client IDs: {selected_global_indices}")
    print(f"Forgotten client global ID: {forget_client_global_idx}")
    print(f"Forgotten client position in selected list: {forget_client_new_idx}")

    if allocation_dataset is not None:
        return (
            [[int(train_dataset.indices[i]) for i in all_client_indices_list[gid]]
             for gid in selected_global_indices],
            {'source': 'data_preprocess.data_init_semi_iid',
             'selected_global_indices': selected_global_indices,
             'forget_class': forget_class}
        )

    # Build datasets for training participants.
    client_loaders = []
    selected_client_datasets = []
    selected_client_class_mapping = {}
    selected_client_class_details = {}

    for new_idx, global_idx in enumerate(selected_global_indices):
        dataset = all_client_datasets[global_idx]
        selected_client_datasets.append(dataset)

        if len(dataset) == 0:
            raise ValueError(f"Client {new_idx} (global ID {global_idx}) has no samples")

        client_loader = DataLoader(
            dataset,
            FL_params.local_batch_size,
            shuffle=True,
            **kwargs
        )
        client_loaders.append(client_loader)

        class_details = all_client_class_counts[global_idx]
        selected_client_class_details[new_idx] = class_details

        if new_idx == forget_client_new_idx:
            selected_client_class_mapping[new_idx] = forget_class
            print(f"Selected client {new_idx} (global ID {global_idx}): forgotten client, class counts {class_details}")
        else:
            selected_client_class_mapping[new_idx] = -1
            print(f"Selected client {new_idx} (global ID {global_idx}): semi-IID client, class counts {class_details}")

    # Validate the final participants.
    print(f"\n{'=' * 60}")
    print("Checking the selected client partition")
    print(f"{'=' * 60}")

    class_assigned_to = {i: [] for i in range(num_classes)}
    forget_holder_count_in_selected = 0

    for client_idx in range(selected_clients_count):
        class_dict = selected_client_class_details[client_idx]
        for class_label, cnt in class_dict.items():
            if cnt > 0:
                class_assigned_to[class_label].append(client_idx)

        if class_dict.get(forget_class, 0) > 0:
            forget_holder_count_in_selected += 1

    if forget_holder_count_in_selected != 1:
        raise ValueError(
            f"Expected one selected forgotten-class holder, got {forget_holder_count_in_selected}"
        )
    else:
        print("Exactly one selected client holds the forgotten class")

    missing_classes = []
    for class_label in range(num_classes):
        if len(class_assigned_to[class_label]) == 0:
            missing_classes.append(class_label)
        else:
            print(f"Class {class_label}: clients {class_assigned_to[class_label]}")

    if missing_classes:
        raise ValueError(f"The selected clients are missing classes: {missing_classes}")
    else:
        print(f"The selected clients cover all {num_classes} classes")

    # Verify that the forgotten client has ten classes and the others have nine.
    for client_idx in range(selected_clients_count):
        class_set = set(selected_client_class_details[client_idx].keys())
        if client_idx == forget_client_new_idx:
            if class_set != set(range(num_classes)):
                raise ValueError(
                    f"Forgotten client {client_idx} does not have all ten classes: {sorted(class_set)}"
                )
        else:
            expected_set = set(other_classes)
            if class_set != expected_set:
                raise ValueError(
                    f"Retained client {client_idx} has {sorted(class_set)}, expected all nine retained classes {sorted(expected_set)}"
                )

    print("The forgotten client has all ten classes")
    print("The other nine clients each have all nine retained classes")

    empty_clients = [i for i in range(selected_clients_count) if len(selected_client_datasets[i]) == 0]
    if empty_clients:
        raise ValueError(f"Cannot train with empty clients: {empty_clients}")
    else:
        print(f"All {selected_clients_count} selected clients have data")

    # Report partition statistics.
    print(f"\n{'=' * 60}")
    print("Final client partition statistics")
    print(f"{'=' * 60}")
    print(f"Total clients: {total_clients_count}")
    print(f"Full-class clients in the pool: {len(full_class_clients)}")
    print(f"Retained-only clients in the pool: {len(non_forget_only_clients)}")
    print(f"Selected clients: {len(selected_client_datasets)}")
    print(
        f"Forgotten client (selected ID {forget_client_new_idx}, global ID {forget_client_global_idx}):"
        f"{len(selected_client_datasets[forget_client_new_idx])} samples"
    )

    total_other_samples = 0
    for i in range(len(selected_client_datasets)):
        if i != forget_client_new_idx:
            samples = len(selected_client_datasets[i])
            total_other_samples += samples
            print(f"Client {i} (global ID {selected_global_indices[i]}): {samples} samples")

    print(f"Samples on the other clients: {total_other_samples}")
    print(f"Total training samples on selected clients: {sum(len(ds) for ds in selected_client_datasets)}")
    print(f"{'=' * 60}\n")

    if mode == 'sfl':
        dataset_info = {
            'input_shape': get_input_shape(FL_params.data_name),
            'num_classes': get_num_classes(FL_params.data_name),
            'dataset_sizes': [len(ds) for ds in selected_client_datasets],
            'client_class_mapping': selected_client_class_mapping,
            'client_class_details': selected_client_class_details,
            'forget_class': forget_class,
            'is_semi_iid': True,
            'train_size': len(train_dataset),
            'val_size': len(val_dataset),
            'test_size': len(test_dataset),
            'selected_indices': list(range(selected_clients_count)),
            'selected_global_indices': selected_global_indices,
            'forget_client_new_idx': forget_client_new_idx,
            'forget_client_global_idx': forget_client_global_idx,
            'forget_holder_clients': full_class_clients,
            'forget_holder_count': len(full_class_clients),
            'full_class_clients': full_class_clients,
            'full_class_client_count': len(full_class_clients),
            'non_forget_only_clients': non_forget_only_clients,
            'sample_ratio': 1.0,
            'selection_ratio': selected_clients_count / total_clients_count
        }
        return client_loaders, val_loader, test_loader, dataset_info
    else:
        return client_loaders, val_loader, test_loader


def data_init_non_iid(FL_params, mode='sfl'):
    """Create a non-IID partition with a 70/20/10 split.
    ;; FL_params contains experiment settings. mode is fl for federated
    learning or sfl for split federated learning."""
    # Check multiples of ten for ten-class datasets.
    if FL_params.data_name in ['mnist', 'cifar10']:
        if FL_params.N_total_client % 10 != 0:
            raise ValueError(
                f"Non-IID {FL_params.data_name} requires the total client count to be a multiple of ten; got {FL_params.N_total_client}")

        if FL_params.N_client % 10 != 0:
            raise ValueError(
                f"Non-IID {FL_params.data_name} requires the selected client count to be a multiple of ten; got {FL_params.N_client}")

    g = torch.Generator()
    g.manual_seed(FL_params.seed)

    kwargs = {
        'num_workers': 0 if FL_params.cuda_state else 0,
        'pin_memory': True if FL_params.cuda_state else False,
        'worker_init_fn': seed_worker,
        'generator': g
    }

    # Load the source dataset.
    trainset, testset = data_set(FL_params.data_name)

    # Combine the source datasets.
    combined_dataset = torch.utils.data.ConcatDataset([trainset, testset])
    total_size = len(combined_dataset)

    # Compute the 70/20/10 split sizes.
    train_ratio = 0.7
    val_ratio = 0.2
    test_ratio = 0.1

    train_size = int(train_ratio * total_size)
    val_size = int(val_ratio * total_size)
    test_size = total_size - train_size - val_size

    print(f"\nNon-IID dataset split:")
    print(f"Total samples: {total_size}")
    print(f"Training: {train_size} (70%)")
    print(f"Validation: {val_size} (20%)")
    print(f"Test: {test_size} (10%)")

    # Randomly split the dataset.
    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
        combined_dataset,
        [train_size, val_size, test_size],
        generator=g
    )

    # Build validation and test loaders.
    val_loader = DataLoader(
        val_dataset,
        batch_size=FL_params.test_batch_size,
        shuffle=False,
        **kwargs
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=FL_params.test_batch_size,
        shuffle=False,
        **kwargs
    )

    # Build non-IID partitions for MNIST and CIFAR-10.
    if FL_params.data_name in ['mnist', 'cifar10']:
        # Group training examples by class.
        label_indices = {i: [] for i in range(10)}

        # Collect example indices for each class.
        for idx in range(len(train_dataset)):
            _, label = train_dataset[idx]
            # Convert the label to an integer.
            if isinstance(label, torch.Tensor):
                label = label.item()
            elif isinstance(label, np.ndarray):
                label = int(label)
            elif isinstance(label, int):
                label = label
            else:
                label = int(label)

            # Restrict labels to the range 0-9.
            label = label % 10
            label_indices[label].append(idx)

        # Count samples per class.
        total_train_samples = len(train_dataset)
        samples_per_class = total_train_samples // 10

        print(f"\nNon-IID partition ({FL_params.data_name}):")
        print(f"Total training samples: {total_train_samples}")
        print(f"Expected samples per class: {samples_per_class}")

        # Create the client datasets.
        client_datasets = []

        # The total client count must be divisible by ten.
        clients_per_class = FL_params.N_total_client // 10

        # Allocate clients to each class.
        for class_label in range(10):
            # Get the sample indices for this class.
            class_indices = label_indices[class_label]

            # Sample with replacement if there are too few examples.
            if len(class_indices) < samples_per_class:
                repeat_factor = (samples_per_class // len(class_indices)) + 1
                class_indices = class_indices * repeat_factor
                class_indices = class_indices[:samples_per_class]

            # Split this class evenly among its clients.
            if len(class_indices) > 0:
                samples_per_client = len(class_indices) // clients_per_class
            else:
                samples_per_client = 0

            for client_idx in range(clients_per_class):
                start_idx = client_idx * samples_per_client
                end_idx = (client_idx + 1) * samples_per_client if client_idx < clients_per_class - 1 else len(
                    class_indices)

                if start_idx < end_idx:
                    client_indices = class_indices[start_idx:end_idx]
                else:
                    client_indices = []

                # Build the client subset.
                if client_indices:
                    client_dataset = torch.utils.data.Subset(train_dataset, client_indices)
                else:
                    # Use an empty dataset if there are no samples.
                    client_dataset = torch.utils.data.Subset(train_dataset, [])

                client_datasets.append(client_dataset)

        # Randomly select participants while representing every class.
        rng = np.random.RandomState(FL_params.seed)
        selected_indices = []

        # Select the same number of clients from each class.
        clients_per_class_selected = FL_params.N_client // 10

        for class_label in range(10):
            # Client IDs for this class.
            class_client_indices = list(range(class_label * clients_per_class,
                                              (class_label + 1) * clients_per_class))

            # Randomly sample clients for this class.
            selected_class_indices = rng.choice(
                class_client_indices,
                size=clients_per_class_selected,
                replace=False
            )
            selected_indices.extend(selected_class_indices.tolist())

        # Sort client IDs for a stable ordering.
        selected_indices = sorted(selected_indices)

        # Build client data loaders.
        client_loaders = []
        for idx in selected_indices:
            # Check for a nonempty dataset.
            if len(client_datasets[idx]) > 0:
                client_loader = DataLoader(
                    client_datasets[idx],
                    FL_params.local_batch_size,
                    shuffle=True,
                    **kwargs
                )
                client_loaders.append(client_loader)
            else:
                print(f"Warning: client {idx} has no samples")

        # Build the client-to-class mapping.
        client_class_mapping = {}
        for client_idx, dataset_idx in enumerate(selected_indices):
            original_class = dataset_idx // clients_per_class
            client_class_mapping[client_idx] = original_class

        print(f"Client-to-class mapping: {client_class_mapping}")
        print(f"Samples on the first selected client: {len(client_datasets[selected_indices[0]]) if selected_indices else 0}")
        print(f"Participating clients: {len(client_loaders)}")

    else:
        # Use IID for unsupported datasets.
        print(f"Warning: non-IID partitioning is not implemented for {FL_params.data_name}; using IID")
        return data_init_iid(FL_params, mode)

    if mode == 'sfl':
        dataset_info = {
            'input_shape': get_input_shape(FL_params.data_name),
            'num_classes': get_num_classes(FL_params.data_name),
            'dataset_sizes': [len(ds) for ds in client_datasets],
            'client_class_mapping': client_class_mapping,
            'is_non_iid': True,
            'train_size': len(train_dataset),
            'val_size': len(val_dataset),
            'test_size': len(test_dataset)
        }
        return client_loaders, val_loader, test_loader, dataset_info
    else:
        return client_loaders, val_loader, test_loader


def data_init_iid(FL_params, mode='sfl', val_ratio=0.2, test_ratio=0.1):
    """Create an IID partition with train, validation, and test splits.
    ;; FL_params contains experiment settings. mode is fl or sfl.
    val_ratio and test_ratio default to 0.2 and 0.1, respectively."""

    # Use a seeded generator.
    g = torch.Generator()
    g.manual_seed(FL_params.seed)

    kwargs = {
        'num_workers': 0 if FL_params.cuda_state else 0,
        'pin_memory': True if FL_params.cuda_state else False,
        'worker_init_fn': seed_worker,
        'generator': g
    }

    # Load the source dataset.
    trainset, testset = data_set(FL_params.data_name)

    print(f"\nDataset split:")
    print(f"Original training size: {len(trainset)}")
    print(f"Original test size: {len(testset)}")

    # Set target split ratios.
    total_size = len(trainset) + len(testset)
    train_target_ratio = 0.7  # Training: 70 percent.
    val_target_ratio = 0.2  # Validation: 20 percent.
    test_target_ratio = 0.1  # Test: 10 percent.

    print(
        f"Target split: train={train_target_ratio*100}%, validation={val_target_ratio*100}%, test={test_target_ratio*100}%")

    # Combine the original train and test sets before splitting.
    combined_dataset = torch.utils.data.ConcatDataset([trainset, testset])

    # Compute split sizes.
    train_size = int(train_target_ratio * total_size)
    val_size = int(val_target_ratio * total_size)
    test_size = total_size - train_size - val_size

    print(f"Split sizes: train={train_size}, validation={val_size}, test={test_size}")

    # Randomly split the dataset.
    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
        combined_dataset,
        [train_size, val_size, test_size],
        generator=g  # Use a seeded generator for reproducibility.
    )

    # Build validation and test loaders.
    val_loader = DataLoader(
        val_dataset,
        batch_size=FL_params.test_batch_size,
        shuffle=False,  # Do not shuffle validation examples.
        **kwargs
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=FL_params.test_batch_size,
        shuffle=False,  # Do not shuffle test examples.
        **kwargs
    )

    print(f"Actual split: train={len(train_dataset)}, validation={len(val_dataset)}, test={len(test_dataset)}")

    # Allocate training examples to clients.
    # Split training examples evenly among N_total_client clients.
    split_index = [int(train_size / FL_params.N_total_client)] * (FL_params.N_total_client - 1)
    split_index.append(train_size - int(train_size / FL_params.N_total_client) * (FL_params.N_total_client - 1))

    client_datasets = torch.utils.data.random_split(
        train_dataset,
        split_index,
        generator=g
    )

    client_loaders = []
    for ii in range(FL_params.N_total_client):
        client_loader = DataLoader(
            client_datasets[ii],
            FL_params.local_batch_size,
            shuffle=True,
            **kwargs
        )
        client_loaders.append(client_loader)

    print(f"Clients: {FL_params.N_total_client}")
    print(f"Samples on the first client: {len(client_datasets[0])}")

    if mode == 'sfl':
        # Return extra partition metadata for SFL.
        dataset_info = {
            'input_shape': get_input_shape(FL_params.data_name),
            'num_classes': get_num_classes(FL_params.data_name),
            'dataset_sizes': [len(ds) for ds in client_datasets],
            'train_size': len(train_dataset),
            'val_size': len(val_dataset),
            'test_size': len(test_dataset)
        }
        return client_loaders, val_loader, test_loader, dataset_info
    else:
        return client_loaders, val_loader, test_loader


def data_init(FL_params, mode='sfl', non_iid=False):

    data_distribution = getattr(FL_params, 'data_distribution', 'iid')

    if data_distribution == 'non_iid' or data_distribution == 'no_iid' or non_iid:
        return data_init_non_iid(FL_params, mode)
    elif data_distribution == 'semi_iid':
        return data_init_semi_iid(FL_params, mode)
    elif data_distribution == 'mix_class':
        return data_init_mix_class(FL_params, mode)
    else:
        return data_init_iid(FL_params, mode)


def data_init_with_shadow(FL_params):
    """Prepare data for shadow-model training."""
    kwargs = {'num_workers': 0, 'pin_memory': True} if FL_params.cuda_state else {}
    whole_trainset, whole_testset = data_set(FL_params.data_name)

    shadow_split_idx = [int(whole_trainset.__len__() / 2),
                        int(whole_trainset.__len__()) - int(whole_trainset.__len__() / 2)]
    trainset, shadow_trainset = torch.utils.data.random_split(whole_trainset, shadow_split_idx)

    shadow_split_idx = [int(whole_testset.__len__() / 2),
                        int(whole_testset.__len__()) - int(whole_testset.__len__() / 2)]
    testset, shadow_testset = torch.utils.data.random_split(whole_testset, shadow_split_idx)

    test_loader = DataLoader(testset, batch_size=FL_params.test_batch_size, shuffle=False, **kwargs)
    shadow_test_loader = DataLoader(shadow_testset, batch_size=FL_params.test_batch_size, shuffle=False, **kwargs)

    # Allocate training samples.
    split_index = [int(trainset.__len__() / FL_params.N_client)] * (FL_params.N_client - 1)
    split_index.append(
        int(trainset.__len__() - int(trainset.__len__() / FL_params.N_client) * (FL_params.N_client - 1)))
    client_dataset = torch.utils.data.random_split(trainset, split_index)

    split_index = [int(shadow_trainset.__len__() / FL_params.N_client)] * (FL_params.N_client - 1)
    split_index.append(
        int(shadow_trainset.__len__() - int(shadow_trainset.__len__() / FL_params.N_client) * (FL_params.N_client - 1)))
    shadow_client_dataset = torch.utils.data.random_split(shadow_trainset, split_index)

    client_loaders = []
    shadow_client_loaders = []
    for ii in range(FL_params.N_client):
        client_loaders.append(DataLoader(client_dataset[ii], FL_params.local_batch_size, shuffle=False, **kwargs))
        shadow_client_loaders.append(
            DataLoader(shadow_client_dataset[ii], FL_params.local_batch_size, shuffle=False, **kwargs))

    return client_loaders, test_loader, shadow_client_loaders, shadow_test_loader


def get_input_shape(data_name):
    """Return the input shape."""
    if data_name == 'mnist':
        return (1, 28, 28)
    elif data_name == 'cifar10':
        return (3, 32, 32)
    elif data_name == 'purchase':
        return (600,)
    elif data_name == 'adult':
        return (108,)
    else:
        raise ValueError(f'Unsupported dataset: {data_name}')


def get_num_classes(data_name):
    """Return the class count."""
    if data_name == 'mnist':
        return 10
    elif data_name == 'cifar10':
        return 10
    elif data_name == 'purchase':
        return 2
    elif data_name == 'adult':
        return 2
    else:
        raise ValueError(f'Unsupported dataset: {data_name}')


def data_set(data_name):
    """Load the dataset."""
    if not data_name in ['mnist', 'purchase', 'adult', 'cifar10']:
        raise TypeError('data_name should be a string, including mnist,purchase,adult,cifar10.')

    if data_name == 'mnist':
        trainset = datasets.MNIST(str(data_root()), train=True, download=True,
                                  transform=transforms.Compose([
                                      transforms.ToTensor(),
                                      transforms.Normalize((0.1307,), (0.3081,))
                                  ]))
        testset = datasets.MNIST(str(data_root()), train=False, download=True,
                                 transform=transforms.Compose([
                                     transforms.ToTensor(),
                                     transforms.Normalize((0.1307,), (0.3081,))
                                 ]))

    elif data_name == 'cifar10':
        transform = transforms.Compose(
            [transforms.ToTensor(),
             transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

        trainset = datasets.CIFAR10(root=str(data_root()), train=True,
                                    download=True, transform=transform)
        testset = datasets.CIFAR10(root=str(data_root()), train=False,
                                   download=True, transform=transform)

    elif data_name == 'purchase':
        xx = np.load("./data/purchase/purchase_xx.npy")
        yy = np.load("./data/purchase/purchase_y2.npy")

        X_train, X_test, y_train, y_test = train_test_split(xx, yy, test_size=0.2, random_state=42)

        X_train_tensor = torch.Tensor(X_train).type(torch.FloatTensor)
        X_test_tensor = torch.Tensor(X_test).type(torch.FloatTensor)
        y_train_tensor = torch.Tensor(y_train).type(torch.LongTensor)
        y_test_tensor = torch.Tensor(y_test).type(torch.LongTensor)

        trainset = TensorDataset(X_train_tensor, y_train_tensor)
        testset = TensorDataset(X_test_tensor, y_test_tensor)

    elif data_name == 'adult':
        file_path = "./data/adult/"
        data1 = pd.read_csv(file_path + 'adult.data', header=None)
        data2 = pd.read_csv(file_path + 'adult.test', header=None)
        data2 = data2.replace(' <=50K.', ' <=50K')
        data2 = data2.replace(' >50K.', ' >50K')
        train_num = data1.shape[0]
        data = pd.concat([data1, data2])

        data = np.array(data, dtype=str)
        labels = data[:, 14]
        le = LabelEncoder()
        le.fit(labels)
        labels = le.transform(labels)
        data = data[:, :-1]

        categorical_features = [1, 3, 5, 6, 7, 8, 9, 13]
        for feature in categorical_features:
            le = LabelEncoder()
            le.fit(data[:, feature])
            data[:, feature] = le.transform(data[:, feature])
        data = data.astype(float)

        n_features = data.shape[1]
        numerical_features = list(set(range(n_features)).difference(set(categorical_features)))
        for feature in numerical_features:
            scaler = MinMaxScaler()
            scaled_data = scaler.fit_transform(data[:, feature].reshape(-1, 1))
            data[:, feature] = scaled_data.reshape(-1)

        oh_encoder = ColumnTransformer(
            [('oh_enc', OneHotEncoder(sparse=False), categorical_features), ],
            remainder='passthrough')
        oh_data = oh_encoder.fit_transform(data)

        xx = oh_data
        yy = labels
        xx = preprocessing.scale(xx)
        yy = np.array(yy)

        xx = torch.Tensor(xx).type(torch.FloatTensor)
        yy = torch.Tensor(yy).type(torch.LongTensor)
        xx_train = xx[0:data1.shape[0], :]
        xx_test = xx[data1.shape[0]:, :]
        yy_train = yy[0:data1.shape[0]]
        yy_test = yy[data1.shape[0]:]

        trainset = TensorDataset(xx_train, yy_train)
        testset = TensorDataset(xx_test, yy_test)

    return trainset, testset


# Split-learning data helpers.
def prepare_activation_batch(client_model, data, device):
    """Prepare a batch of split-layer activations."""
    client_model.eval()
    with torch.no_grad():
        data = data.to(device)
        activations = client_model(data)
    return activations


def create_activation_loader(client_model, data_loader, device):
    """Create the activation data loader."""
    all_activations = []
    all_labels = []

    for data, labels in data_loader:
        activations = prepare_activation_batch(client_model, data, device)
        all_activations.append(activations)
        all_labels.append(labels)

    if all_activations:
        all_activations = torch.cat(all_activations, dim=0)
        all_labels = torch.cat(all_labels, dim=0)

        return DataLoader(TensorDataset(all_activations, all_labels),
                          batch_size=data_loader.batch_size, shuffle=True)
    else:
        return None


class Array2Dataset(Dataset):
    def __init__(self, data, targets, transform=None):
        self.data = data
        self.targets = targets
        self.transform = transform

    def __getitem__(self, index):
        x = self.data[index, :]
        y = self.targets[index]
        return x, y

    def __len__(self):
        return len(self.data)
