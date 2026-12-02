"""Resolve a saved data partition without changing its training identities."""

from types import SimpleNamespace

from ._engine import initial_model_bridge as bridge
from ._engine.batch_mnist_protocol import DISTRIBUTIONS

MODEL_SPLITS = {
    ("mnist", "lenet"): range(1, 4),
    ("cifar10", "cnn"): range(1, 3),
    ("cifar10", "resnet18"): range(1, 10),
    ("cifar100", "resnet18"): range(1, 10),
}


def model_family(dataset, model):
    model = model or ("lenet" if dataset == "mnist" else "resnet18")
    if (dataset, model) not in MODEL_SPLITS:
        raise ValueError(f"Unsupported dataset/model combination: {dataset}/{model}")
    # The legacy baseline uses resnet18 as a placeholder for the MNIST family.
    return "resnet18" if model == "lenet" else model


def resolve_saved_run(args, task):
    family = model_family(args.dataset, args.model)
    if task == "class" and (
        args.dataset not in ("mnist", "cifar10")
        or args.distribution not in ("dirichlet_0.5", "dirichlet_0.1")
    ):
        raise ValueError("Class-wise experiments support MNIST/CIFAR-10 with Dirichlet 0.5 or 0.1")
    options = SimpleNamespace(
        dataset=args.dataset, distribution=args.distribution, seed=args.seed,
        initial_root=args.baselines, model_family=family, synthetic=args.synthetic,
        class_unlearning=task == "class", load_retrain_references=False,
    )
    run = bridge.resolve_args(options, args.distribution)
    metadata = run.baseline_metadata
    if metadata.get("total_clients", 10) != 10 or metadata.get(
        "forget_client_ids", [metadata.get("forget_client_idx", 0)]
    ) != [0]:
        raise ValueError("The comparison pipeline requires 10 clients and target client 0")
    return run
