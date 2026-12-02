"""SplitFedV1 baseline training with independent constrained Retrain models."""

from types import SimpleNamespace

from .data import MODEL_SPLITS, model_family


def train(args):
    from ._engine import initial_model

    family = model_family(args.dataset, args.model)
    model = args.model or ("lenet" if args.dataset == "mnist" else "resnet18")
    if args.split is not None and args.split not in MODEL_SPLITS[(args.dataset, model)]:
        raise ValueError(f"Invalid split {args.split} for {args.dataset}/{model}")
    if args.clients != 10 and (
        args.dataset == "mnist" or args.distribution in ("mix_class", "semi_iid")
    ):
        raise ValueError("MNIST, mix_class and semi_iid use exactly 10 clients")
    if not 2 <= args.clients:
        raise ValueError("At least two clients are required")
    if args.clients != 10 and not args.original_only:
        raise ValueError("Use --original-only for non-10-client training in this release")
    overrides = {
        name: value
        for name, value in (("split", args.split), ("batch_size", args.batch_size),
                            ("lr", args.lr), ("minimum_lr", args.min_lr),
                            ("schedule", args.schedule), ("lr_decay", args.lr_decay))
        if value is not None
    }
    if args.dataset == "mnist" and any(
        name in overrides for name in ("minimum_lr", "schedule", "lr_decay")
    ):
        raise ValueError("The MNIST backend uses a constant learning rate")
    options = SimpleNamespace(
        output=args.output, seed=args.seed, synthetic=args.synthetic, cpu=args.cpu,
        rounds=args.rounds, total_clients=args.clients, model_family=family,
        original_only=args.original_only, save_original_history=args.save_history,
        settings_override=overrides,
    )
    initial_model.run_group(args.dataset, args.distribution, options)
    return args.output / str(args.seed) / args.dataset.upper() / args.distribution
