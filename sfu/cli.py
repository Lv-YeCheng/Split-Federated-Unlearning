"""Public entry point for the SFU experiment toolkit."""

import argparse
import json
import math
import os
from pathlib import Path
import sys

from . import __version__
from ._engine.task_provenance import TASKS


DISTRIBUTIONS = ("iid", "semi_iid", "mix_class", "extreme_noniid",
                 "dirichlet_0.5", "dirichlet_0.1", "dirichlet_0.01")


def positive_int(raw):
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def positive_float(raw):
    value = float(raw)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("expected a positive finite number")
    return value


def parser():
    p = argparse.ArgumentParser(prog="sfu", description=__doc__,
                                epilog="Use sfu --config FILE to load example arguments from JSON.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)
    for command, help_text in (
        ("train", "Train split-federated Original and optional Retrain references"),
        ("unlearn", "Run SURE or an SFL-adapted FU method"),
        ("evaluate", "Evaluate a saved checkpoint, optionally with benchmark MIA"),
        ("visualize", "Compare checkpoint representations on the same validation samples"),
    ):
        cmd = sub.add_parser(command, help=help_text)
        cmd.add_argument("--dataset", choices=("mnist", "cifar10", "cifar100"), default="cifar10")
        cmd.add_argument("--model", choices=("lenet", "cnn", "resnet18"))
        cmd.add_argument("--distribution", choices=DISTRIBUTIONS, default="dirichlet_0.1")
        cmd.add_argument("--seed", type=int, default=42)
        cmd.add_argument("--data-root", type=Path, help="Defaults to SFU_DATA_ROOT or ./data")
        cmd.add_argument("--cpu", action="store_true")
        cmd.add_argument("--synthetic", action="store_true", help="Use local synthetic benchmark data")
        if command == "train":
            cmd.add_argument("--output", type=Path, default=Path("runs/baselines"))
            cmd.add_argument("--split", type=positive_int)
            cmd.add_argument("--clients", type=positive_int, default=10)
            cmd.add_argument("--rounds", type=positive_int)
            cmd.add_argument("--batch-size", type=positive_int)
            cmd.add_argument("--lr", type=positive_float)
            cmd.add_argument("--min-lr", type=positive_float)
            cmd.add_argument("--schedule", choices=("constant_then_cosine", "exponential"))
            cmd.add_argument("--lr-decay", type=positive_float)
            cmd.add_argument("--save-history", action="store_true")
            cmd.add_argument("--original-only", action="store_true")
            continue
        cmd.add_argument("--baselines", type=Path, default=Path("runs/baselines"))
        cmd.add_argument("--task", choices=TASKS, default=None if command == "evaluate" else "client",
                         help="Infer from checkpoint when omitted" if command == "evaluate" else None)
        if command == "unlearn":
            cmd.add_argument("--output", type=Path, help="Defaults to runs/unlearning/<task>")
            cmd.add_argument("--methods", nargs="+",
                             choices=("Original", "Retrain", "Finetune", "SURE", "NoT", "SalUn",
                                      "MoDe", "FedOSD", "FedCARE", "FedMemPrune", "FedEraser", "FedRecovery"),
                             default=["SURE"])
            cmd.add_argument("--modes", nargs="+", choices=("client_only", "server_only", "joint"),
                             default=["client_only", "server_only", "joint"])
            cmd.add_argument("--rounds", type=positive_int,
                             help="Fixed unlearning round budget (default: 40)")
            cmd.add_argument("--gamma", type=float, default=1.0)
            cmd.add_argument("--beta-r", type=float, default=0.25)
            cmd.add_argument("--beta-f", type=float, default=0.99)
            cmd.add_argument("--forget-threshold", type=float, default=5.0,
                             help="Maximum target-class validation accuracy (percent) for checkpoint selection")
        elif command == "evaluate":
            cmd.add_argument("--checkpoint", type=Path, required=True)
            cmd.add_argument("--output", type=Path, required=True)
            cmd.add_argument("--mia", action="store_true")
        else:
            cmd.add_argument("--checkpoint", type=Path, action="append", required=True)
            cmd.add_argument("--output", type=Path, required=True)
            cmd.add_argument("--embedding", choices=("pca", "tsne"), default="pca")
            cmd.add_argument("--max-samples", type=positive_int, default=200)
            cmd.add_argument("--cka", action="store_true")
    return p


def main(argv=None):
    tokens = list(sys.argv[1:] if argv is None else argv)
    p = parser()
    if tokens[:1] == ["--config"]:
        if len(tokens) < 2:
            p.error("--config requires a JSON file")
        try:
            configured = json.loads(Path(tokens[1]).read_text(encoding="utf-8"))["arguments"]
            if not isinstance(configured, list) or not all(isinstance(x, str) for x in configured):
                raise ValueError("arguments must be a list of command-line strings")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            p.error(f"Invalid config: {exc}")
        tokens = configured + tokens[2:]
    args = p.parse_args(tokens)
    if args.data_root is not None:
        os.environ["SFU_DATA_ROOT"] = str(args.data_root.resolve())
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    if args.command == "train":
        from .training import train as execute
    elif args.command == "unlearn":
        if not (0 <= args.gamma <= 2 and 0 <= args.beta_r <= 1 and 0 <= args.beta_f <= 1
                and 0 <= args.forget_threshold <= 100):
            p.error("gamma must be in [0,2], beta values in [0,1], and threshold in [0,100]")
        from .methods import unlearn as execute
    elif args.command == "evaluate":
        from .evaluation import evaluate as execute
    else:
        from .analysis import visualize as execute
    try:
        print(f"Output: {execute(args)}")
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError) as exc:
        p.exit(1, f"sfu: {exc}\n")


if __name__ == "__main__":
    main()
