"""Registry and dispatch for the published SFL adaptations."""

import json
from pathlib import Path

from ._engine.task_provenance import task_metadata
from .data import resolve_saved_run

COMMON = ("Original", "Retrain", "Finetune", "SURE", "NoT", "SalUn", "MoDe",
          "FedOSD", "FedCARE", "FedMemPrune")
HISTORY_METHODS = ("FedEraser", "FedRecovery")
SUPPORTED = {"client": COMMON + HISTORY_METHODS, "class": COMMON}
MODES = ("client_only", "server_only", "joint")


def unlearn(args):
    from ._engine import initial_model_bridge as bridge
    from ._engine import run_algorithm_batch as batch
    from ._engine import run_algorithm_batch2 as class_batch

    invalid = set(args.methods) - set(SUPPORTED[args.task])
    if invalid:
        raise ValueError(f"Unsupported for {args.task}-wise removal: {', '.join(sorted(invalid))}")
    if len(set(args.methods)) != len(args.methods) or len(set(args.modes)) != len(args.modes):
        raise ValueError("Methods and update modes must be unique")
    source = resolve_saved_run(args, args.task)
    output = args.output or Path("runs/unlearning") / args.task
    protocol = output / "run_protocol.json"
    if protocol.is_file() and json.loads(protocol.read_text(encoding="utf-8"))["task"] != args.task:
        raise ValueError("Use separate output roots for class-wise and client-wise results")
    native = batch.args_parser().parse_args([])
    native.output = output / str(args.seed) / args.dataset.upper()
    native.initial_root = args.baselines
    native.dataset = args.dataset
    native.seed = args.seed
    native.synthetic = args.synthetic
    native.cpu = args.cpu
    native.model_family = source.model_family
    native.modes = list(args.modes)
    native.algorithms = list(args.methods)
    native.load_retrain_references = "Retrain" in args.methods
    native.class_unlearning = args.task == "class"
    native.total_rounds = args.rounds
    native.skip_mia = native.skip_plots = True
    native.dual_r_gamma = args.gamma
    native.beta_r, native.beta_f = args.beta_r, args.beta_f
    native.forget_threshold = args.forget_threshold
    native.class_forget_strength = 1.0
    native.fisher_mode = "fisher_parameter_magnitude2"

    group = bridge.preflight_group(native, args.distribution)
    if set(args.methods).intersection(HISTORY_METHODS):
        references = bridge.load_references(group)
        bridge.load_training_history(group, references["Original"])
    scope = "class_0" if native.class_unlearning else "client"
    if not protocol.exists():
        batch.write_json(protocol, {"task": args.task, "backend": "SplitFedV1",
                                    "forget_target": task_metadata(args.task)["forget_target"]})
    try:
        if native.class_unlearning:
            failures = class_batch.run_group(native, args.distribution, output_group=native.output)
        else:
            batch.run_group(native, args.distribution)
            failures = []
            for mode in native.modes:
                failed = native.output / mode / args.distribution / "failed.json"
                if failed.exists():
                    failures.extend(json.loads(failed.read_text(encoding="utf-8"))["failures"])
        if failures:
            raise RuntimeError(f"{len(failures)} run(s) failed; see failed.json in {native.output}")
    finally:
        batch.consolidate_overall_summary(output, experiment_scope=scope, seeds=None)
    return native.output
