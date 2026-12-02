"""Independent benchmark evaluation for compatible split checkpoints."""

from pathlib import Path

import numpy as np
import torch

from ._engine import initial_model, mia_core
from ._engine import initial_model_bridge as bridge
from ._engine import run_algorithm_batch as batch
from ._engine.run_algorithm_batch2 import partition_class_data
from ._engine.task_provenance import resolve_evaluation_task, task_metadata
from .data import resolve_saved_run
from .models import load_pair, validate_provenance


def device_for(args):
    return torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")


def benchmark(run):
    _, data, labels, manifest = bridge.load_saved_data(run)
    if run.class_unlearning:
        _, manifest, _, _ = partition_class_data(manifest, labels, run.seed)
    return data, labels, manifest


def evaluate(args):
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    pair, metadata = initial_model.load_initial_checkpoint(args.checkpoint)
    task, source_task = resolve_evaluation_task(args.checkpoint, metadata, args.task)
    run = resolve_saved_run(args, task)
    validate_provenance(args.checkpoint, metadata, run)
    data, labels, manifest = benchmark(run)
    device = device_for(args)
    batch_size = run.eval_batch_size
    forget, *retained = manifest["clients"]
    scopes = {
        "validation": manifest["validation"],
        "test": manifest["performance_test"],
        "forget_train_probe": forget["probe"],
        "retain_train_probe": [i for c in retained for i in c["probe"]],
    }
    if task == "class":
        scopes.update(forget_class_test=manifest["forget_test"],
                      retain_classes_test=manifest["retain_test"])
    result = {
        "checkpoint": str(Path(args.checkpoint)),
        "method": metadata.get("algorithm"),
        "dataset": args.dataset, "task": task, "distribution": args.distribution,
        "checkpoint_task": source_task, "forget_target": task_metadata(task)["forget_target"],
        "seed": args.seed, "synthetic": args.synthetic, "split": run.split,
        "metrics": {name: batch.evaluate(pair, batch.loader(data, ids, batch_size), device)
                    for name, ids in scopes.items()},
    }
    if args.mia:
        original, _ = load_pair(run.source_folder / "models" / "Original.pt", run)
        nonmembers = manifest["mia_fit_nonmember"] + manifest["mia_eval_nonmember"]
        ids = mia_core.split_pairs(forget["train"], nonmembers, labels, args.seed)

        def features(models, stage):
            chunks = [
                mia_core.extract_features(models, batch.loader(data, ids[f"{stage}_{role}"], batch_size), device)
                for role in ("members", "nonmembers")
            ]
            return np.concatenate(chunks), np.repeat((1, 0), [len(chunk) for chunk in chunks])

        fit_x, fit_y = features(original, "fit")
        cal_x, cal_y = features(original, "cal")
        attack = mia_core.fit_attack(fit_x, fit_y, cal_x, cal_y, args.seed)
        eval_x, eval_y = features(pair, "eval")
        result["mia"] = mia_core.metrics(attack, eval_x, eval_y, args.seed)
        result["mia_pool_sizes"] = {key: len(value) for key, value in ids.items()}
    batch.write_json(args.output, result)
    return args.output
