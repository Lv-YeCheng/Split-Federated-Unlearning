"""Task labels shared by unlearning artifacts and independent evaluation."""

import json
from pathlib import Path

from .names import LEGACY_METHODS, LEGACY_MODES


TASKS = ("client", "class")


def task_metadata(task):
    if task not in TASKS:
        raise ValueError(f"Unknown unlearning task: {task!r}")
    return {"unlearning_task": task, "forget_target": {task + "_id": 0}}


def _legacy_run_task(path, metadata):
    # Older last.pt files can recover their task from an intact run directory.
    parents = tuple(Path(path).resolve().parents)
    if len(parents) < 7:
        return None
    method, models, distribution, mode, dataset, seed, root = parents[:7]
    if (models.name != "models" or seed.name != str(metadata.get("seed"))
            or dataset.name.lower() != metadata.get("dataset")
            or distribution.name != metadata.get("distribution")
            or LEGACY_MODES.get(mode.name, mode.name) != metadata.get("mode")
            or LEGACY_METHODS.get(method.name, method.name) != metadata.get("algorithm")):
        return None
    protocol = root / "run_protocol.json"
    if protocol.is_file():
        config = json.loads(protocol.read_text(encoding="utf-8"))
        if isinstance(config, dict) and config.get("task") in TASKS:
            return config["task"]
        raise ValueError(f"{protocol}: invalid unlearning task")
    return None


def checkpoint_task(path, metadata):
    if "unlearning_task" in metadata:
        task = metadata["unlearning_task"]
        expected = task_metadata(task)["forget_target"]
        if metadata.get("forget_target") != expected:
            raise ValueError(f"{path}: unexpected forget target for the {task} task")
        return task

    target = metadata.get("unlearning_target")
    scope = metadata.get("forget_validation_scope")
    protocol = metadata.get("retrain_protocol")
    method = metadata.get("algorithm")
    if (target in ("class", "class_0") or scope == "global_class_0"
            or protocol == "class_constrained_training"):
        return "class"
    if scope in ("exclusive_target_classes_in_global_validation", "client0_validation",
                 "global_validation_classes_present_on_client0"):
        return "client"
    if (protocol == "independent_constrained_training" and metadata.get("retrain_mode")
            and isinstance(method, str) and method.startswith("Retrain")):
        return "client"
    return _legacy_run_task(path, metadata)


def resolve_evaluation_task(path, metadata, requested):
    source = checkpoint_task(path, metadata)
    if source is not None and requested not in (None, source):
        raise ValueError(
            f"{path}: checkpoint task is {source!r}, not {requested!r}. "
            f"Omit --task or use --task {source}."
        )
    task = requested or source
    if task is None:
        if metadata.get("algorithm") not in (None, "Original", "Initialization"):
            raise ValueError(
                f"{path}: cannot infer the task of this legacy checkpoint. "
                "Use --task client or --task class."
            )
        task = "client"
    return task, source
