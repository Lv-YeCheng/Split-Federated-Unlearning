"""Load the two endpoints from a checkpoint and validate their provenance."""

from ._engine import initial_model


def validate_provenance(path, metadata, run):
    for key in ("dataset", "seed", "distribution", "architecture", "settings", "synthetic"):
        if metadata.get(key) != run.baseline_metadata.get(key):
            raise ValueError(f"{path}: checkpoint does not match the baseline manifest ({key})")
    if metadata.get("model_family", "resnet18") != run.model_family:
        raise ValueError(f"{path}: checkpoint model family does not match the baseline")


def load_pair(path, run):
    pair, metadata = initial_model.load_initial_checkpoint(path)
    validate_provenance(path, metadata, run)
    return pair, metadata
