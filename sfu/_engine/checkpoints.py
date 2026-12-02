import inspect
import json
import pickle

import numpy as np
import torch


_FORMAT_KEY = "_sfu_checkpoint_format"
_FORMAT = "tensor-tree-v1"
_FLOAT = "_sfu_float64"


def plain_metadata(metadata):
    def encode(value):
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"Unsupported checkpoint metadata value: {type(value).__name__}")

    return json.loads(json.dumps(metadata, default=encode))


def _map_tree(value, encode):
    if encode and isinstance(value, np.generic):
        value = value.item()
    if encode and isinstance(value, float):
        return (_FLOAT, value.hex())
    if (isinstance(value, tuple) and len(value) == 2
            and isinstance(value[0], str) and value[0] == _FLOAT):
        if encode:
            raise ValueError("Reserved float marker in checkpoint payload")
        return float.fromhex(value[1])
    if isinstance(value, dict):
        return {_map_tree(k, encode): _map_tree(v, encode) for k, v in value.items()}
    if isinstance(value, list):
        return [_map_tree(v, encode) for v in value]
    if isinstance(value, tuple):
        return tuple(_map_tree(v, encode) for v in value)
    return value


def save_tensor_checkpoint(payload, path):
    """Keep tensors native; encode scalar floats without PyTorch 1.13's unsupported BINFLOAT."""
    torch.save({_FORMAT_KEY: _FORMAT, "payload": _map_tree(payload, True)},
               path, pickle_protocol=2)


def load_tensor_checkpoint(path, device="cpu"):
    """Use the restricted loader when supported by the installed PyTorch."""
    kwargs = {"map_location": device}
    if "weights_only" in inspect.signature(torch.load).parameters:
        kwargs["weights_only"] = True
    try:
        payload = torch.load(path, **kwargs)
    except (pickle.UnpicklingError, RuntimeError) as exc:
        if "Unsupported operand 71" not in str(exc):
            raise
        raise ValueError(
            f"{path}: this checkpoint contains raw floating-point metadata that the installed "
            "PyTorch restricted loader cannot read. Use a fresh run with the current SFU "
            "writer, or load the trusted legacy artifact with a PyTorch version supporting BINFLOAT."
        ) from exc
    if isinstance(payload, dict) and _FORMAT_KEY in payload:
        if payload[_FORMAT_KEY] != _FORMAT:
            raise ValueError(f"Unsupported SFU checkpoint format: {payload[_FORMAT_KEY]!r}")
        return _map_tree(payload["payload"], False)
    return payload
