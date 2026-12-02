import os
from pathlib import Path


def data_root():
    return Path(os.environ.get("SFU_DATA_ROOT", "data")).expanduser().resolve()
