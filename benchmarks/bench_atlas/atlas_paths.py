"""Resolve portable Atlas paths without importing the training dependencies."""
import os
from pathlib import Path


def resolve(path):
    p = Path(path)
    if p.parts[:1] != ("@data",):
        return p.resolve()
    root = Path(os.environ.get("TABRIVET_DATA_ROOT", ""))
    if not root.is_absolute() or not root.is_dir() or ".." in p.parts:
        raise ValueError("check TABRIVET_DATA_ROOT")
    return root.joinpath(*p.parts[1:])


def dataset_dir(atlas, override):
    """Choose a cache before enumerating files. Never create an absent volume."""
    if override is not None:
        data = resolve(override)
    elif "TABRIVET_DATA_ROOT" in os.environ:
        data = resolve("@data")
    else:
        data = atlas / "data"
    if not data.is_dir():
        raise ValueError(f"missing dataset directory: {data}")
    return data
