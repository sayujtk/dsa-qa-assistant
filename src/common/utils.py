from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from configs.config import PROJECT_ROOT, settings


def set_seed(seed: int | None = None) -> int:
    """
    Set random seed across Python, NumPy, and PyTorch for reproducibility.
    Returns the effective seed.
    """
    effective_seed = seed if seed is not None else settings.seed

    random.seed(effective_seed)
    np.random.seed(effective_seed)
    os.environ["PYTHONHASHSEED"] = str(effective_seed)

    torch.manual_seed(effective_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(effective_seed)

    # Reproducibility flags (may reduce performance slightly)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    return effective_seed


def resolve_path(path_str: str) -> Path:
    """
    Resolve a project-relative path to absolute path.
    """
    p = Path(path_str)
    if p.is_absolute():
        return p
    return PROJECT_ROOT / p


def ensure_dir(path_str: str) -> Path:
    """
    Ensure directory exists and return absolute Path.
    """
    p = resolve_path(path_str)
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_device() -> str:
    """
    Resolve runtime device from settings.
    - 'auto' -> cuda if available else cpu
    - explicit value -> returned as-is
    """
    device = settings.device.lower().strip()
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def flatten_dict(d: Dict[str, Any], parent_key: str = "", sep: str = ".") -> Dict[str, Any]:
    """
    Flatten nested dictionaries.
    Example: {"a": {"b": 1}} -> {"a.b": 1}
    """
    items: list[tuple[str, Any]] = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)