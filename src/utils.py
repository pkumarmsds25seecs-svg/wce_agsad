"""Utility helpers: reproducibility seeds, DataLoader worker seeding, config & JSON I/O."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Callable, Dict

import numpy as np
import yaml


def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
    except ImportError:
        pass


def make_worker_init_fn(base_seed: int) -> Callable[[int], None]:
    """Return a DataLoader worker_init_fn that reseeds Python & NumPy per worker & epoch.

    PyTorch advances `torch.initial_seed()` across epochs and workers automatically
    when using a seeded `torch.Generator` or default RNG, preventing identical
    augmentation sequences across workers and epochs.
    """

    def _worker_init(worker_id: int) -> None:
        try:
            import torch

            worker_seed = (torch.initial_seed() + worker_id + base_seed) % (2**32)
        except ImportError:
            worker_seed = (base_seed + worker_id * 9973) % (2**32)
        random.seed(worker_seed)
        np.random.seed(worker_seed)

    return _worker_init


def save_json(data: Dict[str, Any], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path
