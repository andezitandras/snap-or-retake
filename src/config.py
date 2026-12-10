"""The config, and what every run sets up first: the seed, the device, the mixed precision."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path = ROOT / "configs" / "reference.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def amp_dtype(dev: torch.device, enabled: bool = True) -> torch.dtype | None:
    """The half precision of mixed precision on this device, or None for full precision.

    bfloat16 on a GPU whose hardware has it (Ampere and later, e.g. an RTX 30xx).
    float16 on an older GPU (a Kaggle T4 or P100): `is_bf16_supported()` says
    yes there too, by default, but only emulated and slow, hence
    `including_emulation=False`. float16 needs a GradScaler in training
    (src/train.py), or small gradients round to zero. A CPU always computes in
    full precision.
    """
    if not enabled or dev.type != "cuda":
        return None
    if torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.bfloat16
    return torch.float16


def autocast(dev: torch.device, enabled: bool = True):
    """The forward pass in the half precision `amp_dtype` picks; full precision where it picks none."""
    dtype = amp_dtype(dev, enabled)
    return torch.autocast(dev.type, dtype=dtype or torch.bfloat16, enabled=dtype is not None)
