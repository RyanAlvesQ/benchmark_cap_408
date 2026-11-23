"""Reprodutibilidade e dispositivo de cálculo."""

from __future__ import annotations

import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Fixa as sementes de random, numpy e torch (e torna o cuDNN determinístico)."""
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - bibliotecas de terceiros ainda leem a semente global
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """CUDA → MPS → CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
