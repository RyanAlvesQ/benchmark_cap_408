"""Métricas de avaliação, skill score e bootstrap em blocos.

As métricas básicas vêm do ``pm25bench`` (mesma definição de MAE, RMSE, viés, Pearson, POD, FAR e
CSI do benchmark da turma); aqui entram R², viés normalizado (NMB), skill score e o IC do RMSE
por bootstrap em blocos.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pm25bench.metrics.categorical import csi, far, pod
from pm25bench.metrics.continuous import bias, mae, pearson_r, rmse


def r2(obs: np.ndarray, pred: np.ndarray) -> float:
    """R² = 1 − SQE/SQT (pode ser negativo se o modelo for pior que a média do observado)."""
    o, p = np.asarray(obs, float), np.asarray(pred, float)
    return float(1 - np.sum((o - p) ** 2) / np.sum((o - o.mean()) ** 2))


def nmb_pct(obs: np.ndarray, pred: np.ndarray) -> float:
    """Viés normalizado, 100·Σ(F−O)/ΣO (%)."""
    o, p = np.asarray(obs, float), np.asarray(pred, float)
    return float(100 * np.sum(p - o) / np.sum(o))


def skill_score(obs: np.ndarray, pred: np.ndarray, ref: np.ndarray) -> float:
    """Skill score em MSE (Murphy, 1988): 1 − MSE(pred)/MSE(ref).

    1 = perfeito; 0 = igual à referência; negativo = pior que a referência.
    """
    o, p, r = (np.asarray(v, float) for v in (obs, pred, ref))
    return float(1 - np.mean((p - o) ** 2) / np.mean((r - o) ** 2))


def evaluate(obs: np.ndarray, pred: np.ndarray, thresholds: list[float]) -> dict[str, float]:
    """RMSE (principal), MAE, R², MB, NMB, Pearson e POD/FAR/CSI nos limiares."""
    out = {
        "rmse": rmse(obs, pred),
        "mae": mae(obs, pred),
        "r2": r2(obs, pred),
        "mb": bias(obs, pred),
        "nmb_pct": nmb_pct(obs, pred),
        "pearson": pearson_r(obs, pred),
    }
    for t in thresholds:
        out[f"pod_{t:g}"] = pod(obs, pred, t)
        out[f"far_{t:g}"] = far(obs, pred, t)
        out[f"csi_{t:g}"] = csi(obs, pred, t)
    return out


def week_blocks(dates: pd.DatetimeIndex, block_days: int) -> np.ndarray:
    """Rótulo de bloco (janelas de ``block_days`` dias corridos) de cada data."""
    return ((dates - dates.min()).days // block_days).to_numpy()


def block_bootstrap_rmse(
    obs: np.ndarray,
    preds: np.ndarray,
    blocks: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
    level: float = 0.95,
) -> tuple[float, float]:
    """IC do RMSE médio entre colunas (seeds) reamostrando blocos inteiros de dias.

    Dias vizinhos são autocorrelacionados: reamostrar dia a dia daria um intervalo estreito demais.
    ``preds`` tem formato ``[n, n_seeds]`` (ou ``[n]``); o RMSE de cada seed é calculado em cada
    reamostragem e então promediado.
    """
    p = np.asarray(preds, float).reshape(len(obs), -1)
    o = np.asarray(obs, float)
    _, inverse = np.unique(blocks, return_inverse=True)
    groups = [np.flatnonzero(inverse == i) for i in range(inverse.max() + 1)]
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for i in range(n_boot):
        idx = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        out[i] = np.sqrt(np.mean((p[idx] - o[idx, None]) ** 2, axis=0)).mean()
    lo, hi = np.quantile(out, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def thresholds(cfg: dict[str, Any]) -> list[float]:
    """Limiares das métricas categóricas (OMS 15 µg/m³ e CONAMA 25 µg/m³)."""
    return list(cfg["evaluation"]["thresholds"])
