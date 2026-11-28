"""Métricas de avaliação, bootstrap em blocos e teste de Diebold–Mariano.

As métricas básicas vêm do ``pm25bench`` (mesma definição de MAE, RMSE, viés, Pearson, POD, FAR e
CSI do benchmark da turma); aqui entram R², viés normalizado (NMB) e a parte inferencial.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pm25bench.metrics.categorical import csi, far, pod
from pm25bench.metrics.continuous import bias, mae, pearson_r, rmse
from scipy import stats


def r2(obs: np.ndarray, pred: np.ndarray) -> float:
    """R² = 1 − SQE/SQT (pode ser negativo se o modelo for pior que a média do observado)."""
    o, p = np.asarray(obs, float), np.asarray(pred, float)
    return float(1 - np.sum((o - p) ** 2) / np.sum((o - o.mean()) ** 2))


def nmb_pct(obs: np.ndarray, pred: np.ndarray) -> float:
    """Viés normalizado, 100·Σ(F−O)/ΣO (%)."""
    o, p = np.asarray(obs, float), np.asarray(pred, float)
    return float(100 * np.sum(p - o) / np.sum(o))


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


def diebold_mariano(
    loss_a: np.ndarray, loss_b: np.ndarray, max_lag: int = 7
) -> tuple[float, float]:
    """Teste de Diebold–Mariano bilateral sobre a diferença das perdas (A − B).

    Estatística positiva: o modelo A tem perda maior (B é melhor). A variância de longo prazo usa o
    núcleo de Bartlett (Newey–West) até ``max_lag`` (as perdas diárias são autocorrelacionadas), com
    a correção de pequenas amostras de Harvey–Leybourne–Newbold (horizonte 1) e distribuição t de
    n−1 graus de liberdade. Os dias são tomados na ordem em que aparecem (os dias sem alvo, ~8%, são
    simplesmente omitidos: aproximação).

    Returns
    -------
    tuple of float
        Estatística DM e p-valor.
    """
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    n = d.size
    dbar = d.mean()
    dc = d - dbar
    lrv = np.sum(dc * dc) / n
    for k in range(1, max_lag + 1):
        lrv += 2 * (1 - k / (max_lag + 1)) * np.sum(dc[k:] * dc[:-k]) / n
    if lrv <= 0:
        return float("nan"), float("nan")
    dm = dbar / np.sqrt(lrv / n) * np.sqrt((n - 1) / n)
    return float(dm), float(2 * stats.t.sf(abs(dm), df=n - 1))


def dm_matrix(losses: dict[str, np.ndarray], max_lag: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Matrizes de estatística DM e de p-valor (linha A contra coluna B) entre modelos."""
    names = list(losses)
    stat = pd.DataFrame(np.nan, index=names, columns=names)
    pval = stat.copy()
    for a in names:
        for b in names:
            if a != b:
                stat.loc[a, b], pval.loc[a, b] = diebold_mariano(losses[a], losses[b], max_lag)
    return stat, pval


def thresholds(cfg: dict[str, Any]) -> list[float]:
    """Limiares das métricas categóricas (OMS 15 µg/m³ e CONAMA 25 µg/m³)."""
    return list(cfg["evaluation"]["thresholds"])


def paired_rmse_diff_ci(
    obs: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    blocks: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
    level: float = 0.95,
) -> tuple[float, float, float]:
    """Diferença de RMSE (A − B) e seu IC por bootstrap em blocos, com os mesmos dias nos dois.

    Reamostrar os mesmos blocos para os dois modelos preserva o pareamento (um dia difícil pesa nos
    dois), o que dá um intervalo bem mais estreito que comparar os IC de cada RMSE. Se o intervalo
    não contém 0, a diferença é distinguível do ruído de amostragem dos dias.

    Returns
    -------
    tuple of float
        Diferença observada, limite inferior e limite superior.
    """
    o, a, b = (np.asarray(v, float) for v in (obs, pred_a, pred_b))
    _, inverse = np.unique(blocks, return_inverse=True)
    groups = [np.flatnonzero(inverse == i) for i in range(inverse.max() + 1)]
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for i in range(n_boot):
        idx = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        out[i] = np.sqrt(np.mean((a[idx] - o[idx]) ** 2)) - np.sqrt(np.mean((b[idx] - o[idx]) ** 2))
    lo, hi = np.quantile(out, [(1 - level) / 2, 1 - (1 - level) / 2])
    diff = np.sqrt(np.mean((a - o) ** 2)) - np.sqrt(np.mean((b - o) ** 2))
    return float(diff), float(lo), float(hi)
