"""Estatísticas descritivas usadas na EDA."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde


def kde_mode(x: pd.Series) -> float:
    """Moda de uma variável contínua: pico da densidade estimada por KDE gaussiana.

    Em variáveis contínuas quase nenhum valor se repete, então a moda "exata" não existe.
    O pico da KDE (largura de banda de Scott) é uma estimativa suave e não depende da
    escolha das caixas de um histograma.
    """
    v = x.dropna().to_numpy(dtype=float)
    if v.size == 0:
        return float("nan")
    if v.size < 3 or np.ptp(v) == 0:
        return float(v[0])
    grid = np.linspace(v.min(), v.max(), 512)
    return float(grid[np.argmax(gaussian_kde(v)(grid))])


def describe(x: pd.Series) -> pd.Series:
    """n, média, mediana, moda (KDE), mín, máx, desvio-padrão, Q1, Q3, assimetria, curtose.

    Curtose em excesso (Fisher): 0 para a normal.
    """
    v = x.dropna()
    return pd.Series(
        {
            "n": float(v.size),
            "média": v.mean(),
            "mediana": v.median(),
            "moda_kde": kde_mode(v),
            "mín": v.min(),
            "máx": v.max(),
            "desvio": v.std(),
            "Q1": v.quantile(0.25),
            "Q3": v.quantile(0.75),
            "assimetria": v.skew(),
            "curtose": v.kurt(),
        }
    )


def describe_by(x: pd.Series, by: pd.Index | pd.Series | Sequence[object]) -> pd.DataFrame:
    """``describe`` por grupo (ex.: ano). Uma linha por grupo."""
    return x.groupby(by).apply(describe).unstack()


def pct_missing(df: pd.DataFrame, by: pd.Index | pd.Series | Sequence[object]) -> pd.DataFrame:
    """% de NaN por coluna e grupo."""
    return df.isna().groupby(by).mean().mul(100)


def iqr_fences(x: pd.Series, k: float = 1.5) -> tuple[float, float]:
    """Limites de Tukey ``[Q1 - k·IQR, Q3 + k·IQR]``."""
    q1, q3 = x.quantile(0.25), x.quantile(0.75)
    return float(q1 - k * (q3 - q1)), float(q3 + k * (q3 - q1))


def autocorr_table(x: pd.Series, lags: Sequence[int]) -> pd.DataFrame:
    """Autocorrelação de Pearson e de Spearman nas defasagens ``lags`` (pares completos)."""
    rows = {k: {m: x.corr(x.shift(k), method=m) for m in ("pearson", "spearman")} for k in lags}
    return pd.DataFrame(rows).T.rename_axis("defasagem (dias)")


def longest_run(x: pd.Series) -> tuple[int, pd.Timestamp | None]:
    """Maior sequência de valores idênticos consecutivos (sensor travado?) e onde ela termina."""
    v = x.dropna()
    if v.empty:
        return 0, None
    run_id = (v != v.shift()).cumsum()
    sizes = v.groupby(run_id).size()
    best = sizes.idxmax()
    return int(sizes.max()), v.index[run_id == best][-1]
