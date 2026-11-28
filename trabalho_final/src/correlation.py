"""Correlação de Pearson e de Spearman: matrizes, incerteza e colinearidade.

Séries diárias de poluentes são fortemente autocorrelacionadas, então o valor-p "ingênuo" (que supõe
``n`` pares independentes) é otimista. Aqui o valor-p é recalculado com o número efetivo de amostras
(Bartlett) e a incerteza vem de um bootstrap em blocos de dias vizinhos.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import stats

METHODS = ("pearson", "spearman")


def _check(method: str) -> None:
    if method not in METHODS:
        raise ValueError(f"método desconhecido: {method!r}; use um de {METHODS}")


def effective_n(x: Sequence[float], y: Sequence[float]) -> float:
    """Nº efetivo de pares independentes de duas séries autocorrelacionadas (Bartlett, 1935).

    ``n_eff = n · (1 − r₁ˣ r₁ʸ) / (1 + r₁ˣ r₁ʸ)``, com ``r₁`` a autocorrelação de lag 1 de cada
    série.
    Fica entre 3 e ``n``: séries independentes mantêm ``n``; séries muito persistentes encolhem.
    """
    a, b = np.asarray(x, float), np.asarray(y, float)
    n = len(a)
    prod = np.corrcoef(a[:-1], a[1:])[0, 1] * np.corrcoef(b[:-1], b[1:])[0, 1]
    return float(min(max(n * (1 - prod) / (1 + prod), 3.0), n)) if prod > -1 else float(n)


def p_value(r: float, n_eff: float) -> float:
    """Valor-p bilateral de ``H0: ρ = 0`` (estatística t com ``n_eff − 2`` graus de liberdade)."""
    if abs(r) >= 1:
        return 0.0
    t = r * np.sqrt((n_eff - 2) / (1 - r**2))
    return float(2 * stats.t.sf(abs(t), df=n_eff - 2))


def corr_matrix(df: pd.DataFrame, method: str) -> pd.DataFrame:
    """Matriz de correlação (pares completos)."""
    _check(method)
    return df.corr(method=method)  # type: ignore[arg-type]


def pair_table(df: pd.DataFrame, method: str) -> pd.DataFrame:
    """Todos os pares (triângulo superior): coeficiente, n, n efetivo e valores-p.

    Traz o valor-p ingênuo e o ajustado.

    O valor-p "ajustado" usa ``n_eff``; é o que deve ser lido, o ingênuo só mostra o quanto engana.
    """
    _check(method)
    func = stats.pearsonr if method == "pearson" else stats.spearmanr
    rows = []
    cols = list(df.columns)
    for i, a in enumerate(cols):
        for b in cols[i + 1 :]:
            pair = df[[a, b]].dropna()
            r, p_naive = func(pair[a], pair[b])
            n_eff = effective_n(pair[a], pair[b])
            rows.append(
                {
                    "variável A": a,
                    "variável B": b,
                    "coef": float(r),
                    "n": len(pair),
                    "n_efetivo": n_eff,
                    "p ingênuo": float(p_naive),
                    "p ajustado": p_value(float(r), n_eff),
                }
            )
    out = pd.DataFrame(rows)
    return out.reindex(out["coef"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def pair_series(df: pd.DataFrame, method: str) -> pd.Series:
    """Coeficiente de cada par, indexado por ``"A × B"`` (para comparar variantes lado a lado)."""
    table = pair_table(df, method)
    index = [f"{a} × {b}" for a, b in zip(table["variável A"], table["variável B"], strict=True)]
    return pd.Series(table["coef"].to_numpy(), index=index, name=method)


def ref_table(df: pd.DataFrame, ref: str, method: str) -> pd.DataFrame:
    """Correlação de cada coluna com ``ref`` (ex.: a estação), ordenada por |coeficiente|."""
    pairs = pair_table(df, method)
    sel = pairs[(pairs["variável A"] == ref) | (pairs["variável B"] == ref)].copy()
    sel["variável"] = np.where(sel["variável A"] == ref, sel["variável B"], sel["variável A"])
    return sel.drop(columns=["variável A", "variável B"]).set_index("variável")


def _rank(a: np.ndarray) -> np.ndarray:
    return stats.rankdata(a, axis=0)


def bootstrap_corr_ci(
    df: pd.DataFrame,
    method: str,
    block_days: int = 7,
    n_boot: int = 1000,
    seed: int = 42,
    level: float = 0.95,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Matrizes dos limites inferior e superior do IC por bootstrap em blocos de dias.

    Reamostra blocos inteiros de dias vizinhos com reposição (preserva a autocorrelação) e recalcula
    a matriz de correlação; Spearman reordena (ranks) dentro de cada reamostra. As linhas devem
    estar
    em ordem cronológica e sem lacunas de NaN.
    """
    _check(method)
    values = df.dropna().to_numpy(dtype=float)
    n = len(values)
    block_id = np.arange(n) // block_days
    groups = [np.flatnonzero(block_id == b) for b in range(block_id.max() + 1)]
    rng = np.random.default_rng(seed)
    p = values.shape[1]
    draws = np.empty((n_boot, p, p))
    for k in range(n_boot):
        idx = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        sample = values[idx]
        draws[k] = np.corrcoef(_rank(sample) if method == "spearman" else sample, rowvar=False)
    alpha = (1 - level) / 2
    lo, hi = np.nanquantile(draws, [alpha, 1 - alpha], axis=0)
    cols = df.columns
    return pd.DataFrame(lo, index=cols, columns=cols), pd.DataFrame(hi, index=cols, columns=cols)


def vif(df: pd.DataFrame) -> pd.Series:
    """Fator de inflação da variância de cada coluna (diagonal da inversa da matriz de correlação).

    1 = sem colinearidade; > 5 (ou 10) indica que a coluna é quase combinação linear das demais.
    """
    corr = df.dropna().corr().to_numpy()
    return pd.Series(np.diag(np.linalg.pinv(corr)), index=df.columns, name="VIF")


def corr_by_group(
    df: pd.DataFrame, ref: str, groups: pd.Index | pd.Series | np.ndarray, method: str
) -> pd.DataFrame:
    """Correlação de ``ref`` com cada outra coluna, por grupo (linhas: grupo; colunas: variável)."""
    _check(method)
    keys = np.asarray(groups)
    out = {}
    for key in pd.unique(keys):
        sub = df.loc[keys == key]
        out[key] = sub.corr(method=method)[ref].drop(ref)  # type: ignore[arg-type]
    return pd.DataFrame(out).T.sort_index()
