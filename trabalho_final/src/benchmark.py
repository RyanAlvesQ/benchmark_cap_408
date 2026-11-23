"""Registro dos resultados: ``results/benchmark.csv`` e as previsões de 2024 de cada modelo.

Cada modelo gera previsão para **todos** os dias de 2024 (366); as métricas, porém, só podem ser
calculadas nos dias em que a estação tem dado (337).
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from src.config import resolve
from src.metrics import evaluate, thresholds


def record_test_run(
    cfg: dict[str, Any],
    model: str,
    obs: pd.Series,
    preds: np.ndarray,
    seeds: list[int],
    params: dict[str, Any],
    fit_period: str,
    runtime_s: float,
) -> pd.DataFrame:
    """Avalia ``preds`` em 2024, grava as linhas no benchmark e o CSV de previsões do ano todo.

    Parameters
    ----------
    obs : pandas.Series
        MP2,5 observado em Congonhas nos **366 dias** de 2024 (``NaN`` onde a estação não tem dado).
    preds : numpy.ndarray
        Previsões ``[366, n_seeds]`` (ou ``[366]``), uma coluna por seed.

    Notes
    -----
    As métricas usam apenas os dias com observação. Linhas anteriores do mesmo ``model`` são
    substituídas (reexecutar um notebook não duplica). O CSV
    ``results/predictions/<model>_2024.csv`` tem ``obs``, ``pred`` (média das seeds) e uma coluna
    por seed.
    """
    preds = np.asarray(preds, float).reshape(len(obs), -1)
    ok = obs.notna().to_numpy()
    now = datetime.now().isoformat(timespec="seconds")
    rows = []
    for j, seed in enumerate(seeds):
        row = {"model": model, "seed": seed, "eval_split": "test_2024", "n": int(ok.sum())}
        row |= evaluate(obs.to_numpy()[ok], preds[ok, j], thresholds(cfg))
        row |= {
            "fit_period": fit_period,
            "params": json.dumps(params, ensure_ascii=False, default=str),
            "runtime_s": round(runtime_s, 1),
            "timestamp": now,
        }
        rows.append(row)
    new = pd.DataFrame(rows)

    folder = resolve(cfg, "results")
    (folder / "predictions").mkdir(parents=True, exist_ok=True)
    path = folder / "benchmark.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if not old.empty:
        old = old[old["model"] != model]
    pd.concat([old, new], ignore_index=True).to_csv(path, index=False)

    frame = pd.DataFrame(preds, index=obs.index, columns=[f"seed_{s}" for s in seeds])
    frame.insert(0, "pred", preds.mean(axis=1))
    frame.insert(0, "obs", obs.to_numpy())
    frame.index.name = "date"
    frame.round(4).to_csv(folder / "predictions" / f"{model}_2024.csv")
    return new


def load_benchmark(cfg: dict[str, Any]) -> pd.DataFrame:
    return pd.read_csv(resolve(cfg, "results") / "benchmark.csv")


def load_predictions(cfg: dict[str, Any], model: str) -> pd.DataFrame:
    """Previsões de 2024 de um modelo: ``obs``, ``pred`` (média das seeds) e uma coluna por seed."""
    path = resolve(cfg, "results") / "predictions" / f"{model}_2024.csv"
    return pd.read_csv(path, index_col="date", parse_dates=True)


def save_best_params(cfg: dict[str, Any], model: str, payload: dict[str, Any]) -> None:
    folder = resolve(cfg, "results") / "best_params"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{model}.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
