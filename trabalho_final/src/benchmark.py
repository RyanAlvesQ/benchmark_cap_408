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
from src.metrics import block_bootstrap_rmse, evaluate, skill_score, thresholds, week_blocks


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
    As métricas usam apenas os dias com observação e com previsão (a persistência não prevê os dias
    sem obs(t)); a coluna ``n`` registra quantos. Linhas anteriores do mesmo ``model`` são
    substituídas (reexecutar um notebook não duplica). O CSV
    ``results/predictions/<model>_2024.csv`` tem ``obs``, ``pred`` (média das seeds) e uma coluna
    por seed.
    """
    preds = np.asarray(preds, float).reshape(len(obs), -1)
    ok = obs.notna().to_numpy() & np.isfinite(preds).all(axis=1)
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


def load_predictions(cfg: dict[str, Any], model: str, split: str = "2024") -> pd.DataFrame:
    """Previsões de um modelo (``split`` = ``2024`` ou ``val``): ``obs``, ``pred`` e as seeds."""
    path = resolve(cfg, "results") / "predictions" / f"{model}_{split}.csv"
    return pd.read_csv(path, index_col="date", parse_dates=True)


def save_val_predictions(
    cfg: dict[str, Any], model: str, obs: pd.Series, preds: np.ndarray, seeds: list[int]
) -> None:
    """Grava ``results/predictions/<model>_val.csv`` (previsões da validação, modelo do treino)."""
    preds = np.asarray(preds, float).reshape(len(obs), -1)
    folder = resolve(cfg, "results") / "predictions"
    folder.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(preds, index=obs.index, columns=[f"seed_{s}" for s in seeds])
    frame.insert(0, "pred", preds.mean(axis=1))
    frame.insert(0, "obs", obs.to_numpy())
    frame.index.name = "date"
    frame.round(4).to_csv(folder / f"{model}_val.csv")


def comparison_table(
    cfg: dict[str, Any],
    obs: pd.Series,
    preds: dict[str, np.ndarray],
    seed: int,
    refs: tuple[str, ...] = ("persistence", "climatology"),
) -> pd.DataFrame:
    """Compara previsões **nos mesmos dias** (onde o alvo e todas as previsões existem).

    Cada previsão é ``[n]`` ou ``[n, n_seeds]``; as métricas são calculadas por seed e promediadas.
    Inclui o IC 95% do RMSE por bootstrap em blocos de ``block_days`` dias e o skill score (MSE)
    contra cada referência de ``refs`` presente em ``preds``. O nº de dias fica em ``attrs["n"]``.
    """
    o = obs.to_numpy(float)
    mats = {k: np.asarray(v, float).reshape(len(o), -1) for k, v in preds.items()}
    ok = np.isfinite(o)
    for m in mats.values():
        ok &= np.isfinite(m).all(axis=1)
    blocks = week_blocks(obs.index[ok], cfg["evaluation"]["block_days"])
    rows = {}
    for name, m in mats.items():
        row = pd.DataFrame(
            [evaluate(o[ok], m[ok, j], thresholds(cfg)) for j in range(m.shape[1])]
        ).mean()
        lo, hi = block_bootstrap_rmse(o[ok], m[ok], blocks, cfg["evaluation"]["n_boot"], seed)
        row["rmse IC95 inf"], row["rmse IC95 sup"] = lo, hi
        for ref in refs:
            if ref in mats:
                r = mats[ref][ok].mean(axis=1)
                row[f"skill × {ref}"] = float(
                    np.mean([skill_score(o[ok], m[ok, j], r) for j in range(m.shape[1])])
                )
        rows[name] = row
    out = pd.DataFrame(rows).T
    out.attrs["n"] = int(ok.sum())
    return out


def save_best_params(cfg: dict[str, Any], model: str, payload: dict[str, Any]) -> None:
    folder = resolve(cfg, "results") / "best_params"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{model}.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
