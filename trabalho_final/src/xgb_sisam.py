"""XGBoost (SISAM -> Congonhas) com o protocolo da MLP do notebook 05 (notebook 07).

Iguais à MLP: dados, lags, divisão por anos, seleção por Spearman, janelas deslizantes do
Optuna (bloco ``mlp_sisam`` do ``config.yaml``), ``TimeSeriesSplit``, treino final só no bloco de
treino com early stopping na validação, e seeds. Diferenças: sem escala (árvores não dependem
da escala das entradas) e early stopping pelo nº de árvores, não por épocas.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor

from src.config import resolve
from src.data import split_bounds
from src.mlp_sisam import TARGET, check_inputs, eval_folds, sliding_time_splits

_STUDY_KEYS = ("n_estimators", "early_stopping", "max_depth", "learning_rate")
_WINDOW_KEYS = ("lags", "warmup_months", "val_window_months", "step_months", "n_eval_folds")


def suggest_params(trial: optuna.Trial, p: dict[str, Any]) -> dict[str, Any]:
    """Espaço de busca do XGBoost (limites de profundidade e de taxa no ``config.yaml``)."""
    return {
        "max_depth": trial.suggest_int("max_depth", *p["max_depth"]),
        "learning_rate": trial.suggest_float("learning_rate", *p["learning_rate"], log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 50, log=True),
        "gamma": trial.suggest_float("gamma", 1e-8, 10.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
    }


def fit(
    params: dict[str, Any],
    p: dict[str, Any],
    seed: int,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
) -> XGBRegressor:
    """Ajusta com early stopping no RMSE de validação; ``predict`` usa a melhor iteração."""
    model = XGBRegressor(
        n_estimators=p["n_estimators"],
        early_stopping_rounds=p["early_stopping"],
        objective="reg:squarederror",
        eval_metric="rmse",
        tree_method="hist",
        n_jobs=p["n_jobs"],
        random_state=seed,
        **params,
    )
    model.fit(x_tr, y_tr, eval_set=[(x_va, y_va)], verbose=False)
    return model


def blocks(cfg: dict[str, Any], df: pd.DataFrame, features: list[str]) -> dict[str, pd.DataFrame]:
    """Treino, validação, teste, treino + validação (dias com alvo) e 2024 inteiro (366 dias)."""
    check_inputs(cfg, features)  # o PM10 nunca entra (cópia do PM2,5)
    b = split_bounds(cfg)
    d = df[["Date", TARGET, *features]].dropna().reset_index(drop=True)

    def sel(frame: pd.DataFrame, lo: pd.Timestamp, hi: pd.Timestamp) -> pd.DataFrame:
        return frame[(frame["Date"] >= lo) & (frame["Date"] <= hi)].reset_index(drop=True)

    return {
        "train": sel(d, *b["train"]),
        "val": sel(d, *b["val"]),
        "test": sel(d, *b["test"]),
        "trainval": sel(d, b["train"][0], b["val"][1]),
        "2024": sel(df[["Date", TARGET, *features]], *b["test"]),
    }


def study_name(tag: str, features: list[str], cfg: dict[str, Any]) -> str:
    """Nome do estudo com hash das entradas, do espaço de busca e das janelas (nada é reaproveitado
    se algum deles mudar)."""
    p, w = cfg["xgb_sisam"], cfg["mlp_sisam"]
    payload = json.dumps(
        [features, {k: p[k] for k in _STUDY_KEYS}, {k: w[k] for k in _WINDOW_KEYS}], sort_keys=True
    )
    return f"{tag}_{hashlib.md5(payload.encode()).hexdigest()[:8]}"  # noqa: S324 (só um rótulo)


def tune(
    cfg: dict[str, Any],
    bl: dict[str, pd.DataFrame],
    features: list[str],
    tag: str,
    log: Callable[[str], None] = print,
) -> optuna.Study:
    """Optuna: MSE médio de validação nas mesmas janelas deslizantes da MLP (2021–2023)."""
    p, w, seed = cfg["xgb_sisam"], cfg["mlp_sisam"], cfg["project"]["seed"]
    tv = bl["trainval"]
    x, y = tv[features].to_numpy(), tv[TARGET].to_numpy()
    splits = sliding_time_splits(
        tv["Date"], w["warmup_months"], w["val_window_months"], w["step_months"]
    )
    folds = eval_folds(splits, tv["Date"], split_bounds(cfg)["val"][0], w["n_eval_folds"])

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, p)
        scores = []
        for step, fold in enumerate(folds):
            ti, vi = splits[fold]
            m = fit(params, p, seed + trial.number, x[ti], y[ti], x[vi], y[vi])
            scores.append(float(mean_squared_error(y[vi], m.predict(x[vi]))))
            trial.report(float(np.mean(scores)), step)
            if trial.should_prune():
                raise optuna.TrialPruned
        return float(np.mean(scores))

    db_dir = resolve(cfg, "results") / "optuna"
    db_dir.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(
        study_name=study_name(tag, features, cfg),
        storage=f"sqlite:///{(db_dir / 'xgb_sisam.db').as_posix()}",
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=2),
        load_if_exists=True,
    )
    done = sum(t.state.name in ("COMPLETE", "PRUNED", "FAIL") for t in study.trials)
    t0 = time.time()
    if p["n_trials"] > done:
        study.optimize(objective, n_trials=p["n_trials"] - done, show_progress_bar=False)
    log(
        f"[{tag}] {len(study.trials)} trials ({(time.time() - t0) / 60:.1f} min); "
        f"MSE val = {study.best_value:.2f}"
    )
    return study


def time_series_cv(
    cfg: dict[str, Any], bl: dict[str, pd.DataFrame], features: list[str], params: dict[str, Any]
) -> pd.DataFrame:
    """``TimeSeriesSplit`` sobre treino + validação, early stopping no bloco de validação do fold
    (como na MLP: métricas levemente otimistas)."""
    p, seed = cfg["xgb_sisam"], cfg["project"]["seed"]
    tv = bl["trainval"]
    x, y = tv[features].to_numpy(), tv[TARGET].to_numpy()
    rows = []
    for i, (ti, vi) in enumerate(TimeSeriesSplit(cfg["mlp_sisam"]["cv_splits"]).split(x), 1):
        m = fit(params, p, seed + i, x[ti], y[ti], x[vi], y[vi])
        pr = m.predict(x[vi])
        rows.append(
            {
                "fold": i,
                "validação": f"{tv['Date'].iloc[vi[0]].date()} a {tv['Date'].iloc[vi[-1]].date()}",
                "árvores": m.best_iteration + 1,
                "RMSE": float(np.sqrt(mean_squared_error(y[vi], pr))),
                "MAE": float(mean_absolute_error(y[vi], pr)),
                "R2": float(r2_score(y[vi], pr)),
            }
        )
    return pd.DataFrame(rows).set_index("fold")


def final_seeds(
    cfg: dict[str, Any], bl: dict[str, pd.DataFrame], features: list[str], params: dict[str, Any]
) -> tuple[pd.DataFrame, np.ndarray, list[XGBRegressor]]:
    """Treino final (2011–2020, early stopping em 2021–2023) em ``n_seeds`` seeds.

    Devolve métricas por seed, previsões dos 366 dias de 2024 (``[366, n_seeds]``) e modelos.
    """
    p, seed = cfg["xgb_sisam"], cfg["project"]["seed"]
    tr, va, te, d24 = bl["train"], bl["val"], bl["test"], bl["2024"]
    y_va, y_te = va[TARGET].to_numpy(), te[TARGET].to_numpy()
    rows, preds, models = [], [], []
    for s in range(cfg["mlp_sisam"]["n_seeds"]):
        m = fit(
            params, p, seed + s, tr[features].to_numpy(), tr[TARGET].to_numpy(),
            va[features].to_numpy(), y_va,
        )  # fmt: skip
        p_va, p_te = m.predict(va[features].to_numpy()), m.predict(te[features].to_numpy())
        preds.append(m.predict(d24[features].to_numpy()))
        models.append(m)
        rows.append(
            {
                "seed": seed + s,
                "árvores": m.best_iteration + 1,
                "RMSE val": float(np.sqrt(mean_squared_error(y_va, p_va))),
                "RMSE teste": float(np.sqrt(mean_squared_error(y_te, p_te))),
                "MAE teste": float(mean_absolute_error(y_te, p_te)),
                "R2 teste": float(r2_score(y_te, p_te)),
                "viés teste": float(np.mean(p_te - y_te)),
            }
        )
    return pd.DataFrame(rows).set_index("seed"), np.column_stack(preds), models


def run(
    cfg: dict[str, Any],
    df: pd.DataFrame,
    features: list[str],
    tag: str,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Pipeline completa para um conjunto de entradas: Optuna → treino final em várias seeds."""
    bl = blocks(cfg, df, features)
    study = tune(cfg, bl, features, tag, log)
    seeds, preds, models = final_seeds(cfg, bl, features, study.best_params)
    return {
        "tag": tag,
        "features": features,
        "best_params": study.best_params,
        "optuna_mse_val": float(study.best_value),
        "n_trials": len(study.trials),
        "seeds": seeds,
        "models": models,
        "dates_2024": pd.to_datetime(bl["2024"]["Date"]),
        "obs_2024": bl["2024"][TARGET].to_numpy(),
        "preds_2024": preds,
    }
