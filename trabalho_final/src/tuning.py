"""Espaços de busca e execução retomável dos estudos Optuna (um SQLite por modelo)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import optuna
from optuna.trial import FixedTrial, Trial, TrialState

from src.config import resolve
from src.nn import ACTIVATIONS, NORMS, OPTIMIZERS, SCHEDULERS

optuna.logging.set_verbosity(optuna.logging.WARNING)

_DONE = (TrialState.COMPLETE, TrialState.PRUNED, TrialState.FAIL)


def make_study(cfg: dict[str, Any], name: str) -> optuna.Study:
    """Estudo em ``results/optuna/<name>.db`` (TPE, MedianPruner); retomável."""
    folder = resolve(cfg, "results") / "optuna"
    folder.mkdir(parents=True, exist_ok=True)
    return optuna.create_study(
        study_name=name,
        storage=f"sqlite:///{(folder / f'{name}.db').as_posix()}",
        sampler=optuna.samplers.TPESampler(seed=cfg["project"]["seed"]),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=10),
        direction="minimize",
        load_if_exists=True,
    )


def run_study(
    study: optuna.Study,
    objective: Callable[[Trial], float],
    n_trials: int,
    timeout: float | None = None,
) -> int:
    """Completa o estudo até ``n_trials`` terminados (reexecutar não duplica); devolve o nº novo."""
    todo = n_trials - sum(t.state in _DONE for t in study.trials)
    if todo > 0:
        study.optimize(objective, n_trials=todo, timeout=timeout)
    return max(todo, 0)


def replay(suggest: Callable[[Trial], dict[str, Any]], study: optuna.Study) -> dict[str, Any]:
    """Reconstrói o dicionário de hiperparâmetros do melhor trial."""
    return suggest(FixedTrial(study.best_trial.params))  # type: ignore[arg-type]


# ----------------------------------------------------------------------------------------------
# Espaços de busca (pontos de partida do enunciado)
# ----------------------------------------------------------------------------------------------
def suggest_xgb(t: Trial) -> dict[str, Any]:
    return {
        "max_depth": t.suggest_int("max_depth", 2, 12),
        "learning_rate": t.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "subsample": t.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": t.suggest_float("colsample_bytree", 0.4, 1.0),
        "min_child_weight": t.suggest_int("min_child_weight", 1, 20),
        "gamma": t.suggest_float("gamma", 0.0, 10.0),
        "reg_alpha": t.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": t.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
    }


def _train_common(t: Trial, space: dict[str, Any]) -> dict[str, Any]:
    lo, hi = space["init_std"]
    return {
        "init_std": t.suggest_float("init_std", lo, hi, log=True),  # pesos iniciais próximos de 0
        "optimizer": t.suggest_categorical("optimizer", OPTIMIZERS),
        "lr": t.suggest_float("lr", 1e-5, 1e-2, log=True),
        "weight_decay": t.suggest_float("weight_decay", 1e-8, 1e-2, log=True),
        "batch_size": t.suggest_categorical("batch_size", [16, 32, 64, 128, 256]),
        "scheduler": t.suggest_categorical("scheduler", SCHEDULERS),
    }


def suggest_mlp(t: Trial, space: dict[str, Any]) -> dict[str, Any]:
    """Camadas 1–``max_layers``, neurônios 16–``max_units`` por camada (limites no config)."""
    n_layers = t.suggest_int("n_layers", 1, space["max_layers"])
    return {
        "units": [
            t.suggest_int(f"units_{k}", 16, space["max_units"], log=True) for k in range(n_layers)
        ],
        "activation": t.suggest_categorical("activation", list(ACTIVATIONS)),
        "dropout": t.suggest_float("dropout", 0.0, 0.5),
        "norm": t.suggest_categorical("norm", NORMS),
        **_train_common(t, space),
    }


def suggest_lstm(t: Trial, space: dict[str, Any]) -> dict[str, Any]:
    """Janela fixa em ``data.lstm_lookback`` (não é buscada); demais limites no config."""
    n_head = t.suggest_int("n_head", 0, space["max_head_layers"])
    return {
        "hidden": t.suggest_int("hidden", 16, space["max_hidden"], log=True),
        "n_layers": t.suggest_int("n_layers", 1, space["max_layers"]),
        "bidirectional": t.suggest_categorical("bidirectional", [True, False]),
        "dropout": t.suggest_float("dropout", 0.0, 0.5),
        "head_units": [
            t.suggest_int(f"head_{k}", 16, space["max_head_units"], log=True) for k in range(n_head)
        ],
        "activation": t.suggest_categorical("activation", list(ACTIVATIONS)),
        **_train_common(t, space),
    }
