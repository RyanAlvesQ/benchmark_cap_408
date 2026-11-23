"""Espaços de busca e execução retomável dos estudos Optuna (um SQLite por modelo)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from typing import Any

import optuna
from optuna.trial import FixedTrial, Trial, TrialState

from src.config import resolve
from src.nn import ACTIVATIONS, OPTIMIZERS, SCHEDULERS

optuna.logging.set_verbosity(optuna.logging.WARNING)

_DONE = (TrialState.COMPLETE, TrialState.PRUNED, TrialState.FAIL)


def make_study(
    cfg: dict[str, Any], name: str, pruner: optuna.pruners.BasePruner | None = None
) -> optuna.Study:
    """Estudo em ``results/optuna/<name>_<study_tag>.db`` (TPE, MedianPruner); retomável.

    O ``study_tag`` do ``config.yaml`` identifica a formulação: trocar entradas, alvo ou blocos
    exige um tag novo, senão o estudo retomaria trials ajustados em outro problema.

    Trava: o estudo guarda uma impressão digital do espaço de busca (``search_space.<name>``). Se um
    estudo existente tiver sido criado com outro espaço (ou sem a impressão digital), a função para
    com erro em vez de misturar trials de espaços diferentes.
    """
    folder = resolve(cfg, "results") / "optuna"
    folder.mkdir(parents=True, exist_ok=True)
    full = f"{name}_{cfg['optuna']['study_tag']}"
    space = json.dumps(cfg.get("search_space", {}).get(name), sort_keys=True, default=str)
    sha = hashlib.sha256(space.encode()).hexdigest()[:12]
    study = optuna.create_study(
        study_name=full,
        storage=f"sqlite:///{(folder / f'{full}.db').as_posix()}",
        sampler=optuna.samplers.TPESampler(seed=cfg["project"]["seed"]),
        pruner=pruner or optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=10),
        direction="minimize",
        load_if_exists=True,
    )
    old = study.user_attrs.get("search_space_sha")
    if old is None and study.trials:
        raise ValueError(f"estudo {full} tem trials sem impressão digital do espaço: troque o tag")
    if old is not None and old != sha:
        raise ValueError(f"estudo {full} foi criado com outro espaço de busca: troque o study_tag")
    if old is None:
        study.set_user_attr("search_space_sha", sha)
    return study


def run_study(
    study: optuna.Study,
    objective: Callable[[Trial], float],
    n_trials: int,
    timeout: float | None = None,
    show_progress_bar: bool = False,
) -> int:
    """Completa o estudo até ``n_trials`` terminados (reexecutar não duplica); devolve o nº novo."""
    todo = n_trials - sum(t.state in _DONE for t in study.trials)
    if todo > 0:
        study.optimize(
            objective, n_trials=todo, timeout=timeout, show_progress_bar=show_progress_bar
        )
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
    """MLP simples: camadas, neurônios, ativação, dropout, σ inicial, lr, weight decay e lote.

    Intervalos do ``config.yaml``, todos amostrados em escala **linear**. Fixos: otimizador Adam,
    sem normalização dentro da rede (as entradas já chegam padronizadas pelo ``StandardScaler``)
    e sem scheduler (lr constante). Cada camada escolhe seu nº de neurônios na lista.
    """
    n_layers = t.suggest_int("n_layers", 1, space["max_layers"])
    units = [t.suggest_categorical(f"units_{k}", list(space["units"])) for k in range(n_layers)]
    return {
        "units": units,
        "activation": t.suggest_categorical("activation", list(space["activations"])),
        "dropout": t.suggest_float("dropout", *space["dropout"]),
        "norm": "none",
        "init_std": t.suggest_float("init_std", *space["init_std"]),  # pesos iniciais próximos de 0
        "optimizer": "Adam",
        "lr": t.suggest_float("lr", *space["lr"]),
        "weight_decay": t.suggest_float("weight_decay", *space["weight_decay"]),
        "batch_size": t.suggest_categorical("batch_size", list(space["batch_size"])),
        "scheduler": "none",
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
