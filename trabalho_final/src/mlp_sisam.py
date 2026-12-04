"""MLP com lag (SISAM -> Congonhas) em funções, para a ablação das entradas (notebook 06).

Repete os passos e o protocolo do notebook 05 (lags, divisão por anos, StandardScaler só no
treino, MSE, Adam, early stopping, janelas deslizantes, Optuna com semente por trial, pesos iniciais
próximos de zero) para comparar conjuntos de entradas sob as mesmas regras. O controle do
notebook 06 verifica a equivalência com o 05. As janelas e a seleção de folds também servem ao
XGBoost (notebook 07).
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import optuna
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import resolve
from src.data import split_bounds, write_processed

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TARGET = "PM2.5_estacao"
RENAME = {
    "rea_pm2_5": "PM2.5_sisam",
    "rea_pm10": "PM10_sisam",
    "rea_o3": "O3_sisam",
    "rea_no2": "NO2_sisam",
    "rea_co": "CO_sisam",
    "rea_so2": "SO2_sisam",
}
POLLUTANTS = [c.removesuffix("_sisam") for c in RENAME.values()]
_STUDY_KEYS = (
    "lags",
    "warmup_months",
    "val_window_months",
    "step_months",
    "n_eval_folds",
    "max_layers",
    "hidden_sizes",
    "batch_sizes",
    "init_std",
    "tune_epochs",
    "tune_patience",
)


def set_seed(seed: int) -> None:
    """Fixa as sementes de random, numpy e torch."""
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 (semente global, como no notebook-base)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def feature_names(pollutants: list[str], lags: list[int]) -> list[str]:
    """Nomes das colunas de lag, por exemplo ``["PM2.5_sisam_lag0", "PM2.5_sisam_lag1"]``."""
    return [f"{p}_sisam_lag{lag}" for p in pollutants for lag in lags]


def load_frame(cfg: dict[str, Any]) -> pd.DataFrame:
    """Reanálise diária (SP) e alvo (Congonhas) com os lags de todos os poluentes, por data."""
    csv = resolve(cfg, "processed") / "pm25_congonhas_diario.csv"
    if not csv.exists():
        write_processed(cfg)
    df = pd.read_csv(csv, parse_dates=["data"]).rename(columns=RENAME)
    df = df.rename(columns={"data": "Date", "obs_pm2_5": TARGET}).sort_values("Date")
    df = df[["Date", *RENAME.values(), TARGET]].reset_index(drop=True)
    lags = cfg["mlp_sisam"]["lags"]
    assert all(lag >= 0 for lag in lags), "lag negativo = reanálise de dia futuro: proibido"
    for p in POLLUTANTS:
        for lag in lags:
            df[f"{p}_sisam_lag{lag}"] = df[f"{p}_sisam"].shift(lag)
    return df


def excluded_inputs(cfg: dict[str, Any]) -> list[str]:
    """Poluentes que nunca entram como entrada (``mlp_sisam.exclude_inputs``; hoje, o PM10).

    O PM2,5 é parte do PM10 e, na reanálise, o PM10 é cópia do PM2,5: como entrada seria redundante.
    Continuam valendo nas análises de correlação.
    """
    return list(cfg["mlp_sisam"].get("exclude_inputs", []))


def check_inputs(cfg: dict[str, Any], features: list[str]) -> None:
    """Falha se alguma entrada for de um poluente excluído (guarda contra o PM10 voltar às entradas)."""
    banned = excluded_inputs(cfg)
    bad = [f for f in features if f.split("_sisam")[0] in banned]
    if bad:
        raise ValueError(f"entradas proibidas (exclude_inputs = {banned}): {bad}")


def spearman_ranking(
    cfg: dict[str, Any], df: pd.DataFrame, exclude: list[str] | None = None
) -> pd.DataFrame:
    """Candidatas ordenadas por |ρ| de Spearman com o alvo, só em treino + validação (2011–2023).

    Mesmo passo do notebook 05 (e do base). ``exclude`` lista poluentes fora da disputa; por padrão
    (``None``) são os de ``mlp_sisam.exclude_inputs``, de modo que o ranking só traz entradas válidas.
    """
    if exclude is None:
        exclude = excluded_inputs(cfg)
    b = split_bounds(cfg)
    lags = cfg["mlp_sisam"]["lags"]
    cands = feature_names([p for p in POLLUTANTS if p not in exclude], lags)
    tv = df[(df["Date"] >= b["train"][0]) & (df["Date"] <= b["val"][1]) & df[TARGET].notna()]
    rows = {c: spearmanr(tv[TARGET].to_numpy(), tv[c].to_numpy())[0] for c in cands}
    out = pd.Series(rows, name="rho").to_frame()
    return out.sort_values("rho", key=np.abs, ascending=False)


class MLP(nn.Module):
    """Rede feedforward: camadas ocultas iguais, ativação e dropout; pesos ~ N(0, init_std²)."""

    ACTIVATIONS: dict[str, Callable[[], nn.Module]] = {
        "relu": nn.ReLU,
        "tanh": nn.Tanh,
        "leaky_relu": nn.LeakyReLU,
        "elu": nn.ELU,
        "gelu": nn.GELU,
        "silu": nn.SiLU,
        "selu": nn.SELU,
    }

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int],
        dropout: float = 0.0,
        activation_name: str = "relu",
        init_std: float | None = None,
    ) -> None:
        super().__init__()
        act = self.ACTIVATIONS[activation_name]()
        layers: list[nn.Module] = []
        prev = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), act]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.model = nn.Sequential(*layers)
        if init_std is not None:  # pesos iniciais próximos de zero e vieses nulos
            for m in self.model:
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, mean=0.0, std=init_std)
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def train_one_model(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    n_epochs: int,
    patience: int,
) -> tuple[nn.Module, dict[str, Any], float]:
    """Treina com early stopping no MSE de validação e devolve o melhor modelo (como no base)."""
    model.to(DEVICE)
    best, best_state, bad = float("inf"), None, 0
    hist: dict[str, Any] = {"train_loss": [], "val_loss": [], "best_epoch": 0}
    for epoch in range(n_epochs):
        model.train()
        losses = []
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb.to(DEVICE)), yb.to(DEVICE))
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            vl = [criterion(model(xb.to(DEVICE)), yb.to(DEVICE)).item() for xb, yb in val_loader]
        train_loss = float(np.mean(losses)) if losses else 0.0
        val_loss = float(np.mean(vl)) if vl else 0.0
        hist["train_loss"].append(train_loss)
        hist["val_loss"].append(val_loss)
        if val_loss < best - 1e-8:
            best = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
            hist["best_epoch"] = epoch + 1
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, hist, best


def sliding_time_splits(
    dates_series: pd.Series,
    warmup_months: int = 6,
    val_window_months: int = 1,
    step_months: int = 1,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Janelas de validação deslizantes; o treino é sempre o passado acumulado (sem vazamento)."""
    dates = pd.to_datetime(dates_series).reset_index(drop=True)
    splits = []
    start = dates.iloc[0] + pd.DateOffset(months=warmup_months)
    while start < dates.iloc[-1]:
        end = start + pd.DateOffset(months=val_window_months) - pd.Timedelta(days=1)
        val_idx = np.where((dates >= start) & (dates <= end))[0]
        train_idx = np.where(dates < start)[0]
        if len(val_idx) > 0 and len(train_idx) >= 10:
            splits.append((train_idx, val_idx))
        start += pd.DateOffset(months=step_months)
    return splits


def eval_folds(
    splits: list[tuple[np.ndarray, np.ndarray]],
    dates: pd.Series,
    val_start: pd.Timestamp,
    n: int,
) -> list[int]:
    """Índices de ``n`` folds espaçados com a janela de validação a partir de ``val_start``."""
    dates = pd.to_datetime(dates).reset_index(drop=True)
    in_val = [i for i, (_, v) in enumerate(splits) if dates.iloc[v[0]] >= val_start]
    pick = np.unique(np.linspace(0, len(in_val) - 1, n).round().astype(int))
    return [in_val[i] for i in pick]


def study_name(tag: str, features: list[str], p: dict[str, Any]) -> str:
    """Nome do estudo Optuna com um hash das entradas e do espaço de busca.

    Mudou a entrada ou o espaço de busca? Muda o nome, e um estudo antigo não é reaproveitado.
    """
    payload = json.dumps([features, {k: p[k] for k in _STUDY_KEYS}], sort_keys=True)
    return f"{tag}_{hashlib.md5(payload.encode()).hexdigest()[:8]}"  # noqa: S324 (só um rótulo)


def _loader(x: np.ndarray, y: np.ndarray, batch: int) -> DataLoader:
    ds = TensorDataset(torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32))
    return DataLoader(ds, batch_size=batch, shuffle=False)  # sem embaralhar, como no base


def _rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y, p)))


def run_set(
    cfg: dict[str, Any],
    df: pd.DataFrame,
    features: list[str],
    tag: str,
    log: Callable[[str], None] = print,
    db_name: str = "mlp_sisam_ablacao.db",
) -> dict[str, Any]:
    """Pipeline completa para um conjunto de entradas: Optuna → treino final em várias seeds.

    Devolve hiperparâmetros, MSE de validação do Optuna, métricas por seed (validação e teste) e as
    previsões dos 366 dias de 2024 (``[366, n_seeds]``). Nada do teste participa de escolhas.
    """
    check_inputs(cfg, features)
    p = cfg["mlp_sisam"]
    seed = cfg["project"]["seed"]
    b = split_bounds(cfg)
    d = df[["Date", TARGET, *features]].dropna().reset_index(drop=True)

    def block(lo_hi: tuple[pd.Timestamp, pd.Timestamp]) -> pd.DataFrame:
        return d[(d["Date"] >= lo_hi[0]) & (d["Date"] <= lo_hi[1])].reset_index(drop=True)

    tr, va, te = block(b["train"]), block(b["val"]), block(b["test"])
    tv = block((b["train"][0], b["val"][1]))
    x_tv, y_tv = tv[features].to_numpy(), tv[[TARGET]].to_numpy()
    d24 = df[(df["Date"] >= b["test"][0]) & (df["Date"] <= b["test"][1])].reset_index(drop=True)

    splits = sliding_time_splits(
        tv["Date"], p["warmup_months"], p["val_window_months"], p["step_months"]
    )
    folds = eval_folds(splits, tv["Date"], b["val"][0], p["n_eval_folds"])

    def objective(trial: optuna.Trial) -> float:
        n_layers = trial.suggest_int("n_layers", 1, p["max_layers"])
        hidden = trial.suggest_categorical("hidden_size", p["hidden_sizes"])
        lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
        wd = trial.suggest_float("weight_decay", 1e-8, 1e-3, log=True)
        batch = trial.suggest_categorical("batch_size", p["batch_sizes"])
        drop = trial.suggest_float("dropout", 0.0, 0.5)
        act = trial.suggest_categorical("activation", list(MLP.ACTIVATIONS))
        init = None
        if p["init_std"]:
            init = trial.suggest_float("init_std", p["init_std"][0], p["init_std"][1], log=True)
        scores = []
        for step, fold in enumerate(folds):
            ti, vi = splits[fold]
            sc = StandardScaler()
            x_tr = sc.fit_transform(x_tv[ti])
            x_va = sc.transform(x_tv[vi])
            set_seed(seed + trial.number)
            m = MLP(x_tr.shape[1], [hidden] * n_layers, drop, act, init).to(DEVICE)
            opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=wd)
            _, _, best = train_one_model(
                m,
                opt,
                nn.MSELoss(),
                _loader(x_tr, y_tv[ti], batch),
                _loader(x_va, y_tv[vi], batch),
                p["tune_epochs"],
                p["tune_patience"],
            )
            scores.append(best)
            trial.report(float(np.mean(scores)), step)
            if trial.should_prune():
                raise optuna.TrialPruned
        return float(np.mean(scores))

    db_dir = resolve(cfg, "results") / "optuna"
    db_dir.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(
        study_name=study_name(tag, features, p),
        storage=f"sqlite:///{(db_dir / db_name).as_posix()}",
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

    bp = study.best_params
    sc = StandardScaler()
    x_tr = sc.fit_transform(tr[features].to_numpy())
    x_va = sc.transform(va[features].to_numpy())
    x_te = sc.transform(te[features].to_numpy())
    x_24 = torch.tensor(sc.transform(d24[features].to_numpy()), dtype=torch.float32)
    rows, preds = [], []
    for s in range(p["n_seeds"]):
        set_seed(seed + s)
        m = MLP(
            x_tr.shape[1],
            [bp["hidden_size"]] * bp["n_layers"],
            bp["dropout"],
            bp["activation"],
            bp.get("init_std"),
        ).to(DEVICE)
        opt = torch.optim.Adam(m.parameters(), lr=bp["lr"], weight_decay=bp["weight_decay"])
        m, hist, best = train_one_model(
            m,
            opt,
            nn.MSELoss(),
            _loader(x_tr, tr[[TARGET]].to_numpy(), bp["batch_size"]),
            _loader(x_va, va[[TARGET]].to_numpy(), bp["batch_size"]),
            p["final_epochs"],
            p["final_patience"],
        )
        m.eval()
        with torch.no_grad():
            p_va = m(torch.tensor(x_va, dtype=torch.float32).to(DEVICE)).cpu().numpy().ravel()
            p_te = m(torch.tensor(x_te, dtype=torch.float32).to(DEVICE)).cpu().numpy().ravel()
            p_24 = m(x_24.to(DEVICE)).cpu().numpy().ravel()
        y_te = te[TARGET].to_numpy()
        preds.append(p_24)
        rows.append(
            {
                "seed": seed + s,
                "melhor época": hist["best_epoch"],
                "RMSE val": _rmse(va[TARGET].to_numpy(), p_va),
                "RMSE teste": _rmse(y_te, p_te),
                "MAE teste": float(mean_absolute_error(y_te, p_te)),
                "R2 teste": float(r2_score(y_te, p_te)),
                "viés teste": float(np.mean(p_te - y_te)),
            }
        )
    return {
        "tag": tag,
        "features": features,
        "best_params": bp,
        "optuna_mse_val": float(study.best_value),
        "n_trials": len(study.trials),
        "seeds": pd.DataFrame(rows).set_index("seed"),
        "dates_2024": pd.to_datetime(d24["Date"]),
        "obs_2024": d24[TARGET].to_numpy(),
        "preds_2024": np.column_stack(preds),
    }
