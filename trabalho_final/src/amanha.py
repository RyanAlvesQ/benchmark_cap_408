"""Previsão do dia seguinte (notebooks v2): MLP e XGBoost com a reanálise de t e t-1.

O alvo é o MP2,5 da estação de Congonhas no dia D (= t+1). As entradas são os poluentes do SISAM em
D-1 (hoje, t) e D-2 (ontem, t-1): em relação ao dia alvo, ``lag1`` e ``lag2``. O mesmo dia D (``lag0``) e
dias futuros nunca entram, nem defasagens da estação. Todo o resto (divisão por anos, seleção por Spearman
só em 2011–2023, escala só no treino, Optuna, seeds, PM10 fora) é o protocolo dos notebooks 05 e 07.

A data de cada linha é a do dia alvo, então ``split_bounds`` (treino 2011–2020, validação 2021–2023, teste
2024) continua valendo sem mudança: os alvos de 2024 nunca são vistos antes do teste. As entradas do
primeiro dia de 2024 são de 30 e 31/12/2023, o que é passado, não vazamento.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from torch import nn

from src.data import split_bounds
from src.mlp_sisam import (
    DEVICE,
    MLP,
    TARGET,
    _loader,
    feature_names,
    set_seed,
    spearman_ranking,
    train_one_model,
)


def config_amanha(cfg: dict[str, Any]) -> dict[str, Any]:
    """Cópia do config para o v2: lags de ``amanha.lags`` e resultados em ``<results>/<subdir>``."""
    out = copy.deepcopy(cfg)
    lags = list(out["amanha"]["lags"])
    assert lags and all(lag >= 1 for lag in lags), "v2 prevê o dia seguinte: lag 0 (mesmo dia do alvo) é proibido"
    out["mlp_sisam"]["lags"] = lags
    out["paths"]["results"] = f"{out['paths']['results']}/{out['amanha']['results_subdir']}"
    return out


def t_label(feature: str) -> str:
    """Rótulo legível: ``PM2.5_sisam_lag1`` -> ``PM2.5 (t)``; ``..._lag2`` -> ``PM2.5 (t-1)``."""
    name, lag = feature.split("_sisam_lag")
    return f"{name} (t)" if lag == "1" else f"{name} (t-{int(lag) - 1})"


def mlp_cv(
    cfg: dict[str, Any], df: pd.DataFrame, features: list[str], bp: dict[str, Any]
) -> pd.DataFrame:
    """``TimeSeriesSplit`` sobre treino + validação com os melhores hiperparâmetros da MLP."""
    p, seed = cfg["mlp_sisam"], cfg["project"]["seed"]
    b = split_bounds(cfg)
    d = df[["Date", TARGET, *features]].dropna()
    tv = d[(d["Date"] >= b["train"][0]) & (d["Date"] <= b["val"][1])].reset_index(drop=True)
    x, y = tv[features].to_numpy(), tv[[TARGET]].to_numpy()
    rows = []
    for i, (ti, vi) in enumerate(TimeSeriesSplit(p["cv_splits"]).split(x), 1):
        sc = StandardScaler()
        x_tr, x_va = sc.fit_transform(x[ti]), sc.transform(x[vi])
        set_seed(seed + i)
        m = MLP(
            x_tr.shape[1], [bp["hidden_size"]] * bp["n_layers"], bp["dropout"], bp["activation"], bp.get("init_std")
        ).to(DEVICE)
        opt = torch.optim.Adam(m.parameters(), lr=bp["lr"], weight_decay=bp["weight_decay"])
        m, _, _ = train_one_model(
            m, opt, nn.MSELoss(), _loader(x_tr, y[ti], bp["batch_size"]), _loader(x_va, y[vi], bp["batch_size"]),
            p["final_epochs"], p["final_patience"],
        )  # fmt: skip
        m.eval()
        with torch.no_grad():
            pr = m(torch.tensor(x_va, dtype=torch.float32).to(DEVICE)).cpu().numpy().ravel()
        yv = y[vi].ravel()
        rows.append(
            {
                "fold": i,
                "validação": f"{tv['Date'].iloc[vi[0]].date()} a {tv['Date'].iloc[vi[-1]].date()}",
                "RMSE": float(np.sqrt(mean_squared_error(yv, pr))),
                "MAE": float(mean_absolute_error(yv, pr)),
                "R2": float(r2_score(yv, pr)),
            }
        )
    return pd.DataFrame(rows).set_index("fold")


def baselines_2024(cfg: dict[str, Any], df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Referências para 2024 (366 dias): persistência e regressão linear (ajustada só em 2011–2020).

    A persistência (estação de ontem como previsão de hoje) usa o valor da estação **só como referência
    de comparação**, nunca como entrada de modelo. As regressões usam as mesmas entradas dos modelos
    (``features``) e só o PM2,5 da reanálise (lags do v2).
    """
    b = split_bounds(cfg)
    lags = cfg["mlp_sisam"]["lags"]
    pm_only = [f"PM2.5_sisam_lag{lag}" for lag in lags]
    d = df.copy()
    d["persistencia"] = d[TARGET].shift(1)
    out = d[(d["Date"] >= b["test"][0]) & (d["Date"] <= b["test"][1])][["Date", TARGET, "persistencia"]].copy()
    train = d[(d["Date"] >= b["train"][0]) & (d["Date"] <= b["train"][1])]
    for name, cols in (("linear_pm25", pm_only), ("linear_entradas", features)):
        tr = train[[TARGET, *cols]].dropna()
        lin = LinearRegression().fit(tr[cols].to_numpy(), tr[TARGET].to_numpy())
        out[name] = lin.predict(d.loc[out.index, cols].to_numpy())
    return out.reset_index(drop=True)


def top_pollutants(rank: pd.DataFrame, k: int) -> list[str]:
    """Os ``k`` poluentes de maior |ρ| (melhor de seus lags), na ordem do ranking de Spearman."""
    out: list[str] = []
    for feature in rank.index:
        name = feature.split("_sisam_lag")[0]
        if name not in out:
            out.append(name)
        if len(out) == k:
            break
    return out


def save_predictions(res: dict[str, Any], path: Any) -> pd.DataFrame:
    """Grava as previsões de 2024 (366 dias): estação, média das seeds e uma coluna por seed."""
    preds = np.asarray(res["preds_2024"], float).reshape(len(res["obs_2024"]), -1)
    seeds = sorted(res["seeds"].index)
    out = pd.DataFrame({"Date": pd.to_datetime(res["dates_2024"]).to_numpy(), "PM2.5_true": res["obs_2024"]})
    out["PM2.5_pred_conjunto"] = preds.mean(axis=1)
    for j, s in enumerate(seeds):
        out[f"seed_{s}"] = preds[:, j]
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return out


def input_sets(cfg: dict[str, Any], df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Ranking de Spearman (só 2011–2023, sem o PM10) e os dois conjuntos de entradas do v2.

    - ``top4_t_tm1`` (principal): os 4 poluentes de maior |ρ| em **t e t-1** (8 entradas).
    - ``top4_feat``: as 4 features de maior |ρ|, regra literal do notebook 05 (4 entradas; na prática, só t).
    """
    rank = spearman_ranking(cfg, df)
    k = cfg["mlp_sisam"]["top_k"]
    pols = top_pollutants(rank, k)
    return rank, {
        "top4_t_tm1": feature_names(pols, cfg["mlp_sisam"]["lags"]),
        "top4_feat": list(rank.index[:k]),
    }
