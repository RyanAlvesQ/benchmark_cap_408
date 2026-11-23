"""Features, blocos de tempo e sequências: o protocolo de dados idêntico para todos os modelos.

Regras (CLAUDE.md, seção 5): entradas só do SISAM (em *t* e defasagens *t*−k, nunca dias futuros)
e do calendário; nenhuma defasagem do ground truth; dias sem alvo não entram.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.data import daily_target, load_cetesb_hourly, load_sisam, split_bounds

DOW = ["seg", "ter", "qua", "qui", "sex", "sáb", "dom"]


def calendar_frame(index: pd.DatetimeIndex, cfg: dict[str, Any]) -> pd.DataFrame:
    """Variáveis de calendário derivadas só da data (sin/cos do dia do ano, dia da semana)."""
    spec = cfg["data"]["calendar_features"]
    out: dict[str, np.ndarray] = {}
    if spec.get("doy") == "sincos":
        angle = 2 * np.pi * (index.day_of_year.to_numpy() - 1) / 365.25
        out["doy_sin"], out["doy_cos"] = np.sin(angle), np.cos(angle)
    if spec.get("dow") == "onehot":
        dow = index.day_of_week.to_numpy()
        for k, name in enumerate(DOW):
            out[f"dow_{name}"] = (dow == k).astype("float64")
    return pd.DataFrame(out, index=index)


def daily_frame(cfg: dict[str, Any], sisam: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por dia do SISAM: variáveis de reanálise escolhidas + calendário."""
    feats = list(cfg["data"]["sisam_features"])
    return sisam[feats].join(calendar_frame(sisam.index, cfg))


def tabular_features(cfg: dict[str, Any], daily: pd.DataFrame) -> pd.DataFrame:
    """Matriz tabular: ``<var>_t`` e ``<var>_t-k`` (defasagens da reanálise) + calendário de *t*."""
    feats = list(cfg["data"]["sisam_features"])
    cols = {}
    for f in feats:
        for k in cfg["data"]["sisam_lags_days"]:
            if k < 0:
                raise ValueError("defasagem negativa = reanálise de dia futuro: proibido")
            cols[f"{f}_t" if k == 0 else f"{f}_t-{k}"] = daily[f].shift(k)
    calendar = [c for c in daily.columns if c not in feats]
    return pd.DataFrame(cols, index=daily.index).join(daily[calendar])


def split_dates(cfg: dict[str, Any], y: pd.Series) -> dict[str, pd.DatetimeIndex]:
    """Datas (com alvo válido) de cada bloco, com ``gap_days`` descartados antes do bloco seguinte.

    - ``train``: treino, sem os últimos ``gap_days`` (antes da validação);
    - ``val``: validação (Optuna e early stopping);
    - ``fit_full``: treino + validação, sem os últimos ``gap_days`` (antes do teste);
    - ``test``: holdout com alvo válido (337 dias), onde as métricas são calculadas;
    - ``test_all``: **todos** os dias de 2024 (366), para os quais cada modelo gera a previsão (as
      entradas do SISAM existem em todos os dias; só a estação tem dias sem dado).
    """
    b = split_bounds(cfg)
    gap = pd.Timedelta(days=cfg["split"]["gap_days"])
    valid = y.dropna().index

    def between(lo: pd.Timestamp, hi: pd.Timestamp) -> pd.DatetimeIndex:
        return valid[(valid >= lo) & (valid <= hi)]

    return {
        "train": between(b["train"][0], b["train"][1] - gap),
        "val": between(*b["val"]),
        "fit_full": between(b["train"][0], b["val"][1] - gap),
        "test": between(*b["test"]),
        "test_all": pd.date_range(*b["test"], freq="D"),
    }


@dataclass
class ModelingData:
    """Tudo que os notebooks de modelagem precisam, montado uma única vez."""

    daily: pd.DataFrame  # features por dia (todo o SISAM, 2010–2024)
    y: pd.Series  # alvo diário (µg/m³); NaN nos dias sem alvo
    X: pd.DataFrame  # matriz tabular nas datas de ``y``
    splits: dict[str, pd.DatetimeIndex]


def load_modeling_data(cfg: dict[str, Any]) -> ModelingData:
    daily = daily_frame(cfg, load_sisam(cfg))
    y = daily_target(cfg, load_cetesb_hourly(cfg))
    X = tabular_features(cfg, daily).loc[y.index]
    return ModelingData(daily=daily, y=y, X=X, splits=split_dates(cfg, y))


def make_sequences(
    daily_scaled: np.ndarray, index: pd.DatetimeIndex, dates: pd.DatetimeIndex, lookback: int
) -> np.ndarray:
    """Janelas ``[N, lookback, F]`` terminando em cada data (dias *t*−lookback+1 … *t*).

    As janelas usam só a reanálise (série contínua, sem lacunas), então atravessar a fronteira
    entre blocos não traz informação do ground truth.
    """
    pos = index.get_indexer(dates)
    if (pos < 0).any() or (pos - lookback + 1 < 0).any():
        raise ValueError("data fora do SISAM ou sem histórico suficiente para a janela")
    window = pos[:, None] + np.arange(-lookback + 1, 1)[None, :]
    return daily_scaled[window]
