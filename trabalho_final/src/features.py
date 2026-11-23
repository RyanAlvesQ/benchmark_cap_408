"""Entradas, blocos de tempo e sequências: o protocolo de dados idêntico para todos os modelos.

Tarefa: **previsão de amanhã**. A previsão é emitida ao fim do dia *t* (quando a média diária da
CETESB de *t* fecha, à 00:00 de *t*+1) para o dia previsto ``D = t + h`` (``h`` =
``forecast_horizon_days``, 1 por padrão).

Convenção de índice: **toda tabela de modelagem é indexada pelo dia previsto D.** A linha ``D`` traz
o alvo ``obs(D)`` e as entradas conhecidas na emissão. **As entradas dos modelos são só o MP2,5 da
reanálise de ``t = D − h`` e de ``t − 1``** (decisão do mestrando em 2026-11-23): sem calendário e
sem o observado da estação. A reanálise é usada como vem do SISAM (um valor por dia).

Regras (CLAUDE.md, seção 5): nenhuma entrada do dia previsto ou posterior; o observado da CETESB
não é entrada (a persistência ``obs(t)`` é só baseline); dias sem alvo não entram.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

from src.data import daily_target, load_cetesb_hourly, load_sisam, split_bounds


def horizon_days(cfg: dict[str, Any]) -> int:
    """Horizonte da previsão em dias (≥ 1); 0 usaria a reanálise do próprio dia previsto."""
    h = int(cfg["data"]["forecast_horizon_days"])
    if h < 1:
        raise ValueError("horizonte < 1 dia: a entrada incluiria a reanálise do dia previsto")
    return h


def shift_days(x: pd.Series, days: int) -> pd.Series:
    """Valor de ``days`` dias antes, por **data** (não por posição): robusto a buracos no índice."""
    return x.shift(days, freq="D").reindex(x.index)


def daily_frame(cfg: dict[str, Any], sisam: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por dia do SISAM (dia de **emissão**) com a(s) variável(is) de entrada.

    Base das sequências da LSTM (janelas que terminam em *t*).
    """
    return sisam[list(cfg["data"]["sisam_features"])].copy()


def tabular_features(cfg: dict[str, Any], daily: pd.DataFrame) -> pd.DataFrame:
    """Matriz tabular indexada pelo dia previsto D.

    Colunas ``<var>_t`` (reanálise de ``t = D − h``) e ``<var>_t-k`` (de ``t − k``), nomeadas em
    relação ao dia da emissão *t*.
    """
    h = horizon_days(cfg)
    cols = {}
    for f in cfg["data"]["sisam_features"]:
        for k in cfg["data"]["sisam_lags_days"]:
            if k < 0:
                raise ValueError("defasagem negativa = reanálise de dia futuro: proibido")
            cols[f"{f}_t" if k == 0 else f"{f}_t-{k}"] = shift_days(daily[f], h + k)
    return pd.DataFrame(cols, index=daily.index)


def split_dates(
    cfg: dict[str, Any], y: pd.Series, X: pd.DataFrame | None = None
) -> dict[str, pd.DatetimeIndex]:
    """Dias previstos (com alvo válido e, se ``X`` vier, entradas completas) de cada bloco.

    ``gap_days`` dias de alvo são descartados no fim de cada bloco de ajuste.

    - ``train``: treino, sem os últimos ``gap_days`` (antes da validação);
    - ``val``: validação (Optuna, nº de épocas/árvores);
    - ``fit_full``: treino + validação, sem os últimos ``gap_days`` (antes do teste);
    - ``test``: dias de 2024 com alvo válido, onde as métricas são calculadas;
    - ``test_all``: **todos** os dias de 2024 (366), para os quais cada modelo gera a previsão (as
      entradas do SISAM existem em todos os dias; só a estação tem dias sem dado).

    Os blocos são definidos pelo **dia previsto**: a previsão de 2024-01-01 (emitida em 2023-12-31)
    pertence ao teste. As entradas desse dia são reanálise de 2023, o que não é vazamento: nenhum
    **alvo** de um bloco é usado para ajustar outro.
    """
    b = split_bounds(cfg)
    gap = pd.Timedelta(days=cfg["split"]["gap_days"])
    valid = y.dropna().index
    if X is not None:
        valid = valid[X.loc[valid].notna().all(axis=1).to_numpy()]

    def between(lo: pd.Timestamp, hi: pd.Timestamp) -> pd.DatetimeIndex:
        return valid[(valid >= lo) & (valid <= hi)]

    return {
        "train": between(b["train"][0], b["train"][1] - gap),
        "val": between(*b["val"]),
        "fit_full": between(b["train"][0], b["val"][1] - gap),
        "test": between(*b["test"]),
        "test_all": pd.date_range(*b["test"], freq="D"),
    }


def time_series_folds(
    cfg: dict[str, Any], y: pd.Series, X: pd.DataFrame
) -> list[tuple[pd.DatetimeIndex, pd.DatetimeIndex]]:
    """Validação cruzada temporal (``TimeSeriesSplit``, janela expansiva) de 2011 a 2023.

    O período vai do início do treino ao fim da validação (2011–2023), só com dias que têm alvo e
    entradas completas. As ``cv_splits`` dobras de validação têm o mesmo tamanho e, juntas, cobrem o
    bloco de validação (2020–2023); cada dobra é treinada com **todo o passado** anterior a ela,
    menos ``gap_days`` dias descartados entre treino e validação. 2024 nunca entra.

    Returns
    -------
    lista de ``(dias de treino, dias de validação)``, em ordem cronológica.
    """
    b = split_bounds(cfg)
    valid = y.dropna().index
    valid = valid[X.loc[valid].notna().all(axis=1).to_numpy()]
    dev = valid[(valid >= b["train"][0]) & (valid <= b["val"][1])]
    n_val = int(((dev >= b["val"][0]) & (dev <= b["val"][1])).sum())
    k = int(cfg["split"]["cv_splits"])
    tss = TimeSeriesSplit(n_splits=k, test_size=n_val // k, gap=int(cfg["split"]["gap_days"]))
    return [(dev[tr], dev[va]) for tr, va in tss.split(np.arange(len(dev)))]


@dataclass
class ModelingData:
    """Tudo que os notebooks de modelagem precisam (índice = dia previsto D)."""

    daily: pd.DataFrame  # reanálise por dia de emissão (2011–2024; 2010 não é usado)
    y: pd.Series  # alvo obs(D) (µg/m³); NaN nos dias sem alvo
    X: pd.DataFrame  # entradas dos modelos para cada dia previsto D: rea(t), rea(t-1)
    persistence: pd.Series  # obs(t) = obs(D − h): só baseline, **não** é entrada
    horizon: int
    splits: dict[str, pd.DatetimeIndex]


def load_modeling_data(cfg: dict[str, Any]) -> ModelingData:
    """Monta entradas, alvo e blocos. A reanálise só é usada a partir do início do treino (2011),
    o mesmo ano em que a estação começa: os dois primeiros dias previstos (sem *t* ou *t*−1 em 2011)
    ficam sem entrada e saem dos blocos."""
    h = horizon_days(cfg)
    start = split_bounds(cfg)["train"][0]
    daily = daily_frame(cfg, load_sisam(cfg).loc[start:])
    y = daily_target(cfg, load_cetesb_hourly(cfg))
    X = tabular_features(cfg, daily).loc[y.index]
    persistence = shift_days(y, h).rename("obs_t")
    return ModelingData(
        daily=daily, y=y, X=X, persistence=persistence, horizon=h, splits=split_dates(cfg, y, X)
    )


def make_sequences(
    daily_scaled: np.ndarray,
    index: pd.DatetimeIndex,
    dates: pd.DatetimeIndex,
    lookback: int,
    *,
    horizon: int,
) -> np.ndarray:
    """Janelas ``[N, lookback, F]`` por dia previsto D: dias ``t−lookback+1 … t``, ``t = D − h``.

    ``horizon`` é obrigatório (sem padrão) para que nenhuma chamada antiga, escrita para a
    estimativa do próprio dia, inclua sem querer a reanálise de D. As janelas usam só a reanálise
    (série contínua), então atravessar a fronteira entre blocos não traz informação do alvo.
    """
    if horizon < 1:
        raise ValueError("horizonte < 1 dia: a janela incluiria a reanálise do dia previsto")
    pos = index.get_indexer(dates - pd.Timedelta(days=horizon))
    if (pos < 0).any() or (pos - lookback + 1 < 0).any():
        raise ValueError("data fora do SISAM ou sem histórico suficiente para a janela")
    window = pos[:, None] + np.arange(-lookback + 1, 1)[None, :]
    return daily_scaled[window]


@dataclass
class NetInputs:
    """Entradas e alvo padronizados para as redes (estatísticas só dos dias de ajuste)."""

    x_fit: np.ndarray
    y_fit: np.ndarray  # alvo padronizado
    x_eval: dict[str, np.ndarray]
    y_eval: dict[str, np.ndarray]  # alvo padronizado (NaN onde não há alvo)
    y_mean: float
    y_std: float


def net_inputs(
    cfg: dict[str, Any],
    data: ModelingData,
    kind: str,
    fit_dates: pd.DatetimeIndex,
    eval_dates: dict[str, pd.DatetimeIndex],
) -> NetInputs:
    """Padroniza entradas e alvo com média e desvio **só de** ``fit_dates`` (sem vazamento).

    ``kind = "mlp"``: vetor ``[rea(t), rea(t−1)]`` por dia previsto. ``kind = "lstm"``: janela
    ``[rea(t−1), rea(t)]`` com 1 variável por passo; o scaler é ajustado nos dias de emissão
    (``fit_dates − h``) e aplicado a toda a série do SISAM antes de recortar as janelas.
    """
    y_sc = StandardScaler().fit(data.y.loc[fit_dates].to_numpy().reshape(-1, 1))

    def ytf(dates: pd.DatetimeIndex) -> np.ndarray:
        return y_sc.transform(data.y.loc[dates].to_numpy().reshape(-1, 1)).ravel()

    if kind == "mlp":
        sc = StandardScaler().fit(data.X.loc[fit_dates])

        def xtf(dates: pd.DatetimeIndex) -> np.ndarray:
            return sc.transform(data.X.loc[dates])
    elif kind == "lstm":
        issue = fit_dates - pd.Timedelta(days=data.horizon)
        sc = StandardScaler().fit(data.daily.loc[issue])
        scaled = sc.transform(data.daily)
        lookback = cfg["data"]["lstm_lookback"]

        def xtf(dates: pd.DatetimeIndex) -> np.ndarray:
            return make_sequences(scaled, data.daily.index, dates, lookback, horizon=data.horizon)
    else:
        raise ValueError(f"kind desconhecido: {kind}")
    return NetInputs(
        x_fit=xtf(fit_dates),
        y_fit=ytf(fit_dates),
        x_eval={k: xtf(d) for k, d in eval_dates.items()},
        y_eval={k: ytf(d) for k, d in eval_dates.items()},
        y_mean=float(y_sc.mean_[0]),
        y_std=float(y_sc.scale_[0]),
    )
