"""Baselines da previsão de amanhã, todos indexados pelo dia previsto D (ver ``src.features``).

| Nome | Previsão de obs(D) | Ajusta no treino? |
|---|---|---|
| ``persistence`` | obs(t), o observado do dia da emissão ("amanhã = hoje") | não |
| ``climatology`` | média do alvo de ajuste a ±``window`` dias do dia do ano de D | sim |
| ``reanalysis_raw`` | rea(t), sem correção | não |
| ``linear_regression`` | regressão linear em rea(t), rea(t−1) (as entradas dos modelos) | sim |
| ``random_forest`` | Random Forest em rea(t), rea(t−1), sem busca | sim |
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features import ModelingData

BASELINES = ["persistence", "climatology", "reanalysis_raw", "linear_regression", "random_forest"]


class Climatology:
    """Média do alvo de treino numa janela circular de ±``window_days`` dias do dia do ano."""

    def __init__(self, window_days: int = 15) -> None:
        self.window_days = window_days
        self._doy = np.empty(0)
        self._y = np.empty(0)

    def fit(self, dates: pd.DatetimeIndex, y: np.ndarray) -> Climatology:
        self._doy = dates.day_of_year.to_numpy().astype(float)
        self._y = np.asarray(y, float)
        return self

    def predict(self, dates: pd.DatetimeIndex) -> np.ndarray:
        doy = dates.day_of_year.to_numpy().astype(float)
        diff = np.abs(doy[:, None] - self._doy[None, :])
        dist = np.minimum(diff, 366.0 - diff)
        mask = dist <= self.window_days
        return (mask @ self._y) / mask.sum(axis=1)


def fit_predict_baselines(
    cfg: dict[str, Any],
    data: ModelingData,
    fit_idx: pd.DatetimeIndex,
    pred_idx: pd.DatetimeIndex,
    seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Ajusta os baselines nos dias previstos ``fit_idx`` e prevê ``pred_idx``.

    O escalonamento da regressão linear fica dentro de um ``Pipeline`` (ajustado só em ``fit_idx``).
    Nos dias sem obs(t), ``persistence`` devolve ``NaN`` (não há como prever).

    Returns
    -------
    previsões por baseline (alinhadas a ``pred_idx``) e os modelos ajustados.
    """
    X, y = data.X, data.y
    Xf, yf, Xp = X.loc[fit_idx], y.loc[fit_idx], X.loc[pred_idx]
    if yf.isna().any() or Xf.isna().any().any() or Xp.isna().any().any():
        raise ValueError("ajuste sem alvo ou entradas faltantes: confira os blocos")

    linear: Pipeline = make_pipeline(StandardScaler(), LinearRegression()).fit(Xf, yf)
    rf = RandomForestRegressor(
        **cfg["baselines"]["random_forest"], random_state=seed, n_jobs=-1
    ).fit(Xf, yf)
    clim = Climatology(cfg["baselines"]["climatology_window_days"]).fit(fit_idx, yf.to_numpy())
    preds = {
        "persistence": data.persistence.loc[pred_idx].to_numpy(),
        "climatology": clim.predict(pred_idx),
        "reanalysis_raw": Xp[f"{cfg['data']['sisam_features'][0]}_t"].to_numpy(),
        "linear_regression": linear.predict(Xp),
        "random_forest": rf.predict(Xp),
    }
    return preds, {"linear_regression": linear, "random_forest": rf, "climatology": clim}


def linear_coefficients(pipe: Pipeline, columns: list[str]) -> tuple[pd.Series, float]:
    """Coeficientes da regressão em unidades originais (µg/m³ por unidade) e intercepto."""
    sc: StandardScaler = pipe.named_steps["standardscaler"]
    lr: LinearRegression = pipe.named_steps["linearregression"]
    coef = lr.coef_ / sc.scale_
    intercept = float(lr.intercept_ - np.sum(coef * sc.mean_))
    return pd.Series(coef, index=columns), intercept
