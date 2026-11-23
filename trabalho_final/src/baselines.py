"""Baselines sem hiperparâmetros: climatologia.

A reanálise bruta e a regressão linear vêm do sklearn.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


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
