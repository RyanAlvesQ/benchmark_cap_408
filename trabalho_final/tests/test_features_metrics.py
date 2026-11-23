"""Testes das regras do protocolo: entradas, blocos de tempo, padronização e métricas."""

import numpy as np
import pandas as pd
import pytest

from src.baselines import Climatology
from src.config import load_config
from src.features import (
    ModelingData,
    make_sequences,
    net_inputs,
    shift_days,
    split_dates,
    tabular_features,
    time_series_folds,
)
from src.metrics import block_bootstrap_rmse, evaluate, nmb_pct, r2, skill_score, week_blocks


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def test_inputs_are_only_reanalysis_today_and_yesterday(cfg):
    """Linha D (dia previsto): só rea(t = D−1) e rea(t−1 = D−2); nunca rea(D) nem calendário."""
    assert cfg["data"]["forecast_horizon_days"] == 1
    idx = pd.date_range("2020-01-01", periods=5, freq="D")
    daily = pd.DataFrame({"rea_pm2_5": [10.0, 20, 30, 40, 50]}, index=idx)
    X = tabular_features(cfg, daily)
    assert X.columns.tolist() == ["rea_pm2_5_t", "rea_pm2_5_t-1"]
    assert X["rea_pm2_5_t"].iloc[1:].tolist() == [10, 20, 30, 40]  # hoje = véspera de D
    assert X["rea_pm2_5_t-1"].iloc[2:].tolist() == [10, 20, 30]  # ontem = D−2
    assert X.iloc[:2].isna().any(axis=1).all()  # sem histórico, sem entrada (não inventa)
    assert not (X["rea_pm2_5_t"] == daily["rea_pm2_5"]).any()  # nunca a reanálise do dia D
    bad = {**cfg, "data": {**cfg["data"], "sisam_lags_days": [0, -1]}}  # dia futuro é proibido
    with pytest.raises(ValueError, match="futuro"):
        tabular_features(bad, daily)
    same_day = {**cfg, "data": {**cfg["data"], "forecast_horizon_days": 0}}
    with pytest.raises(ValueError, match="dia previsto"):
        tabular_features(same_day, daily)


def test_shift_days_uses_dates_not_positions():
    idx = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-05"])  # buraco de 2 dias
    s = pd.Series([1.0, 2.0, 5.0], index=idx)
    out = shift_days(s, 1)
    assert np.isnan(out.iloc[0]) and out.iloc[1] == 1.0 and np.isnan(out.iloc[2])


def test_split_dates_respect_blocks_and_gap(cfg):
    """Treino 2011–2019, validação 2020–2023, teste 2024 inteiro."""
    idx = pd.date_range("2011-01-01", "2024-12-31", freq="D")
    y = pd.Series(1.0, index=idx)
    y.loc["2021-02-03"] = np.nan  # dia sem alvo
    s = split_dates(cfg, y)
    assert s["train"].min() == pd.Timestamp("2011-01-01")
    assert s["train"].max() == pd.Timestamp("2019-12-24")  # gap de 7 dias antes da validação
    assert s["val"].min() == pd.Timestamp("2020-01-01")
    assert s["val"].max() == pd.Timestamp("2023-12-31")
    assert pd.Timestamp("2021-02-03") not in s["val"]  # sem alvo não entra
    assert s["fit_full"].max() == pd.Timestamp("2023-12-24")
    assert s["test"].min() >= pd.Timestamp("2024-01-01")
    assert len(s["test_all"]) == 366  # o ano todo recebe previsão
    assert s["train"].max() < s["val"].min() and s["fit_full"].max() < s["test"].min()
    X = pd.DataFrame({"a": 1.0}, index=idx)
    X.iloc[:2] = np.nan  # 2011-01-01 e 02: sem reanálise de t/t−1 em 2011
    assert split_dates(cfg, y, X)["train"].min() == pd.Timestamp("2011-01-03")


def test_time_series_folds_are_expanding_ordered_and_gapped(cfg):
    """4 dobras: treino = todo o passado, validação depois do treino com gap, cobrindo 2020–2023."""
    idx = pd.date_range("2011-01-01", "2024-12-31", freq="D")
    y = pd.Series(1.0, index=idx)
    X = pd.DataFrame({"a": 1.0}, index=idx)
    X.iloc[:2] = np.nan
    folds = time_series_folds(cfg, y, X)
    assert len(folds) == cfg["split"]["cv_splits"]
    gap = pd.Timedelta(days=cfg["split"]["gap_days"])
    for k, (tr, va) in enumerate(folds):
        assert tr.min() == pd.Timestamp("2011-01-03")  # janela expansiva: sempre desde o início
        assert tr.max() + gap < va.min()  # gap entre treino e validação
        assert va.max() <= pd.Timestamp("2023-12-31")  # 2024 nunca entra
        if k:
            assert va.min() > folds[k - 1][1].max()  # validações em ordem, sem sobreposição
            assert len(tr) > len(folds[k - 1][0])  # o treino cresce
    assert folds[0][1].min() >= pd.Timestamp("2020-01-01")
    assert folds[-1][1].max() == pd.Timestamp("2023-12-31")


def test_sequences_end_at_issue_day_not_target_day():
    idx = pd.date_range("2020-01-01", periods=10, freq="D")
    arr = np.arange(10, dtype=float).reshape(-1, 1)
    seq = make_sequences(arr, idx, idx[[4, 9]], lookback=3, horizon=1)  # dias previstos 4 e 9
    assert seq.shape == (2, 3, 1)
    assert seq[0, :, 0].tolist() == [1, 2, 3] and seq[1, :, 0].tolist() == [6, 7, 8]
    with pytest.raises(ValueError):
        make_sequences(arr, idx, idx[[2]], lookback=3, horizon=1)  # sem histórico suficiente
    with pytest.raises(ValueError):
        make_sequences(arr, idx, idx[[4]], lookback=3, horizon=0)  # incluiria o dia previsto
    with pytest.raises(TypeError):
        make_sequences(arr, idx, idx[[4]], 3)  # horizonte obrigatório


def _toy_data(cfg) -> ModelingData:
    idx = pd.date_range("2020-01-01", periods=12, freq="D")
    daily = pd.DataFrame({"rea_pm2_5": np.arange(12, dtype=float) * 10}, index=idx)
    y = pd.Series(np.arange(12, dtype=float), index=idx)
    X = tabular_features(cfg, daily)
    return ModelingData(daily, y, X, shift_days(y, 1), 1, {})


def test_net_inputs_scale_with_fit_days_only(cfg):
    data = _toy_data(cfg)
    fit = data.y.index[3:7]  # dias previstos de ajuste
    ev = {"val": data.y.index[8:12]}
    mlp = net_inputs(cfg, data, "mlp", fit, ev)
    assert mlp.x_fit.mean(axis=0) == pytest.approx([0, 0])  # padronizado com os próprios dias
    assert mlp.y_mean == pytest.approx(data.y.loc[fit].mean())  # alvo: só dias de ajuste
    assert mlp.x_eval["val"].mean() > 1  # validação NÃO entra nas estatísticas
    lstm = net_inputs(cfg, data, "lstm", fit, ev)
    assert lstm.x_fit.shape == (4, 2, 1)  # janela [t−1, t], uma variável
    # 1º dia de ajuste: D = 2020-01-04; a janela termina em t = 2020-01-03 (reanálise 20)
    raw_t = data.daily["rea_pm2_5"].loc[fit - pd.Timedelta(days=1)]
    z = (20 - raw_t.mean()) / raw_t.std(ddof=0)
    assert lstm.x_fit[0, -1, 0] == pytest.approx(z)


def test_persistence_and_skill_score():
    idx = pd.date_range("2021-01-01", periods=4, freq="D")
    y = pd.Series([10.0, np.nan, 30.0, 40.0], index=idx)
    p = shift_days(y, 1)  # persistência: obs(D−1)
    assert np.isnan(p.iloc[0]) and p.iloc[1] == 10 and np.isnan(p.iloc[2]) and p.iloc[3] == 30
    o = np.array([10.0, 20, 30])
    assert skill_score(o, o, o + 1) == 1.0  # perfeito
    assert skill_score(o, o + 1, o + 1) == 0.0  # igual à referência
    assert skill_score(o, o + 2, o + 1) == pytest.approx(1 - 4 / 1)  # pior: negativo


def test_metrics_basic_identities():
    o = np.array([10.0, 20, 30, 40])
    assert r2(o, o) == 1 and nmb_pct(o, o) == 0
    assert nmb_pct(o, o + 10) == pytest.approx(40.0)  # +10 sobre média 25 → +40%
    m = evaluate(o, o + 2, [15, 25])
    assert (
        m["rmse"] == pytest.approx(2.0)
        and m["mb"] == pytest.approx(2.0)
        and m["pearson"] == pytest.approx(1.0)
    )
    assert m["pod_15"] == 1.0  # acerta todos os eventos acima de 15


def test_block_bootstrap_interval_contains_estimate():
    rng = np.random.default_rng(0)
    o = rng.gamma(4, 5, 200)
    pred = o + rng.normal(0, 3, 200)
    blocks = week_blocks(pd.date_range("2024-01-01", periods=200, freq="D"), 7)
    lo, hi = block_bootstrap_rmse(o, pred, blocks, n_boot=300, seed=1)
    assert lo < np.sqrt(np.mean((pred - o) ** 2)) < hi


def test_climatology_wraps_around_new_year():
    dates = pd.to_datetime(["2020-12-28", "2021-01-03", "2020-07-01"])
    clim = Climatology(window_days=10).fit(dates, np.array([10.0, 20.0, 99.0]))
    pred = clim.predict(pd.to_datetime(["2022-12-31"]))  # perto da virada do ano
    assert pred[0] == pytest.approx(15.0)  # média de 28/12 e 03/01, sem o dia de julho
