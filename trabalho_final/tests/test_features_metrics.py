"""Testes das regras do protocolo: entradas, blocos de tempo, métricas e Diebold–Mariano."""

import numpy as np
import pandas as pd
import pytest

from src.baselines import Climatology
from src.config import load_config
from src.features import calendar_frame, make_sequences, split_dates, tabular_features
from src.metrics import block_bootstrap_rmse, diebold_mariano, evaluate, nmb_pct, r2, week_blocks


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def test_calendar_is_cyclic_and_onehot(cfg):
    idx = pd.date_range("2024-01-01", periods=14, freq="D")  # 2024-01-01 é segunda-feira
    cal = calendar_frame(idx, cfg)
    assert {"doy_sin", "doy_cos", "dow_seg", "dow_dom"} <= set(cal.columns)
    assert cal.filter(like="dow_").sum(axis=1).eq(1).all()  # um dia da semana por linha
    assert cal["dow_seg"].iloc[0] == 1 and cal["dow_seg"].iloc[7] == 1
    assert np.allclose(cal["doy_sin"] ** 2 + cal["doy_cos"] ** 2, 1)


def test_tabular_features_use_only_past_and_present(cfg):
    idx = pd.date_range("2020-01-01", periods=5, freq="D")
    daily = pd.DataFrame({"rea_pm2_5": [10.0, 20, 30, 40, 50]}, index=idx).join(
        calendar_frame(idx, cfg)
    )
    X = tabular_features(cfg, daily)
    assert X["rea_pm2_5_t"].tolist() == [10, 20, 30, 40, 50]
    assert X["rea_pm2_5_t-1"].iloc[1:].tolist() == [10, 20, 30, 40]  # ontem
    bad = {**cfg, "data": {**cfg["data"], "sisam_lags_days": [0, -1]}}  # dia futuro é proibido
    with pytest.raises(ValueError, match="futuro"):
        tabular_features(bad, daily)


def test_split_dates_respect_blocks_and_gap(cfg):
    idx = pd.date_range("2011-01-01", "2024-12-31", freq="D")
    y = pd.Series(1.0, index=idx)
    y.loc["2021-02-03"] = np.nan  # dia sem alvo
    s = split_dates(cfg, y)
    assert s["train"].max() == pd.Timestamp("2020-12-24")  # gap de 7 dias antes da validação
    assert s["val"].min() == pd.Timestamp("2021-01-01") and s["val"].max() == pd.Timestamp(
        "2023-12-31"
    )
    assert pd.Timestamp("2021-02-03") not in s["val"]  # sem alvo não entra
    assert s["fit_full"].max() == pd.Timestamp("2023-12-24")
    assert s["test"].min() >= pd.Timestamp("2024-01-01")
    assert len(s["test_all"]) == 366  # o ano todo recebe previsão
    # nenhum bloco de ajuste invade o seguinte
    assert s["train"].max() < s["val"].min() and s["fit_full"].max() < s["test"].min()


def test_sequences_are_windows_ending_at_t():
    idx = pd.date_range("2020-01-01", periods=10, freq="D")
    arr = np.arange(10, dtype=float).reshape(-1, 1)
    seq = make_sequences(arr, idx, idx[[4, 9]], lookback=3)
    assert seq.shape == (2, 3, 1)
    assert seq[0, :, 0].tolist() == [2, 3, 4] and seq[1, :, 0].tolist() == [7, 8, 9]
    with pytest.raises(ValueError):
        make_sequences(arr, idx, idx[[1]], lookback=3)  # sem histórico suficiente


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


def test_diebold_mariano_detects_worse_model():
    rng = np.random.default_rng(0)
    base = rng.gamma(2, 2, 300)
    loss_good, loss_bad = base, base * 1.5 + 0.5
    stat, p = diebold_mariano(loss_bad, loss_good)
    assert stat > 0 and p < 0.01  # A (ruim) tem perda maior: estatística positiva e significativa
    stat_eq, p_eq = diebold_mariano(base, base + rng.normal(0, 0.01, 300))
    assert p_eq > 0.05  # perdas equivalentes não rejeitam


def test_climatology_wraps_around_new_year():
    dates = pd.to_datetime(["2020-12-28", "2021-01-03", "2020-07-01"])
    clim = Climatology(window_days=10).fit(dates, np.array([10.0, 20.0, 99.0]))
    pred = clim.predict(pd.to_datetime(["2022-12-31"]))  # perto da virada do ano
    assert pred[0] == pytest.approx(15.0)  # média de 28/12 e 03/01, sem o dia de julho


def test_paired_rmse_diff_ci_detects_better_model():
    from src.metrics import paired_rmse_diff_ci

    rng = np.random.default_rng(0)
    obs = rng.normal(20, 5, 400)
    good = obs + rng.normal(0, 1, 400)
    bad = obs + rng.normal(0, 4, 400)
    blocks = np.arange(400) // 7
    diff, lo, hi = paired_rmse_diff_ci(obs, bad, good, blocks, n_boot=300, seed=1)
    assert lo <= diff <= hi and lo > 0  # A (ruim) − B (bom): positivo e distinguível de zero
    same, lo0, hi0 = paired_rmse_diff_ci(obs, good, good, blocks, n_boot=100, seed=1)
    assert same == 0 and lo0 == 0 and hi0 == 0
