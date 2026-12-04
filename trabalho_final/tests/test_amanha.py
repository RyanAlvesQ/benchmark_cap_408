"""Testes dos notebooks v2 (previsão do dia seguinte): alinhamento dos lags, ausência de lag 0 e de vazamento."""

import numpy as np
import pandas as pd
import pytest

from src.amanha import baselines_2024, config_amanha, t_label, top_pollutants
from src.config import PROJECT_ROOT, load_config
from src.mlp_sisam import TARGET, feature_names, load_frame, run_set, spearman_ranking

HAS_DATA = (PROJECT_ROOT / "data" / "processed" / "pm25_congonhas_diario.csv").exists()
needs_data = pytest.mark.skipif(not HAS_DATA, reason="rode `python -m src.fetch` antes")


def test_config_amanha_never_uses_same_day_or_future():
    base = load_config()
    cfg = config_amanha(base)
    assert cfg["mlp_sisam"]["lags"] == [1, 2]
    assert cfg["paths"]["results"].endswith("/v2")
    assert base["mlp_sisam"]["lags"] == [0, 1]  # o config original não é alterado
    bad = load_config()
    bad["amanha"]["lags"] = [0, 1]
    with pytest.raises(AssertionError):
        config_amanha(bad)


def test_t_label_and_top_pollutants():
    assert t_label("PM2.5_sisam_lag1") == "PM2.5 (t)"
    assert t_label("CO_sisam_lag2") == "CO (t-1)"
    rank = pd.DataFrame({"rho": [0.4, 0.37, 0.3, 0.26, 0.2]}, index=[
        "SO2_sisam_lag1", "PM2.5_sisam_lag1", "SO2_sisam_lag2", "CO_sisam_lag1", "NO2_sisam_lag1",
    ])  # fmt: skip
    assert top_pollutants(rank, 3) == ["SO2", "PM2.5", "CO"]


@needs_data
def test_lags_are_aligned_to_the_target_day():
    """Na linha do dia alvo D: lag1 = reanálise de D-1 (hoje, t) e lag2 = D-2 (t-1)."""
    cfg = config_amanha(load_config())
    df = load_frame(cfg)
    assert df["Date"].diff().dropna().eq(pd.Timedelta("1D")).all()
    i = 1234
    assert df.loc[i, "CO_sisam_lag1"] == df.loc[i - 1, "CO_sisam"]
    assert df.loc[i, "CO_sisam_lag2"] == df.loc[i - 2, "CO_sisam"]
    assert not any(c.endswith("_lag0") for c in df.columns)


@needs_data
def test_ranking_has_no_pm10_and_no_same_day_input():
    cfg = config_amanha(load_config())
    rank = spearman_ranking(cfg, load_frame(cfg))
    assert not any(f.startswith("PM10") for f in rank.index)
    assert all(f.endswith(("_lag1", "_lag2")) for f in rank.index)


@needs_data
def test_baselines_use_only_past_station_values_as_reference():
    cfg = config_amanha(load_config())
    df = load_frame(cfg)
    feats = feature_names(["PM2.5", "CO"], cfg["mlp_sisam"]["lags"])
    b = baselines_2024(cfg, df, feats)
    assert len(b) == 366 and b["Date"].min() == pd.Timestamp("2024-01-01")
    prev = df.set_index("Date")[TARGET].shift(1).loc[b["Date"]].to_numpy()
    assert np.allclose(b["persistencia"].to_numpy(), prev, equal_nan=True)


@needs_data
def test_2024_never_influences_the_v2_fit(tmp_path):
    """Mutação: trocar entradas e alvo de 2024 por lixo não muda busca, validação nem melhor época."""
    base = config_amanha(load_config())
    base["mlp_sisam"].update(
        n_trials=3, n_eval_folds=2, n_seeds=1, tune_epochs=4, tune_patience=2, final_epochs=6, final_patience=3
    )
    feats = feature_names(["PM2.5", "CO"], base["mlp_sisam"]["lags"])
    df = load_frame(base)
    bad = df.copy()
    m24 = bad["Date"].dt.year == 2024
    rng = np.random.default_rng(0)
    for col in [*feats, TARGET]:
        bad.loc[m24, col] = rng.uniform(0, 500, int(m24.sum()))
    out = {}
    for name, frame in (("a", df), ("b", bad)):
        cfg = config_amanha(load_config())
        cfg["mlp_sisam"] = dict(base["mlp_sisam"])
        cfg["paths"]["results"] = str(tmp_path / name)
        out[name] = run_set(cfg, frame, feats, "mut", log=lambda s: None, db_name="teste.db")
    a, b = out["a"], out["b"]
    assert a["best_params"] == b["best_params"] and a["optuna_mse_val"] == b["optuna_mse_val"]
    assert (a["seeds"]["RMSE val"] == b["seeds"]["RMSE val"]).all()
