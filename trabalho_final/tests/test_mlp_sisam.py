"""Testes do módulo da MLP (SISAM -> Congonhas): lags, seleção, inicialização, janelas e fumaça."""

import numpy as np
import pandas as pd
import pytest
import torch

from src.config import PROJECT_ROOT, load_config
from src.mlp_sisam import (
    MLP,
    check_inputs,
    excluded_inputs,
    feature_names,
    load_frame,
    run_set,
    sliding_time_splits,
    spearman_ranking,
    study_name,
)

HAS_DATA = (PROJECT_ROOT / "data" / "processed" / "pm25_congonhas_diario.csv").exists()
needs_data = pytest.mark.skipif(not HAS_DATA, reason="rode `python -m src.fetch` antes")


def test_feature_names_and_study_name_depend_on_inputs():
    assert feature_names(["PM2.5", "CO"], [0, 1]) == [
        "PM2.5_sisam_lag0", "PM2.5_sisam_lag1", "CO_sisam_lag0", "CO_sisam_lag1",
    ]  # fmt: skip
    p = load_config()["mlp_sisam"]
    a = study_name("x", ["PM2.5_sisam_lag0"], p)
    assert a == study_name("x", ["PM2.5_sisam_lag0"], p)
    assert a != study_name("x", ["PM2.5_sisam_lag0", "CO_sisam_lag0"], p)
    assert a != study_name("x", ["PM2.5_sisam_lag0"], {**p, "max_layers": p["max_layers"] + 1})


def test_mlp_near_zero_init():
    torch.manual_seed(0)
    net = MLP(4, [16, 16], init_std=1e-3)
    weights = [m.weight for m in net.model if isinstance(m, torch.nn.Linear)]
    assert all(w.abs().max() < 0.02 for w in weights)
    assert all((m.bias == 0).all() for m in net.model if isinstance(m, torch.nn.Linear))


def test_sliding_splits_validation_is_always_after_training():
    dates = pd.Series(pd.date_range("2011-01-01", "2013-12-31"))
    splits = sliding_time_splits(dates, warmup_months=6, val_window_months=3, step_months=3)
    assert len(splits) >= 4
    for tr, va in splits:
        assert dates.iloc[tr].max() < dates.iloc[va].min()


def test_pm10_is_never_an_input():
    cfg = load_config()
    assert "PM10" in excluded_inputs(cfg)
    check_inputs(cfg, feature_names(["PM2.5", "CO", "SO2", "NO2", "O3"], [0, 1]))  # não levanta
    with pytest.raises(ValueError, match="PM10"):
        check_inputs(cfg, ["PM2.5_sisam_lag0", "PM10_sisam_lag0"])
    with pytest.raises(ValueError, match="PM10"):
        run_set(cfg, pd.DataFrame(), ["PM10_sisam_lag1"], "teste")


@needs_data
def test_default_ranking_has_no_pm10_but_correlation_analysis_keeps_it():
    cfg = load_config()
    df = load_frame(cfg)
    assert not any(c.startswith("PM10") for c in spearman_ranking(cfg, df).index)
    assert any(c.startswith("PM10") for c in spearman_ranking(cfg, df, []).index)  # análise de correlação


@needs_data
def test_ranking_excludes_pollutants_and_never_uses_2024():
    cfg = load_config()
    df = load_frame(cfg)
    assert not any(c.startswith("PM10") for c in spearman_ranking(cfg, df, ["PM10"]).index)
    full = spearman_ranking(cfg, df, [])
    assert full["rho"].abs().is_monotonic_decreasing
    df24 = df.copy()  # mudar 2024 não pode mudar o ranking
    df24.loc[df24["Date"].dt.year == 2024, "PM2.5_estacao"] = 1e6
    assert np.allclose(full["rho"], spearman_ranking(cfg, df24, [])["rho"])


@needs_data
def test_run_set_smoke(tmp_path):
    cfg = load_config()
    cfg["paths"]["results"] = str(tmp_path)  # não toca nos resultados reais
    cfg["mlp_sisam"].update(n_trials=2, n_eval_folds=2, n_seeds=2, tune_epochs=3, final_epochs=3)
    df = load_frame(cfg)
    res = run_set(
        cfg, df, feature_names(["PM2.5"], cfg["mlp_sisam"]["lags"]), "teste", log=lambda s: None
    )
    assert res["preds_2024"].shape == (366, 2) and np.isfinite(res["preds_2024"]).all()
    assert len(res["seeds"]) == 2 and (res["seeds"]["RMSE teste"] > 0).all()


@needs_data
def test_2024_never_influences_the_fit(tmp_path):
    """Teste de mutação: trocar entradas e alvo de 2024 por lixo não muda busca, validação nem melhor época."""
    base = load_config()
    base["mlp_sisam"].update(
        n_trials=3, n_eval_folds=2, n_seeds=1, tune_epochs=4, tune_patience=2, final_epochs=6, final_patience=3
    )
    feats = feature_names(["PM2.5", "CO"], base["mlp_sisam"]["lags"])
    df = load_frame(base)
    bad = df.copy()
    m24 = bad["Date"].dt.year == 2024
    rng = np.random.default_rng(0)
    for col in [*feats, "PM2.5_estacao"]:
        bad.loc[m24, col] = rng.uniform(0, 500, int(m24.sum()))
    out = {}
    for name, frame in (("a", df), ("b", bad)):
        cfg = load_config()
        cfg["mlp_sisam"] = dict(base["mlp_sisam"])
        cfg["paths"]["results"] = str(tmp_path / name)  # estudos Optuna separados
        out[name] = run_set(cfg, frame, feats, "mut", log=lambda s: None)
    a, b = out["a"], out["b"]
    assert a["best_params"] == b["best_params"] and a["optuna_mse_val"] == b["optuna_mse_val"]
    assert (a["seeds"]["RMSE val"] == b["seeds"]["RMSE val"]).all()
    assert (a["seeds"]["melhor época"] == b["seeds"]["melhor época"]).all()
    assert not np.allclose(a["seeds"]["RMSE teste"], b["seeds"]["RMSE teste"])  # só o teste muda
