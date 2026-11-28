"""Testes do módulo da MLP (SISAM -> Congonhas): lags, seleção, inicialização, janelas e fumaça."""

import numpy as np
import pandas as pd
import pytest
import torch

from src.config import PROJECT_ROOT, load_config
from src.mlp_sisam import (
    MLP,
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
