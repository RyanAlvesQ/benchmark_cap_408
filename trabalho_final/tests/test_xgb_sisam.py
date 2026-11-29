"""Testes do módulo do XGBoost (SISAM -> Congonhas): early stopping, nomes de estudo e pipeline."""

import numpy as np
import pandas as pd
import pytest

from src.config import PROJECT_ROOT, load_config
from src.mlp_sisam import eval_folds, feature_names, load_frame, sliding_time_splits
from src.xgb_sisam import blocks, fit, run, study_name

HAS_DATA = (PROJECT_ROOT / "data" / "processed" / "pm25_congonhas_diario.csv").exists()
needs_data = pytest.mark.skipif(not HAS_DATA, reason="rode `python -m src.fetch` antes")


def test_fit_stops_early_on_validation():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 2))
    y = 3 * x[:, 0] + rng.normal(scale=0.1, size=400)
    p = {"n_estimators": 2000, "early_stopping": 10, "n_jobs": 1}
    m = fit({"max_depth": 2, "learning_rate": 0.3}, p, 0, x[:300], y[:300], x[300:], y[300:])
    assert m.best_iteration + 1 < 2000
    assert np.sqrt(np.mean((m.predict(x[300:]) - y[300:]) ** 2)) < 0.5


def test_study_name_depends_on_inputs_and_windows():
    cfg = load_config()
    a = study_name("x", ["PM2.5_sisam_lag0"], cfg)
    assert a == study_name("x", ["PM2.5_sisam_lag0"], cfg)
    assert a != study_name("x", ["PM2.5_sisam_lag0", "CO_sisam_lag0"], cfg)
    cfg["mlp_sisam"]["val_window_months"] += 1
    assert a != study_name("x", ["PM2.5_sisam_lag0"], cfg)


def test_eval_folds_fall_in_validation_block():
    dates = pd.Series(pd.date_range("2011-01-01", "2023-12-31"))
    splits = sliding_time_splits(dates, 6, 3, 3)
    folds = eval_folds(splits, dates, pd.Timestamp("2021-01-01"), 6)
    assert len(folds) == 6
    assert all(dates.iloc[splits[i][1][0]] >= pd.Timestamp("2021-01-01") for i in folds)


@needs_data
def test_blocks_keep_2024_out_of_fitting():
    cfg = load_config()
    bl = blocks(cfg, load_frame(cfg), ["PM2.5_sisam_lag0"])
    assert bl["trainval"]["Date"].max() < pd.Timestamp("2024-01-01")
    assert len(bl["2024"]) == 366 and bl["test"]["Date"].dt.year.eq(2024).all()


@needs_data
def test_run_smoke(tmp_path):
    cfg = load_config()
    cfg["paths"]["results"] = str(tmp_path)  # não toca nos resultados reais
    cfg["xgb_sisam"].update(n_trials=2, n_estimators=20)
    cfg["mlp_sisam"].update(n_eval_folds=2, n_seeds=2)
    df = load_frame(cfg)
    res = run(cfg, df, feature_names(["PM2.5"], cfg["mlp_sisam"]["lags"]), "t", log=lambda s: None)
    assert res["preds_2024"].shape == (366, 2) and np.isfinite(res["preds_2024"]).all()
    assert len(res["seeds"]) == 2 and (res["seeds"]["RMSE teste"] > 0).all()
