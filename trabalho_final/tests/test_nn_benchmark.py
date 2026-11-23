"""Testes das redes (inicialização, determinismo, curvas) e do registro de resultados."""

import numpy as np
import pandas as pd
import pytest
import torch

from src.benchmark import load_predictions, record_test_run
from src.config import load_config
from src.nn import build_model, fit, init_near_zero, learning_curves, predict

MLP_PARAMS = dict(
    units=[16, 8],
    activation="ReLU",
    dropout=0.0,
    norm="none",
    init_std=0.01,
    optimizer="Adam",
    lr=1e-2,
    weight_decay=0.0,
    batch_size=32,
    scheduler="none",
)
LSTM_PARAMS = dict(
    hidden=8,
    n_layers=1,
    bidirectional=False,
    dropout=0.0,
    head_units=[4],
    activation="ReLU",
    init_std=0.01,
    optimizer="Adam",
    lr=1e-2,
    weight_decay=0.0,
    batch_size=32,
    scheduler="none",
)


@pytest.fixture(scope="module")
def toy():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(120, 4)).astype("float32")
    y = (x[:, 0] * 0.8 + rng.normal(0, 0.1, 120)).astype("float32")
    return x, y


def test_init_near_zero_makes_small_weights_and_zero_biases():
    model = build_model("mlp", MLP_PARAMS, (10, 4))
    w = torch.cat([p.detach().flatten() for n, p in model.named_parameters() if "weight" in n])
    b = torch.cat([p.detach().flatten() for n, p in model.named_parameters() if "bias" in n])
    assert float(w.abs().max()) < 0.1 and float(w.std()) == pytest.approx(0.01, rel=0.3)
    assert bool((b == 0).all()) and bool(
        (w != 0).any()
    )  # ruído pequeno, mas não nulo (quebra a simetria)
    lstm = build_model("lstm", LSTM_PARAMS, (10, 2, 4))
    init_near_zero(lstm, 0.001)
    assert (
        max(float(p.detach().abs().max()) for n, p in lstm.named_parameters() if "weight" in n)
        < 0.02
    )


def test_training_is_deterministic_and_learns(toy):
    x, y = toy
    cpu = torch.device("cpu")
    r1 = fit("mlp", MLP_PARAMS, (x, y), cpu, 7, 1.0, 30, fixed_epochs=30)
    r2 = fit("mlp", MLP_PARAMS, (x, y), cpu, 7, 1.0, 30, fixed_epochs=30)
    p1, p2 = predict(r1.model, x, cpu, 0.0, 1.0), predict(r2.model, x, cpu, 0.0, 1.0)
    assert np.allclose(p1, p2)  # mesma seed, mesmo resultado
    assert np.sqrt(np.mean((p1 - y) ** 2)) < y.std()  # aprendeu algo


def test_tracking_curves_do_not_change_training(toy):
    x, y = toy
    cpu = torch.device("cpu")
    plain = fit("mlp", MLP_PARAMS, (x, y), cpu, 3, 1.0, 20, fixed_epochs=20)
    tracked = fit(
        "mlp",
        MLP_PARAMS,
        (x, y),
        cpu,
        3,
        1.0,
        20,
        fixed_epochs=20,
        track={"treino": (x, y), "teste": (x[:10], y[:10])},
    )
    assert np.allclose(predict(plain.model, x, cpu, 0, 1), predict(tracked.model, x, cpu, 0, 1))
    assert (
        len(tracked.curves["treino"]) == 20
        and tracked.curves["treino"][-1] < tracked.curves["treino"][0]
    )
    curves = learning_curves("mlp", MLP_PARAMS, (x, y), {"treino": (x, y)}, cpu, [1, 2], 1.0, 5, 20)
    assert curves["treino"].shape == (2, 5)


def test_lstm_runs_on_sequences(toy):
    x, y = toy
    seq = np.stack([x, x], axis=1)  # [n, 2, 4]
    res = fit("lstm", LSTM_PARAMS, (seq, y), torch.device("cpu"), 0, 1.0, 5, (seq, y), patience=3)
    assert res.best_epoch >= 1 and np.isfinite(res.best_val_rmse)


def test_record_test_run_writes_full_year_and_scores_only_valid_days(tmp_path):
    cfg = load_config()
    cfg["paths"]["results"] = str(tmp_path)  # caminho absoluto: não toca nos resultados reais
    idx = pd.date_range("2024-01-01", "2024-12-31", freq="D")
    obs = pd.Series(np.linspace(8, 40, len(idx)), index=idx)
    obs.iloc[[5, 100]] = np.nan  # dias sem dado da estação
    preds = np.column_stack([obs.fillna(20) + 1, obs.fillna(20) + 3])  # 2 seeds
    rows = record_test_run(cfg, "modelo_teste", obs, preds, [1, 2], {"a": 1}, "2011-2023", 0.5)
    assert rows["n"].eq(364).all() and rows["mb"].tolist() == pytest.approx([1.0, 3.0])
    out = load_predictions(cfg, "modelo_teste")
    assert len(out) == 366 and out["pred"].notna().all() and out["obs"].isna().sum() == 2
    assert out.columns.tolist() == ["obs", "pred", "seed_1", "seed_2"]
    record_test_run(
        cfg, "modelo_teste", obs, preds, [1, 2], {"a": 1}, "2011-2023", 0.5
    )  # reexecutar não duplica
    assert (pd.read_csv(tmp_path / "benchmark.csv")["model"] == "modelo_teste").sum() == 2
