"""Tabelas do artigo a partir das previsões gravadas (nenhum modelo é treinado aqui).

Lê ``results/predictions`` e grava ``results/artigo_modelos_2024.csv``, com métricas e IC95% (bootstrap em
blocos de 7 dias) dos modelos nos 337 dias de 2024 com dado da estação, e as diferenças pareadas contra a MLP.
Uso (com a venv ativada, dentro de ``trabalho_final/``)::

    python -m src.paper_tables
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.config import load_config, resolve
from src.metrics import block_bootstrap_rmse, diebold_mariano, paired_rmse_diff_ci, week_blocks


def metrics(obs: np.ndarray, pred: np.ndarray, blocks: np.ndarray, cfg: dict[str, Any]) -> dict[str, float]:
    """RMSE (com IC95% em blocos), MAE, R², viés médio e r de Pearson."""
    ev = cfg["evaluation"]
    lo, hi = block_bootstrap_rmse(obs, pred[:, None], blocks, ev["n_boot"], cfg["project"]["seed"])
    err = pred - obs
    return {
        "RMSE": float(np.sqrt(np.mean(err**2))), "IC95% inf": lo, "IC95% sup": hi,
        "MAE": float(np.mean(np.abs(err))), "R2": float(1 - np.sum(err**2) / np.sum((obs - obs.mean()) ** 2)),
        "viés": float(np.mean(err)), "r": float(np.corrcoef(pred, obs)[0, 1]),
    }  # fmt: skip


def main() -> None:
    cfg = load_config()
    pred_dir = resolve(cfg, "results") / "predictions"
    base = pd.read_csv(pred_dir / "baselines_2024.csv", parse_dates=["Date"])
    xgb = pd.read_csv(pred_dir / "xgb_sisam_2024_seeds.csv", parse_dates=["Date"])
    assert (base["Date"].values == xgb["Date"].values).all()
    models = {
        "reanálise bruta (sem ML)": base["reanalise_bruta"].to_numpy(),
        "regressão linear, só PM2,5": base["linear_pm25"].to_numpy(),
        "regressão linear, 4 entradas": base["linear_4"].to_numpy(),
        "XGBoost, 4 entradas": xgb["PM2.5_pred_conjunto"].to_numpy(),
        "MLP, 4 entradas": base["mlp"].to_numpy(),
    }
    ok = base["PM2.5_true"].notna().to_numpy()
    obs = base["PM2.5_true"].to_numpy()[ok]
    blocks = week_blocks(pd.DatetimeIndex(base["Date"][ok]), cfg["evaluation"]["block_days"])
    tab = pd.DataFrame({k: metrics(obs, v[ok], blocks, cfg) for k, v in models.items()}).T
    mlp = models["MLP, 4 entradas"][ok]
    rows = {}
    for k, v in models.items():
        if k.startswith("MLP") or k.startswith("reanálise"):
            continue
        d, lo, hi = paired_rmse_diff_ci(obs, v[ok], mlp, blocks, cfg["evaluation"]["n_boot"], cfg["project"]["seed"])
        _, p = diebold_mariano((v[ok] - obs) ** 2, (mlp - obs) ** 2, cfg["evaluation"]["dm_max_lag"])
        rows[k] = {"RMSE(modelo) − RMSE(MLP)": d, "IC95% inf": lo, "IC95% sup": hi, "p (Diebold–Mariano)": p}
    diff = pd.DataFrame(rows).T
    out = resolve(cfg, "results")
    tab.to_csv(out / "artigo_modelos_2024.csv", encoding="utf-8-sig")
    diff.to_csv(out / "artigo_diferencas_mlp_2024.csv", encoding="utf-8-sig")
    pd.options.display.float_format = "{:.3f}".format
    pd.options.display.width = 200
    print(f"{ok.sum()} dias de 2024 com dado da estação")
    print(tab)
    print(diff)


if __name__ == "__main__":
    main()
