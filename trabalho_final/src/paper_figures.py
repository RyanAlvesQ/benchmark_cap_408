"""Figuras compactas do artigo (formato de coluna única do template SBC).

Lê só resultados já gerados (``data/processed`` e ``results/predictions``) e grava em
``results/figures/paper_*.png``. Uso (com a venv ativada, dentro de ``trabalho_final/``)::

    python -m src.paper_figures
"""

from __future__ import annotations

from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import load_config, resolve
from src.data import split_bounds
from src.mlp_sisam import POLLUTANTS, TARGET, load_frame

LABELS = {"PM2.5": "MP$_{2,5}$", "PM10": "MP$_{10}$*", "O3": "O$_3$", "NO2": "NO$_2$", "CO": "CO", "SO2": "SO$_2$"}


def heatmaps(cfg: dict[str, Any], out: str) -> None:
    """Dois mapas de Spearman (lag 0 e lag 1), treino + validação (2011–2023), lado a lado."""
    df = load_frame(cfg)
    b = split_bounds(cfg)
    tv = df[(df["Date"] >= b["train"][0]) & (df["Date"] <= b["val"][1]) & df[TARGET].notna()]
    names = ["Estação", *[LABELS[p] for p in POLLUTANTS]]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)
    for ax, lag, title in zip(axes, (0, 1), ("(a) lag 0: mesmo dia", "(b) lag 1: dia anterior"), strict=True):
        cols = [f"{p}_sisam_lag{lag}" for p in POLLUTANTS]
        corr = tv[[TARGET, *cols]].corr(method="spearman")
        corr.index = corr.columns = names
        sns.heatmap(
            corr, mask=np.triu(np.ones_like(corr, dtype=bool), k=1), annot=True, fmt=".2f", annot_kws={"size": 7},
            cmap="coolwarm", vmin=-1, vmax=1, square=True, linewidths=0.4, cbar=ax is axes[1],
            cbar_kws={"shrink": 0.8, "label": r"$\rho$ de Spearman"}, ax=ax,
        )  # fmt: skip
        ax.set_title(title, fontsize=9)
        ax.tick_params(labelsize=7.5)
        ax.grid(False)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def serie_2024(cfg: dict[str, Any], out: str, arquivo: str = "mlp_sisam_2024_seeds.csv", modelo: str = "MLP", cor: str = "C3") -> None:
    """Série de 2024: estação de Congonhas × modelo (média das seeds), com a faixa entre seeds."""
    res = resolve(cfg, "results") / "predictions"
    d = pd.read_csv(res / arquivo, parse_dates=["Date"])
    seeds = d.filter(like="seed_")
    fig, ax = plt.subplots(figsize=(7.2, 2.3), constrained_layout=True)
    ax.axvspan(pd.Timestamp("2024-08-01"), pd.Timestamp("2024-09-30"), color="0.9", lw=0, label="ago.–set. (fumaça)")
    ax.axhline(cfg["evaluation"]["who_daily_threshold"], color="0.5", ls="--", lw=0.8, label="OMS (15 µg/m$^3$)")
    ax.fill_between(d["Date"], seeds.min(axis=1), seeds.max(axis=1), color=cor, alpha=0.25, lw=0)
    ax.plot(d["Date"], d["PM2.5_true"], color="k", lw=0.9, label="estação de Congonhas")
    ax.plot(d["Date"], d["PM2.5_pred_conjunto"], color=cor, lw=0.9, label=f"{modelo} (média das 5 seeds)")
    ax.set_ylabel("MP$_{2,5}$ diário (µg/m$^3$)", fontsize=8)
    ax.tick_params(labelsize=8)
    ax.margins(x=0.01)
    meses = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]
    ticks = pd.date_range("2024-01-01", "2024-12-01", freq="MS")
    ax.set_xticks(ticks)
    ax.set_xticklabels([meses[t.month - 1] for t in ticks])
    ax.set_xlabel("2024", fontsize=8)
    ax.legend(fontsize=7, ncol=2, loc="upper left", frameon=False)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    fig_dir = resolve(cfg, "results") / "figures"
    heatmaps(cfg, str(fig_dir / "paper_heatmaps_spearman.png"))
    serie_2024(cfg, str(fig_dir / "paper_serie_2024.png"))
    serie_2024(cfg, str(fig_dir / "paper_serie_2024_xgb.png"), "xgb_sisam_2024_seeds.csv", "XGBoost", "C0")
    print("figuras do artigo gravadas em", fig_dir)


if __name__ == "__main__":
    main()
