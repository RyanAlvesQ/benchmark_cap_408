"""Gráficos compartilhados pelos notebooks."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from src.config import resolve
from src.stats import kde_mode


def set_style() -> None:
    """Estilo único para todos os gráficos."""
    sns.set_theme(style="whitegrid", context="notebook", palette="deep")
    plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 150, "axes.titlesize": 11})


def save_fig(fig: Figure, name: str, cfg: dict[str, Any]) -> None:
    """Grava a figura em ``results/figures/<name>.png``."""
    folder = resolve(cfg, "results") / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.png", bbox_inches="tight")


def _grid(n: int, ncols: int, w: float = 4.4, h: float = 3.3) -> tuple[Figure, list[Axes]]:
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(w * ncols, h * nrows), squeeze=False)
    flat = list(axes.ravel())
    for ax in flat[n:]:
        ax.set_visible(False)
    return fig, flat[:n]


def hist_kde_grid(df: pd.DataFrame, ncols: int = 3, bins: int = 40) -> Figure:
    """Histograma + KDE por coluna, com média (tracejada), mediana (pontilhada) e moda (cheia)."""
    fig, axes = _grid(df.shape[1], ncols)
    for ax, col in zip(axes, df.columns, strict=True):
        x = df[col].dropna()
        sns.histplot(x, bins=bins, stat="density", kde=True, ax=ax, color="C0", edgecolor="white")
        ax.axvline(x.mean(), color="C3", ls="--", lw=1.2, label="média")
        ax.axvline(x.median(), color="C2", ls=":", lw=1.6, label="mediana")
        ax.axvline(kde_mode(x), color="k", ls="-", lw=1, label="moda")
        ax.set_title(f"{col}  (assimetria {x.skew():.2f})")
        ax.set_xlabel("")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    return fig


def box_by(ax: Axes, x: pd.Series, by: pd.Index | pd.Series, xlabel: str) -> None:
    """Boxplot de ``x`` agrupado por ``by`` (ano, mês, hora...)."""
    data = pd.DataFrame({"v": x.to_numpy(), "g": np.asarray(by)}).dropna()
    sns.boxplot(data=data, x="g", y="v", ax=ax, color="C0", fliersize=1.5, linewidth=0.8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("")


def timeseries_ma(ax: Axes, x: pd.Series, windows: tuple[int, ...] = (30, 365)) -> None:
    """Série diária (cinza) com médias móveis centradas."""
    ax.plot(x.index, x.to_numpy(), color="0.6", lw=0.4, alpha=0.7, label="diário")
    for i, w in enumerate(windows):
        ma = x.rolling(w, center=True, min_periods=w // 2).mean()
        ax.plot(ma.index, ma.to_numpy(), lw=1.6, color=f"C{i + 1}", label=f"média móvel {w} d")
    ax.legend(fontsize=8, loc="upper right")


def year_series_figure(
    obs: pd.Series,
    preds: np.ndarray,
    label: str,
    color: str,
    cfg: dict[str, Any],
    name: str,
    zoom: tuple[str, str] = ("2024-07-15", "2024-10-15"),
) -> Figure:
    """Série de 2024 do modelo contra a estação de Congonhas (todos os dias do ano).

    Em cima, o ano inteiro; embaixo, o período de fumaça ampliado. Linha preta: estação (quebra nos
    dias sem dado, marcados por traços cinza no eixo). Linha colorida: média das seeds; faixa:
    mínimo
    e máximo entre seeds. RMSE e correlação (nos dias com dado da estação) vão no título.
    """
    set_style()  # o optuna.visualization.matplotlib troca o estilo global para ggplot
    p = np.asarray(preds, float).reshape(len(obs), -1)
    mean = p.mean(axis=1)
    ok = obs.notna().to_numpy()
    o = obs.to_numpy()
    rmse = float(np.sqrt(np.mean((mean[ok] - o[ok]) ** 2)))
    per_seed = float(np.sqrt(np.mean((p[ok] - o[ok, None]) ** 2, axis=0)).mean())
    r = float(np.corrcoef(mean[ok], o[ok])[0, 1])
    fig, axes = plt.subplots(2, 1, figsize=(13, 7))
    for ax, (lo, hi) in zip(
        axes,
        ((obs.index.min(), obs.index.max()), tuple(map(pd.Timestamp, zoom))),
        strict=True,
    ):
        sel = (obs.index >= lo) & (obs.index <= hi)
        idx = obs.index[sel]
        ax.plot(idx, o[sel], color="k", lw=1.6, label="estação Congonhas (observado)")
        ax.plot(idx, mean[sel], color=color, lw=1.3, label=f"{label} (média das seeds)")
        if p.shape[1] > 1:
            ax.fill_between(
                idx,
                p[sel].min(axis=1),
                p[sel].max(axis=1),
                color=color,
                alpha=0.2,
                label="faixa entre seeds",
            )
        miss = idx[~ok[sel]]
        ax.plot(
            miss,
            np.full(len(miss), ax.get_ylim()[0]),
            "|",
            color="0.4",
            ms=9,
            label="dia sem dado da estação",
        )
        ax.axhline(cfg["evaluation"]["who_daily_threshold"], color="0.5", ls="--", lw=0.8)
        ax.set_ylabel("MP2,5 diário (µg/m³)")
    if p.shape[1] > 1:
        stat = (
            f"RMSE da média das seeds = {rmse:.2f}, médio por seed = {per_seed:.2f} µg/m³, "
            f"r = {r:.2f}"
        )
    else:
        stat = f"RMSE = {rmse:.2f} µg/m³, r = {r:.2f}"
    axes[0].set_title(f"{label} × estação de Congonhas em 2024 ({stat})")
    axes[1].set_title("Período de fumaça (meados de julho a meados de outubro)")
    axes[0].legend(ncol=4, fontsize=8, loc="upper left")
    fig.tight_layout()
    save_fig(fig, name, cfg)
    return fig


_CURVE_COLORS = {"treino": "C0", "validação": "C1", "teste": "C3"}


def learning_curves_figure(
    panels: list[tuple[str, dict[str, np.ndarray]]],
    chosen: int,
    xlabel: str,
    label: str,
    cfg: dict[str, Any],
    name: str,
) -> Figure:
    """Curvas de aprendizado (RMSE × época ou nº de árvores) de treino, validação e teste.

    Cada painel é ``(título, {conjunto: array[n_seeds, n_passos]})``; a linha é a média das seeds e
    a
    faixa, o mínimo e o máximo entre seeds. A linha vertical marca o ponto escolhido na validação
    (``chosen``). O teste aparece **só como diagnóstico** (não decide época nem hiperparâmetros).
    """
    set_style()  # o optuna.visualization.matplotlib troca o estilo global para ggplot
    fig, axes = plt.subplots(
        1, len(panels), figsize=(6.6 * len(panels), 4.2), squeeze=False, sharey=True
    )
    for ax, (title, curves) in zip(axes[0], panels, strict=True):
        for key, arr in curves.items():
            color = _CURVE_COLORS.get(key.split(" ")[0], "C2")
            steps = np.arange(1, arr.shape[1] + 1)
            ax.plot(steps, arr.mean(axis=0), color=color, lw=1.6, label=key)
            if arr.shape[0] > 1:
                ax.fill_between(steps, arr.min(axis=0), arr.max(axis=0), color=color, alpha=0.18)
        ax.axvline(chosen, color="k", ls="--", lw=1, label=f"ponto escolhido ({chosen})")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(xlabel)
        ax.legend(fontsize=8)
    arrays = [arr for _, curves in panels for arr in curves.values()]
    low = 0.92 * min(a.mean(axis=0).min() for a in arrays)
    high = 1.05 * float(np.percentile(np.concatenate([a.max(axis=0) for a in arrays]), 95))
    axes[0][0].set_ylim(low, high)  # corta picos isolados de uma seed nas primeiras épocas
    axes[0][0].set_ylabel("RMSE (µg/m³)")
    fig.suptitle(
        f"Curvas de aprendizado: {label} (linha = média das seeds; faixa = mín–máx)", y=1.02
    )
    fig.tight_layout()
    save_fig(fig, name, cfg)
    return fig


def corr_heatmap(ax: Axes, df: pd.DataFrame, method: str) -> None:
    """Mapa de correlação (``pearson`` ou ``spearman``), pares completos."""
    sns.heatmap(
        df.corr(method=method),  # type: ignore[arg-type]
        annot=True,
        fmt=".2f",
        vmin=-1,
        vmax=1,
        cmap="RdBu_r",
        square=True,
        cbar=False,
        ax=ax,
        annot_kws={"size": 8},
    )
    ax.set_title(method.capitalize())
