"""Carregamento dos dados brutos (SISAM e CETESB), do alvo diário e dos blocos de tempo."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd
from pm25bench.data.cetesb import daily_mean, read_station_hourly
from pm25bench.data.sisam import read_sisam, sisam_files

from src.config import resolve


def load_sisam(cfg: dict[str, Any]) -> pd.DataFrame:
    """Reanálise diária do município (índice ``date``, colunas ``rea_*``), sem filtro de período."""
    return read_sisam(sisam_files(resolve(cfg, "raw") / "sisam"), cfg["data"]["cd_mun"])


def load_cetesb_hourly(cfg: dict[str, Any]) -> pd.Series:
    """MP2,5 horário da estação (µg/m³), no horário original da CETESB (hora 24 = 00:00 de D+1)."""
    return read_station_hourly(resolve(cfg, "raw") / "cetesb", cfg["data"]["station"])


def min_hours(cfg: dict[str, Any]) -> int:
    """Horas válidas mínimas da média diária (``min_coverage`` × 24, arredondado para cima)."""
    return math.ceil(cfg["data"]["min_coverage"] * 24)


def hours_per_day(hourly: pd.Series) -> pd.Series:
    """Nº de horas válidas por dia CETESB (01:00 de D a 00:00 de D+1); 0 nos dias sem registro."""
    shifted = hourly.dropna()
    shifted.index = (pd.DatetimeIndex(shifted.index) - pd.Timedelta(hours=1)).normalize()
    counts = shifted.groupby(level=0).size()
    full = pd.date_range(counts.index.min(), counts.index.max(), freq="D")
    counts = counts.reindex(full, fill_value=0)
    counts.index.name = "date"
    return counts.rename("n_horas")


def split_bounds(cfg: dict[str, Any]) -> dict[str, tuple[pd.Timestamp, pd.Timestamp]]:
    """Limites inclusivos (primeiro e último dia) dos blocos ``train``, ``val`` e ``test``."""
    out = {}
    for name in ("train", "val", "test"):
        years = cfg["split"][name]
        out[name] = (pd.Timestamp(f"{years[0]}-01-01"), pd.Timestamp(f"{years[-1]}-12-31"))
    return out


def build_dataset(cfg: dict[str, Any]) -> pd.DataFrame:
    """Tabela diária padronizada: toda a reanálise do SISAM, o alvo e o bloco de cada dia.

    Colunas: ``rea_*`` (µg/m³; CO em ppm), ``obs_pm2_5`` (µg/m³; NaN sem alvo), ``n_horas_validas``
    (horas válidas do dia CETESB) e ``bloco`` (``pre_alvo``, ``treino``, ``validacao`` ou
    ``teste``).
    """
    sisam = load_sisam(cfg)
    hourly = load_cetesb_hourly(cfg)
    df = sisam.join(daily_target(cfg, hourly).rename("obs_pm2_5"))
    df["n_horas_validas"] = hours_per_day(hourly).reindex(df.index, fill_value=0).astype(int)
    df["bloco"] = "pre_alvo"
    for name, label in (("train", "treino"), ("val", "validacao"), ("test", "teste")):
        lo, hi = split_bounds(cfg)[name]
        df.loc[lo:hi, "bloco"] = label
    df.index.name = "data"
    return df


def write_processed(cfg: dict[str, Any]) -> tuple[Path, Path]:
    """Grava ``data/processed/pm25_congonhas_diario.csv`` e o ``metadata.json`` de proveniência."""
    import hashlib
    import json
    from datetime import date

    import pm25bench
    from pm25bench.data import fetch

    out = resolve(cfg, "processed")
    out.mkdir(parents=True, exist_ok=True)
    df = build_dataset(cfg)
    csv = out / "pm25_congonhas_diario.csv"
    df.to_csv(csv, float_format="%.4f")
    meta = {
        "arquivo": csv.name,
        "gerado_em": date.today().isoformat(),
        "linhas": len(df),
        "periodo": [df.index.min().date().isoformat(), df.index.max().date().isoformat()],
        "sha256": hashlib.sha256(csv.read_bytes()).hexdigest(),
        "fontes": {
            "alvo": {
                "nome": "CETESB QUALAR, estação 73 Congonhas, MP2,5 horário",
                "repositorio": f"{fetch.CETESB_REPO}@{fetch.CETESB_REF}",
            },
            "entrada": {
                "nome": "SISAM/INPE, reanálise CAMS diária por município (normal, não calibrada)",
                "repositorio": f"{fetch.SISAM_REPO}@{fetch.SISAM_REF}",
                "municipio": cfg["data"]["cd_mun"],
                "grade_original": "0,75° x 0,75°, passo de 3 h (informado pelo autor)",
            },
        },
        "unidades": {"rea_*": "µg/m³ (rea_co em ppm)", "obs_pm2_5": "µg/m³"},
        "fuso": "dia local (UTC-3), conforme o autor; deslocamento temporal no notebook 03",
        "media_diaria_alvo": f">= {min_hours(cfg)} h válidas de 24 (dia CETESB 01:00–00:00)",
        "blocos": cfg["split"],
        "software": {"pm25bench": pm25bench.__version__},
    }
    (out / "metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return csv, out / "metadata.json"


def daily_target(cfg: dict[str, Any], hourly: pd.Series) -> pd.Series:
    """Média diária (µg/m³) no calendário completo de ``first_year`` (2011) ao fim do teste.

    ``NaN`` nos dias com menos de ``min_hours`` horas válidas: esses dias não têm alvo e não
    entram em treino, validação nem teste (sem imputação). O treino pode começar antes (2010, só
    como entrada); o alvo começa no primeiro ano com dado da estação.
    """
    bounds = split_bounds(cfg)
    start = max(bounds["train"][0], pd.Timestamp(f"{cfg['data']['first_year']}-01-01"))
    calendar = pd.date_range(start, bounds["test"][1], freq="D")
    return daily_mean(hourly, min_hours=min_hours(cfg)).reindex(calendar).rename("obs")
