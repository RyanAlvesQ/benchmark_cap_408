"""Leitura do ``config.yaml`` e resolução de caminhos relativos à raiz do projeto."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Lê o ``config.yaml`` (por padrão, o da raiz do projeto).

    Variáveis de ambiente permitem rodar sem alterar o arquivo: ``PM_RESULTS_DIR`` redireciona
    ``paths.results`` (testes rápidos que não devem sobrescrever os resultados reais),
    ``PM_N_TRIALS`` limita o nº de trials do Optuna de todos os modelos e ``PM_QUICK=1`` encurta
    épocas, curvas e bootstrap (só para verificar que os notebooks rodam).
    """
    cfg_path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    with cfg_path.open(encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f)
    if os.environ.get("PM_RESULTS_DIR"):
        cfg["paths"]["results"] = os.environ["PM_RESULTS_DIR"]
    if os.environ.get("PM_N_TRIALS"):
        cfg["optuna"]["n_trials"] = dict.fromkeys(
            cfg["optuna"]["n_trials"], int(os.environ["PM_N_TRIALS"])
        )
    if os.environ.get("PM_QUICK") == "1":
        cfg["training"] |= {"max_epochs": 6, "patience": 3, "curve_epochs": 6, "curve_rounds": 20}
        cfg["evaluation"]["n_boot"] = 50
        grid = cfg["search_space"].get("xgboost", {})
        cfg["search_space"]["xgboost"] = {k: v[:1] for k, v in grid.items()}  # 1 combinação
    return cfg


def resolve(cfg: dict[str, Any], key: str) -> Path:
    """Caminho absoluto de ``cfg['paths'][key]``, sempre dentro da raiz do projeto."""
    return PROJECT_ROOT / cfg["paths"][key]
