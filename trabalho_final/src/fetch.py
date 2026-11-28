"""Baixa os dados brutos para ``data/raw`` reaproveitando o download verificado do pm25bench.

Os arquivos vêm dos repositórios da turma num commit fixo e têm o SHA-256 conferido (pooch).
Depois do download, grava o conjunto diário padronizado (reanálise + estação) em ``data/processed``.
Uso: ``python -m src.fetch`` (chamado por ``make setup``).
"""

from __future__ import annotations

from pm25bench.data.fetch import fetch_data

from src.config import PROJECT_ROOT, load_config, resolve
from src.data import write_processed


def main() -> None:
    cfg = load_config()
    sisam_dir, cetesb_dir = fetch_data(cfg["data"]["station"], dest=resolve(cfg, "raw"))
    print(f"SISAM:  {sisam_dir.relative_to(PROJECT_ROOT)}")
    print(f"CETESB: {cetesb_dir.relative_to(PROJECT_ROOT)}")
    csv, meta = write_processed(cfg)
    print(f"processado: {csv.relative_to(PROJECT_ROOT)} e {meta.name}")


if __name__ == "__main__":
    main()
