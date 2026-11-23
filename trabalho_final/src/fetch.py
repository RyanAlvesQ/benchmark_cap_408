"""Baixa os dados brutos para ``data/raw`` reaproveitando o download verificado do pm25bench.

Os arquivos vêm dos repositórios da turma num commit fixo e têm o SHA-256 conferido (pooch).
Uso: ``python -m src.fetch`` (chamado por ``make setup``).
"""

from __future__ import annotations

from pm25bench.data.fetch import fetch_data

from src.config import PROJECT_ROOT, load_config, resolve


def main() -> None:
    cfg = load_config()
    sisam_dir, cetesb_dir = fetch_data(cfg["data"]["station"], dest=resolve(cfg, "raw"))
    print(f"SISAM:  {sisam_dir.relative_to(PROJECT_ROOT)}")
    print(f"CETESB: {cetesb_dir.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
