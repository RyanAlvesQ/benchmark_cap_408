"""Executa os notebooks em ordem, sem precisar do ``make`` (útil no Windows).

Uso (com a venv ativada, dentro de ``trabalho_final/``)::

    python -m src.run_all            # tudo: EDA, correlações, MLP, ablação, XGBoost e v2 (dia seguinte)
    python -m src.run_all corr mlp
    python -m src.run_all --list

As variáveis ``PM_N_TRIALS`` e ``PM_RESULTS_DIR`` (ver ``src/config.py``) permitem um teste
rápido que não toca nos resultados reais.
"""

from __future__ import annotations

import subprocess
import sys
import time

from src.config import PROJECT_ROOT

STEPS: dict[str, list[str]] = {
    "eda": ["01_eda_sisam", "02_eda_ground_truth"],
    "corr": ["03_correlacao_pearson", "04_correlacao_spearman"],
    "mlp": ["05_mlp_sisam_congonhas"],
    "abl": ["06_mlp_sisam_congonhas_ablação"],
    "xgb": ["07_xgboost_sisam_congonhas"],
    "v2": ["notebooks_v2/01_mlp_amanha", "notebooks_v2/02_xgboost_amanha", "notebooks_v2/03_comparacao_amanha"],
}


def run_notebook(name: str) -> None:
    """Executa ``notebooks/<name>.ipynb`` (ou ``<pasta>/<nome>.ipynb``) no lugar (``nbconvert --execute --inplace``)."""
    path = PROJECT_ROOT / (name if "/" in name else f"notebooks/{name}")
    path = path.with_suffix(".ipynb")
    cmd = [
        sys.executable,
        "-m",
        "jupyter",
        "nbconvert",
        "--to",
        "notebook",
        "--execute",
        "--inplace",
        "--ExecutePreprocessor.timeout=-1",
        str(path),
    ]
    start = time.time()
    subprocess.run(cmd, check=True, cwd=PROJECT_ROOT, capture_output=True, text=True)
    print(f"  {name:<34} ok ({time.time() - start:.0f} s)", flush=True)


def main(argv: list[str]) -> int:
    if "--list" in argv:
        print("etapas:", ", ".join(STEPS), "| 'all' = todas, na ordem")
        return 0
    wanted = [a for a in argv if a != "all"] or list(STEPS)
    unknown = [a for a in wanted if a not in STEPS]
    if unknown:
        print(f"etapa desconhecida: {unknown}; use --list", file=sys.stderr)
        return 2
    for step in wanted:
        print(f"[{step}]", flush=True)
        for nb in STEPS[step]:
            try:
                run_notebook(nb)
            except subprocess.CalledProcessError as exc:
                print(exc.stderr[-2000:], file=sys.stderr)
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
