# Uso: ative a venv e rode `make <alvo>` dentro de trabalho_final/.
# No Windows o `make` não vem instalado (ex.: `choco install make`); sem ele, use
# `python -m src.run_all [etapa]` (o `make` chama o mesmo executor).

PYTHON ?= python
RUN     = $(PYTHON) -m src.run_all   # executor dos notebooks (funciona sem `make` também)

# Teste rápido sem tocar nos resultados reais (ver src/config.py):
#   PM_N_TRIALS=3 PM_RESULTS_DIR=/tmp/pm_teste make mlp

.PHONY: setup eda corr mlp abl xgb all test

setup:                       ## instala dependências, baixa os dados (SHA-256 verificado) e gera o conjunto processado
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m src.fetch

eda:                         ## EDA do SISAM e da estação (notebooks 01 e 02)
	$(RUN) eda

corr:                        ## correlações de Pearson e de Spearman entre as variáveis do SISAM (03 e 04)
	$(RUN) corr

mlp:                         ## MLP com lag: SISAM -> estação de Congonhas, teste 2024 (05)
	$(RUN) mlp

abl:                         ## ablação das entradas da MLP (06)
	$(RUN) abl

xgb:                         ## XGBoost com o protocolo da MLP (07)
	$(RUN) xgb

test:                        ## testes unitários
	$(PYTHON) -m pytest

all: setup eda corr mlp abl xgb
