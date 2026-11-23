# Uso: ative a venv e rode `make <alvo>` dentro de trabalho_final/.
# No Windows o `make` não vem instalado (ex.: `choco install make`); sem ele, execute os
# comandos de cada alvo manualmente.

PYTHON ?= python
RUN     = $(PYTHON) -m src.run_all   # executor dos notebooks (funciona sem `make` também)

# Teste rápido sem tocar nos resultados reais (ver src/config.py):
#   PM_N_TRIALS=3 PM_RESULTS_DIR=/tmp/pm_teste make xgb

.PHONY: setup eda baselines xgb mlp lstm compare all

setup:                       ## instala dependências e baixa os dados (SHA-256 verificado)
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m src.fetch

eda:                         ## EDA dos dois conjuntos + alinhamento (etapas 2 e 3)
	$(RUN) eda

baselines:                   ## baselines (etapa 3)
	$(RUN) baselines

xgb:                         ## XGBoost (etapa 4)
	$(RUN) xgb

mlp:                         ## MLP (etapa 5)
	$(RUN) mlp

lstm:                        ## LSTM (etapa 6)
	$(RUN) lstm

compare:                     ## tabela e figuras finais (etapa 7)
	$(RUN) compare

all: setup eda baselines xgb mlp lstm compare
