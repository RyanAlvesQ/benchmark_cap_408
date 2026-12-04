# Estimativa diária de MP2,5 em Congonhas a partir da reanálise do SISAM

Trabalho final de CAP-408 (INPE). Estima o MP2,5 diário medido na estação CETESB Congonhas
(São Paulo-SP) em **2024** a partir das variáveis de reanálise do SISAM para o município (PM2,5, PM10,
O₃, NO₂, CO e SO₂). A linha de trabalho é **explorar a correlação entre os poluentes** (Pearson e
Spearman) para escolher as entradas de uma MLP em PyTorch, comparada a um XGBoost sob o mesmo protocolo. O protocolo, as decisões e os resultados estão
no [CLAUDE.md](CLAUDE.md).

## Uso

```bash
# na raiz do repositório (uma pasta acima): python -m venv .venv e ativar
cd trabalho_final
python -m pip install -r requirements.txt   # versões fixadas (instala também o pm25bench, da pasta acima)
python -m src.fetch                         # baixa os dados (SHA-256 verificado) e gera data/processed
python -m src.run_all                       # executa os notebooks 01 a 07, em ordem
python -m pytest                            # testes
```

`python -m src.run_all` aceita etapas (`eda`, `corr`, `mlp`, `abl`, `xgb`), por exemplo `python -m src.run_all corr mlp`;
`--list` mostra todas. Com `make` instalado, os alvos `make setup`, `make all` etc. chamam o mesmo executor
(o Windows não traz o `make`). A venv precisa estar ativada: o kernel do Jupyter resolve o `python` pelo PATH.

Parâmetros (seed, blocos de treino/validação/teste, parâmetros do MLP) ficam em [config.yaml](config.yaml);
todos os caminhos são relativos a esta pasta. Para um teste rápido que não toca nos resultados reais:
`PM_N_TRIALS=3 PM_RESULTS_DIR=<pasta> python -m src.run_all mlp`.

## Notebooks

| Notebook | O que faz |
|---|---|
| `01_eda_sisam` | EDA da reanálise do SISAM (SP, 2010–2023) |
| `02_eda_ground_truth` | EDA da estação de Congonhas (CETESB, 2011–2023) |
| `03_correlacao_pearson` | Pearson entre as variáveis do SISAM e com a estação, com IC por bootstrap em blocos, nº efetivo de amostras, estabilidade e VIF |
| `04_correlacao_spearman` | o mesmo com Spearman, mais a comparação Pearson × Spearman e o ranking que alimenta a seleção de features |
| `05_mlp_sisam_congonhas` | MLP com lag adaptada do notebook-base `02_MLP_SPM_com_lag`: entradas do SISAM, alvo a estação, teste 2024 |
| `06_mlp_sisam_congonhas_ablação` | ablação das entradas da MLP (só PM2,5; + CO e SO₂; + NO₂; + O₃), sem o PM10 (redundante), cada conjunto com a própria busca; diferenças com IC pareado e Diebold–Mariano |
| `07_xgboost_sisam_congonhas` | XGBoost com o mesmo protocolo da MLP (entradas, divisão, janelas do Optuna, `TimeSeriesSplit`, seeds), comparado à MLP com IC pareado e Diebold–Mariano |
| `02_MLP_SPM_com_lag` | notebook-base original (RJ), mantido só como referência |

**`notebooks_v2/` — previsão do dia seguinte (t+1)** com a reanálise de t e t−1 (lags 1 e 2 em relação ao dia alvo; nunca o mesmo dia):

| Notebook | O que faz |
|---|---|
| `01_mlp_amanha` | MLP (protocolo do 05) com dois conjuntos de entradas: os 4 poluentes de maior \|ρ\| em t e t−1 (8 entradas) e as 4 *features* de maior \|ρ\| (4 entradas) |
| `02_xgboost_amanha` | XGBoost com o mesmo protocolo e os mesmos conjuntos |
| `03_comparacao_amanha` | MLP × XGBoost × regressão linear × persistência contra a estação, IC pareado, Diebold–Mariano, custo de prever amanhã (v1 × v2), erro por mês |

Resultados em `results/v2/`. Rodar: `python -m src.run_all v2`.

## Resultados

Correlações em `results/correlacao_*.csv`; previsão do MLP para os 366 dias de 2024 em
`results/predictions/mlp_sisam_2024.csv` (e as 5 seeds em `mlp_sisam_2024_seeds.csv`); ablação em `results/ablacao_entradas*.csv` e `results/predictions/ablacao_2024.csv`; XGBoost em `results/predictions/xgb_sisam_2024_seeds.csv` e `results/xgb_sisam_entradas.csv`; figuras em
`results/figures/`. O resumo e a discussão estão no [CLAUDE.md](CLAUDE.md#8-resultados) e no fim de cada notebook.
Os resultados da versão anterior (baselines, XGBoost, MLP e LSTM só com PM2,5) foram removidos e podem ser
recuperados do commit `cc1d4db`.

## Acompanhando a busca de hiperparâmetros

Cada estudo Optuna é salvo em `results/optuna/<modelo>.db` e pode ser retomado em qualquer
máquina (reexecutar um notebook completa só os trials que faltam):

```bash
optuna-dashboard sqlite:///results/optuna/mlp_sisam.db
```

## Estrutura

```
notebooks/   01_eda_sisam · 02_eda_ground_truth · 03_correlacao_pearson · 04_correlacao_spearman
             05_mlp_sisam_congonhas · 06_mlp_sisam_congonhas_ablação · 07_xgboost_sisam_congonhas
             02_MLP_SPM_com_lag (referência)
notebooks_v2/ 01_mlp_amanha · 02_xgboost_amanha · 03_comparacao_amanha (dia seguinte; saídas em results/v2/)
src/         código compartilhado (dados, correlação, gráficos, run_all) e módulos legados do pipeline anterior
tests/       pytest: correlações, regras do protocolo, métricas, redes e registro de resultados
results/     correlacao_*.csv · predictions/ · optuna/ · figures/ · models/ (fora do git)
data/        raw/ (fora do git, baixado por `python -m src.fetch`) · processed/
```

Os dados vêm dos repositórios da turma por meio do pacote `pm25bench` (pasta acima), que fixa o
commit e confere o hash de cada arquivo.
