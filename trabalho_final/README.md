# Estimativa diária de MP2,5 em Congonhas a partir da reanálise do SISAM

Trabalho final de CAP-408 (INPE). Estima o MP2,5 diário medido na estação CETESB Congonhas
(São Paulo-SP) a partir de dados tabulares da reanálise do SISAM para o município, comparando
XGBoost, MLP e LSTM (PyTorch) com baselines (reanálise bruta, climatologia, regressão linear e
Random Forest). Teste: ano de 2024. O protocolo completo, as decisões e os resultados estão no
[CLAUDE.md](CLAUDE.md).

## Uso

```bash
# na raiz do repositório (uma pasta acima): python -m venv .venv e ativar
cd trabalho_final
python -m pip install -r requirements.txt   # versões fixadas (instala também o pm25bench, da pasta acima)
python -m src.fetch                         # baixa os dados (SHA-256 verificado) para data/raw
python -m src.run_all                       # executa os 8 notebooks, em ordem
python -m pytest                            # testes
```

`python -m src.run_all` aceita etapas (`eda`, `baselines`, `xgb`, `mlp`, `lstm`, `compare`), por
exemplo `python -m src.run_all baselines xgb`; `--list` mostra todas. Com `make` instalado, os alvos
`make setup`, `make all` etc. chamam o mesmo executor (o Windows não traz o `make`). A venv precisa estar
ativada: o kernel do Jupyter resolve o `python` pelo PATH.

Parâmetros (seed, blocos de treino/validação/teste, `n_trials`, cobertura mínima de horas) ficam em
[config.yaml](config.yaml); todos os caminhos são relativos a esta pasta. Para um teste rápido que não
toca nos resultados reais: `PM_N_TRIALS=3 PM_RESULTS_DIR=<pasta> python -m src.run_all xgb`.

## Resultados (teste 2024)

Resumo em [CLAUDE.md](CLAUDE.md#8-resultados) e em `results/tabela_resultados.csv`; análise completa no
notebook `08_comparacao`. A previsão dos 366 dias de 2024 de cada modelo está em
`results/predictions/<modelo>_2024.csv` e todas juntas, com o observado em Congonhas, em
`results/previsoes_2024.csv`; as séries contra a estação, em `results/figures/*_serie_2024*.png`, e as
curvas de aprendizado (treino, validação e teste) dos modelos de ML, em
`results/figures/*_curvas_aprendizado.png`. Todos os modelos usam apenas o MP2,5 da reanálise em *t* e
*t*−1 e o calendário.

## Acompanhando a busca de hiperparâmetros

Cada estudo Optuna é salvo em `results/optuna/<modelo>.db` e pode ser retomado em qualquer
máquina (reexecutar um notebook completa só os trials que faltam):

```bash
optuna-dashboard sqlite:///results/optuna/xgboost.db
```

## Estrutura

```
notebooks/   01_eda_sisam · 02_eda_ground_truth · 03_alinhamento · 04_baselines
             05_xgboost · 06_mlp · 07_lstm · 08_comparacao
src/         código compartilhado (dados, features, métricas, redes, Optuna, gráficos, run_all)
tests/       pytest: regras do protocolo, métricas, redes e registro de resultados
results/     benchmark.csv · previsoes_2024.csv · predictions/ · optuna/ · best_params/ ·
             models/ (fora do git) · figures/
data/        raw/ (fora do git, baixado por `python -m src.fetch`) · processed/
```

Os dados vêm dos repositórios da turma por meio do pacote `pm25bench` (pasta acima), que fixa o
commit e confere o hash de cada arquivo.
