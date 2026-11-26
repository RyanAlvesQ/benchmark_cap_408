# Previsão diária de MP2,5 em Congonhas a partir da reanálise do SISAM

Trabalho final de CAP-408 (INPE). Prevê o MP2,5 diário de **amanhã** na estação CETESB Congonhas
(São Paulo-SP) usando como entrada **só** o MP2,5 da reanálise do SISAM do município de **hoje e de
ontem**, comparando XGBoost, MLP e LSTM (PyTorch) com baselines (persistência, climatologia, reanálise
bruta, regressão linear e Random Forest). Blocos: treino 2010–2019 (alvo a partir de 2011), validação
2020–2023, teste: todo o ano de 2024. O protocolo completo, as decisões e os resultados estão no
[CLAUDE.md](CLAUDE.md).

## Uso

```bash
cd trabalho_final
py -3.13 -m venv .venv                      # venv local (Python ≥ 3.12; fora do git)
.venv\Scripts\activate                      # Windows (Linux/macOS: source .venv/bin/activate)
python -m pip install -r requirements.txt   # versões fixadas (instala também o pm25bench, da pasta acima)
python -m ipykernel install --user --name pm25-congonhas --display-name "Python (.venv pm25 Congonhas)"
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
toca nos resultados reais: `PM_QUICK=1 PM_N_TRIALS=3 PM_RESULTS_DIR=<pasta> python -m src.run_all mlp`
(`PM_QUICK=1` encurta épocas, curvas e bootstrap; a pasta precisa de uma cópia de
`baselines_validacao.csv`).

## Resultados

Em andamento: os modelos são refeitos **um por vez**, sempre comparados com a **regressão linear** das
mesmas duas entradas (validação cruzada `TimeSeriesSplit` de 4 dobras em 2011–2023; teste = 2024 inteiro).

- Baselines na validação: `04_baselines`, `results/baselines_validacao.csv`.
- **XGBoost** (`05_xgboost`): `XGBRegressor` + grade do scikit-learn. Validação 7,41 × regressão 7,42;
  teste 2024 8,81 × 8,88 µg/m³ (empate). Previsões: `results/predictions/xgboost_2024.csv`.
- **MLP** (`06_mlp`): PyTorch, busca Optuna simples; seção de teste pronta, ainda não executada
  (gerará `results/predictions/mlp_2024.csv`).
- LSTM e a comparação final (`08_comparacao`, ainda da formulação antiga) vêm depois.

Resumo em [CLAUDE.md](CLAUDE.md#8-resultados). Todos os modelos usam apenas o MP2,5 da reanálise em *t* e
*t*−1; perda quadrática (RMSE); redes com pesos iniciais próximos de zero.

## Acompanhando a busca de hiperparâmetros

Cada estudo Optuna é salvo em `results/optuna/<modelo>_<study_tag>.db` (o `study_tag` do
`config.yaml` identifica a formulação) e pode ser retomado em qualquer máquina (reexecutar um notebook
completa só os trials que faltam):

```bash
optuna-dashboard sqlite:///results/optuna/xgboost_t1_v1.db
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
