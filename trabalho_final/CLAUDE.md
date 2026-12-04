# CLAUDE.md — Estimativa diária de MP2,5 em Congonhas a partir da reanálise do SISAM

Memória do projeto. Atualizar ao final de toda mudança relevante (novo notebook, decisão ou
resultado). Sem dados brutos, credenciais nem caminhos absolutos.

## 1. Visão geral e pergunta de pesquisa

Trabalho final de CAP-408 (Mestrado em Computação Aplicada, INPE).

**Rumo atual (desde 2026-11-27).** Explorar a **correlação entre os poluentes** da reanálise do SISAM
(PM2,5, PM10, O₃, NO₂, CO e SO₂ para o município de São Paulo), medida com **Pearson e Spearman**, para
ajudar o modelo de material particulado, e estimar com uma **MLP** (PyTorch) o MP2,5 diário medido na
estação CETESB Congonhas em **2024**.

**Perguntas.** (i) Como os poluentes da reanálise se relacionam entre si e com a estação, e com que
incerteza? (ii) Uma MLP alimentada por poluentes escolhidos por Spearman reproduz a série de 2024 da
estação muito melhor que a reanálise bruta? (iii) Os outros poluentes ajudam além do PM2,5?

**Entradas.** Variáveis de reanálise do SISAM com lags 0 e 1 (hoje e ontem; **nunca dias futuros**),
escolhidas por |ρ| de Spearman no período treino + validação (top-4), **sem o PM10** (o PM2,5 é parte do PM10 e a reanálise traz o
PM10 como cópia do PM2,5: entrada redundante; ele segue nas análises de correlação). **Nenhuma defasagem da estação entra.**
O modelo é uma adaptação do notebook-base `02_MLP_SPM_com_lag` (MLP para o PM2,5 do RJ); os passos dele foram mantidos.

**Histórico.** Até 2026-11-22 o projeto estimava a estação só com o PM2,5 da reanálise (baselines, XGBoost,
MLP, LSTM e comparação; melhor RMSE de 6,82 µg/m³ em 2024). Esse pipeline e seus resultados foram **removidos a
pedido do mestrando** em 2026-11-27 e estão no commit `cc1d4db` do repositório. Os módulos de apoio
dele em `src/` (`nn`, `tuning`, `baselines`, `metrics`, `benchmark`, `features`) ficaram como legado, com testes.

Este projeto vive em `trabalho_final/` dentro do repositório do benchmark da turma (`pm25bench`,
pasta acima) e reutiliza seus leitores e o download verificado por hash. O protocolo daqui
(treino 2011–2020, validação 2021–2023, teste 2024) **difere** do contrato v0.1 do `pm25bench`
(teste 2022–2024, contexto de 7 dias, defasagens de `obs`); os resultados não são comparáveis
entre os dois sem ressalva.

### Contexto da disciplina (slides `CAP-408-Ryan_Alves.pptx` e critérios de nota)

Ciclo exigido: dados → processamento → análise → incerteza → FAIR → comunicação. Entregas:
relatório de 8–12 páginas (template SBC), código (README, dependências, `src/`, `notebooks/`,
`figures/`, `results/`, descrição de acesso aos dados) e apresentação (12 min + 8 min de
discussão). **Pesos:** problema científico 10%, dados e organização 10%, análise exploratória
10%, **computação científica 15%**, **metodologia e análise 15%**, **erros e incertezas 15%**,
FAIR e reprodutibilidade 10%, discussão científica 10%, apresentação 5%. "Machine learning não
domina a nota": um estudo de validação, estatístico ou de processamento pode obter nota máxima.
Os slides pedem: baseline (ex.: persistência → regressão linear → random forest), 4–6 figuras
principais, cada gráfico com uma pergunta, e interpretação das *causas* do erro.
**Tudo neste projeto é mutável nesta fase**; as decisões da seção 4 valem até serem revistas explicitamente.

## 2. Papel do Claude e regras de trabalho

- Atuar como professor orientador (PhD em ML e modelagem atmosférica), explicando decisões
  metodológicas e riscos (vazamento, viés, sobreajuste) nas células markdown (em português,
  texto objetivo e impessoal).
- **Não avançar de etapa sem a confirmação do mestrando**, salvo pedido explícito de executar uma sequência.
- Não presumir nomes de colunas, unidades ou fuso: registrar o que foi verificado; perguntar quando ambíguo.
- 2024 não participa de normalização, seleção de variáveis, busca de hiperparâmetros nem
  early stopping; é avaliado uma única vez, no final. A curva de teste nas figuras é só diagnóstico.
- Proibido KFold aleatório. Sem defasagens do ground truth como entrada e sem reanálise de dias futuros.
- Notebooks rodam de cima a baixo (Restart & Run All); código comum em `src/`.
- **Seguir os passos do notebook-base** ao adaptar a MLP; toda diferença fica justificada no notebook.
- **Git (decisão do mestrando, 2026-12-04):** tudo é feito direto na **`main`**; **não criar branches novas** e não apagar as existentes sem
  pedido. Commit e push **só quando o mestrando pedir**. Mensagens de commit em português, no estilo `feat: …`, com a linha de coautoria.
- **PM10 nunca é entrada** (ver seção 4); a análise de correlação com o PM10 fica e a justificativa é escrita.
- **Reprodutibilidade:** seed 42, CPU (`CUDA_VISIBLE_DEVICES=""`, 1 thread); a GPU dá resultados diferentes. Uma execução manual do mestrando
  em GPU não reproduz os números daqui.

## 3. Dados

Inspeção feita em 2026-11-19 sobre os arquivos baixados em `data/raw/` (SHA-256 verificado).

### 3.1 Entradas — SISAM (reanálise)

| Item | Verificado |
|---|---|
| Fonte | SISAM/INPE, reanálise CAMS **normal, não a "Reanálise Calibrada"** (confirmado pelo mestrando em 2026-11-21); repositório da turma (`RyanAlvesQ/benchmark_cap_408`), commit fixo no `pm25bench` |
| Grade original | 0,75° × 0,75° (≈ 80 km), passo de 3 h, todos os passos usados (informado pelo mestrando; o site do SISAM não documenta). O município de SP (≈ 1 500 km²) cabe em 1–2 células |
| Formato | 1 CSV por ano (dentro de ZIP), UTF-8 com BOM; os 645 municípios do estado de SP por arquivo |
| Frequência | **diária** (uma linha por município e dia); não há dado horário |
| Período | 2010-01-01 a 2024-12-31 (5479 dias, sem lacunas nem datas duplicadas) |
| Município usado | `CD_MUN = 3550308` (São Paulo-SP) |
| Colunas originais | `CD_MUN`, `municipio`, `estado`, `data` (dd/mm/aaaa), `pm10_reanalise`, `pm2_5_reanalise`, `o3_reanalise`, `no2_reanalise`, `co_reanalise`, `so2_reanalise` |
| Nomes no `pm25bench` | `rea_pm2_5`, `rea_pm10`, `rea_o3`, `rea_no2`, `rea_co`, `rea_so2` |
| Faltantes | **0%** em todas as variáveis e anos; nenhum valor ≤ 0 |
| Unidades | µg/m³ (confirmado pelo mestrando em 2026-11-19); CO em ppm segundo o `pm25bench` |
| Fuso do dia | dia local, UTC−3 (confirmado pelo mestrando em 2026-11-19); o site rotula as datas de download como UTC e os dados indicam que o "dia" do SISAM está deslocado ≈ 10 h em relação ao dia local (item 10 da seção 3.3) |
| Representatividade | arquivo é por município; o método de agregação (média municipal vs. ponto de grade) **não consta**; o mestrando decidiu não consultar o INPE |

Resumo (São Paulo, 2010–2024): `rea_pm2_5` média 34,4 / mediana 29,9 / máx 232,5;
`rea_pm10` 48,7; `rea_o3` 52,5; `rea_no2` 15,4; `rea_co` 0,29; `rea_so2` 11,8.

### 3.2 Ground truth — CETESB, estação 73 Congonhas

| Item | Verificado |
|---|---|
| Fonte | repositório da turma (`elisarachel/benchmark_pm2_5`), commit fixo no `pm25bench` |
| Formato | 1 CSV por ano em `cetesb/73/<ano>.csv`, colunas `datetime`, `value` |
| Frequência | **horária**; todos os minutos = 0 |
| Período | 2011-01-01 01:00 a 2026-10-08 13:00 (2008–2010 vazios). Uso: 2011–2024 (par com o SISAM) |
| Poluente / unidade | MP2,5 em µg/m³ (confirmado pelo mestrando em 2026-11-19; os arquivos só trazem `value`). Valores inteiros (resolução de 1 µg/m³), mín 0, máx 160; 567 zeros (0,4%) |
| Fuso | horário local, UTC−3 (confirmado pelo mestrando em 2026-11-19); não há dias de 23/25 h, logo não há ajuste de horário de verão nos dados |
| Convenção de hora | a hora 24 é registrada como 00:00 do dia seguinte (há registros em todas as horas 0–23). O dia CETESB D vai de 01:00 de D a 00:00 de D+1 (deslocar −1 h antes de agrupar) |
| Faltantes | não há NaN: horas ausentes simplesmente não têm linha (9554 de 138 229 horas esperadas, ≈ 6,9%) |
| Média diária | regra do `pm25bench.daily_mean`: ≥ 18 h válidas de 24 (`min_coverage = 0,75`); abaixo disso o dia é `NaN` |

Dias sem alvo válido (2011–2024): 411 de 5114 (**8,0%**); por ano, de 2,2% (2011) a 14,5% (2016).
Tratamento: o dia sem alvo **não entra** em treino, validação nem teste (sem imputação do alvo).
As entradas do SISAM são completas, então as sequências da LSTM não têm lacunas de entrada.

A CETESB **não tem alvo em 2010** (0 de 365 dias válidos): o treino supervisionado começa em
2011; o SISAM de 2010 só serve como histórico de entradas (janela da LSTM em jan/2011).

| Bloco (definido pelo mestrando em 2026-11-19) | Dias | Alvo válido | Faltante | Obs. média / p95 | Reanálise média | Dias > 15 µg/m³ |
|---|---|---|---|---|---|---|
| Treino 2011–2020 (SISAM desde 2010) | 3653 | 3362 | 8,0% | 19,6 / 37 | 33,7 | 66% |
| Validação 2021–2023 | 1095 | 1004 | 8,3% | 16,4 / 32 | 33,0 | 47% |
| Teste 2024 | 366 | 337 | 7,9% | 19,2 / 44 | 43,4 | 52% |

### 3.3 Achados da inspeção (riscos)

1. **Viés forte da reanálise:** nos pares válidos (4703 dias) a média da reanálise é 34,6 e a do
   observado 18,9 µg/m³ (razão 1,83). O baseline "reanálise bruta" terá NMB ≈ +80%; o ganho do
   ML é, em grande parte, correção de viés.
2. **2024 é atípico (deslocamento de distribuição):** média observada 19,2 (treino 18,9;
   2022: 15,8; 2023: 16,7), mas a reanálise sobe de ≈ 33,5 (2011–2023) para 43,4 µg/m³. O
   excesso se concentra de abril a setembro (set/2024: reanálise 70,4 vs. 37,3 de média
   histórica; observado 33,5 vs. 22,5), coerente com o período de fumaça de queimadas.
   Não há extrapolação (máx. de 2024 < máx. do treino), mas 35 dias de 2024 ficam acima do
   p99 do treino (83,3 µg/m³). A relação reanálise→observado em episódios de fumaça pode
   diferir da climatologia do treino: o teste de 2024 mede robustez a esse regime, e o erro
   deve ser lido também por mês.
3. **Alinhamento temporal:** correlação diária obs(*t*) × reanálise(*t*+k): k=−2: 0,29; k=−1:
   0,47; **k=0: 0,70**; k=+1: 0,61; k=+2: 0,41. O pico em k=0 sustenta o alinhamento por data
   civil, mas não resolve deslocamentos de poucas horas (dado diário).
4. **Representatividade espacial:** Congonhas é uma estação de tráfego (influência veicular
   local e do aeroporto); o SISAM é um produto municipal. Espera-se subestimação de picos locais
   e diferença sistemática de nível, o que limita o R² alcançável.
5. **Resolução e zeros do alvo:** valores horários inteiros e 0,5% de zeros horários (provável
   limite de detecção). O alvo diário não tem zeros (mín. 3,9 µg/m³): `log1p` é desnecessário.
6. **Relação reanálise→observado não estacionária (EDA, notebook 02):** o observado cai de 23,1
   (2011) para 15,8 µg/m³ (2022) enquanto a reanálise é estável (31,7–36,3); a razão
   reanálise/observado sobe de ≈ 1,5 (2011) para ≈ 2,0–2,1 (2021–2023). Esperado: viés positivo
   (superestimativa) de um modelo ajustado em 2011–2020 nos anos seguintes; ler MB/NMB por ano.
7. **O ciclo semanal está só no alvo (EDA):** o observado tem efeito significativo (domingo ≈ −13%
   frente a seg–sáb; Kruskal-Wallis p ≈ 1e-15); a reanálise não tem (p = 0,91). O dia da semana
   traz informação ausente do SISAM, concentrada no domingo (não senoidal).
8. **Outros poluentes são redundantes com o MP2,5 da reanálise (EDA, notebook 01):** r com
   `rea_pm2_5`: PM10 = 1,00; CO = 0,96; SO₂ = 0,89; NO₂ = 0,85; O₃ ≈ −0,03. Quantificado, com
   incerteza, nos notebooks 03 e 04 (seção 3.4).
9. **Extremos da reanálise:** 2013-09-01 (232,5 µg/m³; a estação mediu 32,6) e 21–24/08/2021
   (124–160 µg/m³; estação 29–43): a reanálise exagera episódios de fumaça em relação à estação
   (análise do pipeline anterior, commit `cc1d4db`).
10. **Deslocamento temporal entre o "dia" do SISAM e o dia local da CETESB (verificado em
    2026-11-21, treino 2011–2020):** variando a janela de 24 h do observado, a correlação com
    `rea_pm2_5(D)` é 0,677 no dia local (deslocamento 0), 0,708 no dia UTC (+3 h) e **máxima
    (0,724) com deslocamento de ≈ +10 h**, ou seja, a janela local de D−1 14:00 a D 14:00. Em
    coerência, `rea_pm2_5(t+1)` informa mais o observado de *t* que `rea_pm2_5(t−1)`: r = 0,59
    contra 0,44; R² linear no treino (descritivo): [t] 0,459; [t, t−1] 0,459; **[t, t+1] 0,508**.
    O dia do SISAM parece representar horas anteriores ao dia local. A hipótese de média com poucos
    instantes (00 e 12 UTC) foi **descartada** pela informação do mestrando de que todos os passos de
    3 h entram; a causa fica em aberto (fase do ciclo diurno do modelo, definição do "dia"). **Decisão
    (2026-11-21): manter o dia local e as entradas *t* e *t*−1; reanálise de *t*+1 não pode ser usada.**
    Fica como limitação que reduz o teto de desempenho (análise do pipeline anterior, commit `cc1d4db`).
11. **Documentação do SISAM** (páginas do site lidas em 2026-11-21; sem menção a EAC4/NRT,
    resolução, agregação municipal, versão ou citação): o site cita "dados de 2010 a dezembro de
    2025", datas de download em **UTC** e uma opção **"Reanálise Calibrada"** para seis municípios,
    incluindo São Paulo, sem dizer com que dados é calibrada. **O mestrando confirmou que baixou a
    reanálise normal**, o que afasta o risco de a entrada conter informação de estações.
12. **Assimilação no CAMS:** fontes secundárias indicam que o CAMS assimila só satélite (AOD do
    MODIS e do AATSR; O₃, CO e NO₂) e nenhum dado químico in situ de superfície; o PM2,5 de superfície
    é campo do modelo, corrigido indiretamente via AOD. Não confirmado na documentação primária
    (página do Confluence retornou 404); ver Inness et al. (2019, ACP) e a aba Documentation do ADS.

### 3.4 Achados das correlações (notebooks 03 e 04; reanálise do SISAM, SP, 2010–2023)

Intervalos de 95% por bootstrap em blocos de 7 dias; o nº efetivo de amostras (Bartlett) é ≈ 2.000 dos
5.113 dias, então só o valor-p ajustado é válido (ex.: O₃–PM2,5 tem p ingênuo 0,026 e ajustado 0,19).

| Par | Pearson | Spearman |
|---|---|---|
| PM2,5 × PM10 | 1,000 | 1,000 |
| PM2,5 × CO | 0,963 | 0,951 |
| PM2,5 × SO₂ | 0,893 | 0,936 |
| PM2,5 × NO₂ | 0,845 | 0,906 |
| PM2,5 × O₃ | −0,031 (IC −0,078 a 0,013) | −0,039 |

- **PM10 é cópia do PM2,5** (VIF ≈ 2.800). CO, SO₂ e NO₂ são muito colineares com ele (mesmo sem o PM10, VIF
  do PM2,5 = 20,7 e do CO = 16,3). Parte da correlação é **estrutural**: os poluentes saem do mesmo modelo.
- **O₃ é o único independente, e instável:** o sinal da correlação com o PM2,5 muda entre anos (−0,22 a +0,18).
- **Extremos não dominam:** winsorizar em P1–P99 muda o Pearson em no máximo 0,023.
- Spearman > Pearson nos pares com NO₂ e SO₂ (até +0,07): relações monotônicas, um pouco curvas.
- **Com a estação (2011–2023):** o **mesmo dia** (lag 0) correlaciona bem mais que o dia anterior (lag 1). Spearman:
  PM2,5 0,638, PM10 0,634, SO₂ 0,624, CO 0,606, NO₂ 0,576 (lag 0) contra 0,33–0,40 (lag 1) e O₃ ≈ 0,22.
  Os intervalos das cinco do mesmo dia se sobrepõem: sem ranking estatisticamente claro entre elas.
- **O critério do notebook-base** (top-4 por |ρ|, sem excluir nada) escolheria PM2,5, PM10, SO₂ e CO do mesmo dia: com o PM10
  duplicado, são **3 sinais distintos**, e o NO₂ (menos redundante) fica de fora.

## 4. Decisões metodológicas

| Data | Decisão | Justificativa |
|---|---|---|
| 2026-11-19 | Alvo = MP2,5 diário, estação 73 (Congonhas) | Único poluente com ground truth nos arquivos; diretriz diária da OMS = 15 µg/m³ |
| 2026-11-19 | Projeto em `trabalho_final/` reutilizando leitores e download do `pm25bench` | Evita duplicar leitura e verificação de hash |
| 2026-11-19 | `min_coverage = 0,75` (18 h); dia sem alvo é **descartado**, sem imputação | Igual ao `pm25bench`; imputar o alvo criaria "verdade" artificial |
| 2026-11-19 | **Divisão por anos (mestrando):** treino 2011–2020 (2010 não tem alvo), validação 2021–2023, teste 2024 | Blocos contínuos de tempo; substitui o 70/15/15 do base para que o teste seja 2024 |
| 2026-11-19 | Nenhum outlier removido ou winsorizado; sem variável de tendência (ano) | Extremos são episódios reais; tendência exigiria extrapolar para 2024 |
| 2026-11-19 | Treino em CPU; GPU NVIDIA do mestrando para buscas pesadas; estudos Optuna em SQLite | A GPU local (Radeon RX 460) não tem CUDA; os estudos são retomáveis entre máquinas |
| 2026-11-21 | **Sem reanálise de *t*+1; dia local mantido; sem e-mail ao INPE** (mestrando) | *t*+1 não existiria em uso em tempo real; o "dia" do SISAM está deslocado ≈ 10 h (seção 3.3, item 10) |
| 2026-11-22 | **Pesos iniciais próximos de zero** nas redes (mestrando): `N(0, σ²)`, vieses nulos, σ buscado pelo Optuna em [1e-4, 5e-2] | Zeros exatos criariam simetria; com muitas camadas o sinal inicial encolhe (o Optuna decide σ) |
| 2026-11-22 | Previsão dos **366 dias** de 2024, CSV e gráfico série × estação; curvas de treino, validação e teste (o teste só como diagnóstico) (mestrando) | Ver a série do ano todo contra a estação; diagnosticar sobreajuste sem decidir nada pelo teste |
| 2026-11-22 | Testes unitários, `ruff.toml`, executor `src/run_all.py` | O Windows desta máquina não tem `make` |
| 2026-11-27 | **Mudança de rumo (mestrando):** apagar baselines, XGBoost, MLP, LSTM, alinhamento e comparação antigos; explorar a correlação entre poluentes do SISAM | Recuperáveis no commit `cc1d4db`; o `src/` do pipeline antigo fica como legado |
| 2026-11-27 | Notebooks: 01/02 EDA, **03 Pearson, 04 Spearman**, **05 MLP**. O base original (`02_MLP_SPM_com_lag`) fica intacto como referência e a adaptação é um arquivo novo (`05_mlp_sisam_congonhas`) | O base não está versionado (única cópia); o prefixo `02_` já pertencia ao EDA do ground truth |
| 2026-11-27 | **Entradas:** os 6 poluentes do SISAM em lag 0 e lag 1 (12 candidatas), top-4 por \|ρ\| de Spearman em 2011–2023 (passo do base) | Spearman do mesmo dia com a estação é 0,58–0,64 contra 0,33–0,40 do dia anterior; `lags: [1]` no `config.yaml` reproduz o base estrito (D só com D−1) |
| 2026-11-27 | **Correlações:** valor-p ajustado por nº efetivo de amostras (Bartlett), IC por bootstrap em blocos de 7 dias, VIF; só 2010/2011–2023 | Séries diárias autocorrelacionadas tornam o p ingênuo otimista; 2024 não orienta nenhuma escolha |
| 2026-11-27 | **MLP, passos do base mantidos:** lags → split → Spearman top-k → arrays → MLP com early stopping (MSE) → janelas deslizantes → Optuna → `TimeSeriesSplit(5)` → treino final no bloco de treino (sem reajuste) → teste; sem calendário; `DataLoader` sem embaralhar | Pedido do mestrando ("siga os passos explícitos do base"); os riscos dos passos mantidos estão no notebook |
| 2026-11-27 | **Ablação das entradas em arquivo separado** (`06_mlp_sisam_congonhas_ablação`; o 05 não foi alterado) e **sem o PM10**: o PM2,5 é parte do PM10 e na reanálise o PM10 é cópia do PM2,5 (mestrando). Conjuntos: só PM2,5; + CO e SO₂; + NO₂; + O₃; top-4 de Spearman sem PM10; controle = seleção do 05 (com PM10). Cada conjunto com a própria busca Optuna; escolha pela validação, teste só relatado | O 05 segue o base à risca (inclui o PM10); a ablação isola o efeito dos outros poluentes. O controle verifica que o módulo `src/mlp_sisam.py` reproduz o 05 |
| 2026-11-29 | **XGBoost (notebook 07, pedido do mestrando) com o protocolo da MLP:** mesmas entradas (top-4 de Spearman), divisão, 6 janelas do Optuna, 40 trials, `TimeSeriesSplit(5)`, treino final só no treino com early stopping na validação e 5 seeds; sem escala; espaço de busca no bloco `xgb_sisam`; extra só com PM2,5 | Comparação justa com a MLP do 05; módulo `src/xgb_sisam.py` reaproveita janelas e seleção de folds de `src/mlp_sisam.py` |
| 2026-12-02 | **PM10 nunca é entrada** (mestrando), em nenhum modelo (MLP 05, ablação 06, XGBoost 07); **a correlação com o PM10 fica nas análises** (notebooks 03 e 04, tabela e mapa de calor do 05) | O PM2,5 é parte do PM10 e, na reanálise, o PM10 é cópia do PM2,5 (r = 1,00; VIF ≈ 2.800): como entrada seria redundante e daria o mesmo sinal duas vezes. Implementado em `mlp_sisam.exclude_inputs`, com `check_inputs` (erro se um poluente excluído voltar às entradas) e teste unitário; o estudo Optuna do 05 passou a ter nome com *hash* das entradas (antes era fixo, e trocar as entradas reaproveitaria o estudo antigo) |
| 2026-11-27 | **Adaptações de custo ao Optuna:** 40 trials (base: 80), 6 folds (base: 12) espaçados em 2021–2023 com janelas de 3 meses (base: 1), até 8 camadas (base: 12), lotes 32–128 (base: 16–64), poda, semente por trial | Série 4× maior que a do base (0,1–1,4 s/época em CPU); janelas de 1 mês dão 12–31 dias e deixam o objetivo ruidoso; os 12 primeiros folds cairiam em 2011–2012 |

**Decisões do pipeline anterior superadas em 2026-11-27** (código legado e resultados no commit `cc1d4db`): só o PM2,5 como
entrada; variáveis de calendário (doy sin/cos, dia da semana one-hot); LSTM com janela de 2 dias; XGBoost e Random
Forest; reajuste final em treino + validação; `gap_days = 7`; Diebold–Mariano com Holm; espaço de busca reduzido
(MLP até 4 camadas × 256).

## 5. Protocolo

1. **Dados:** `data/processed/pm25_congonhas_diario.csv` (reanálise do SISAM para SP + MP2,5 diário de Congonhas),
   gerado por `python -m src.fetch` a partir de `data/raw`.
2. **Divisão:** treino 2011–2020, validação 2021–2023, teste 2024 (blocos de tempo, sem embaralhar o corte).
3. **Entradas:** lag 0 e lag 1 dos poluentes do SISAM **exceto o PM10** (10 candidatas; `mlp_sisam.exclude_inputs` no `config.yaml`,
   verificado por `check_inputs` em todos os modelos); nunca dias futuros; nenhuma defasagem da estação. O PM10 só entra nas
   análises de correlação (notebooks 03 e 04 e tabela/mapa de calor do 05).
4. **Seleção:** top-k = 4 por |ρ| de Spearman com o alvo, **só em treino + validação**.
5. **Escala:** `StandardScaler` ajustado só no treino de cada fold ou conjunto; o alvo fica em µg/m³.
6. **Perda e parada:** MSE; Adam; early stopping pelo MSE de validação.
7. **Optuna:** `TPESampler(seed)` + `MedianPruner`, estudo em `results/optuna/mlp_sisam.db` (retomável); objetivo = MSE
   médio de 6 janelas deslizantes de 3 meses espaçadas em 2021–2023; hiperparâmetros: camadas, largura, taxa de
   aprendizado, *weight decay*, lote, *dropout*, ativação e σ dos pesos iniciais.
8. **Validação robusta:** `TimeSeriesSplit(5)` sobre treino + validação, com os melhores hiperparâmetros.
9. **Treino final:** só no bloco de treino, com early stopping na validação; avaliação única no teste (337 dias com
   dado da estação); previsão dos 366 dias de 2024.
10. **Métricas:** MSE, RMSE, MAE, R², viés médio e Pearson; referência sem ML (reanálise bruta); 5 seeds (estabilidade).
11. **Correlações:** Pearson e Spearman com p ajustado, IC por bootstrap em blocos e VIF (módulo `src/correlation.py`).

## 6. Estrutura e comandos

```
trabalho_final/
├── CLAUDE.md  README.md  requirements.txt  config.yaml  Makefile  .gitignore
├── pytest.ini  ruff.toml
├── data/raw (fora do git)  data/processed
├── notebooks/   # 01, 02 (EDA) · 03 Pearson · 04 Spearman · 05 MLP · 06 ablação · 07 XGBoost · 02_MLP_SPM_com_lag (base)
├── notebooks_v2/  # previsão do dia seguinte (t+1) com a reanálise de t e t-1: 01 MLP · 02 XGBoost · 03 comparação (saídas em results/v2/)
├── src/         # config, fetch, run_all, data, correlation, mlp_sisam (MLP em funções), xgb_sisam, amanha (v2: dia seguinte), stats, plots (usados agora);
│                # features, metrics, baselines, nn, tuning, benchmark, utils (legado do pipeline anterior)
├── tests/       # pytest: correlações, protocolo, métricas, redes, registro de resultados
└── results/     # correlacao_*.csv, predictions/, optuna/, figures/, models/ (fora do git)
```

Comandos (venv ativa, dentro de `trabalho_final/`): `python -m src.fetch` baixa os dados e gera o conjunto processado;
`python -m src.run_all` executa os notebooks 01 a 07 em ordem (ou etapas: `eda`, `corr`, `mlp`, `abl`, `xgb`, `v2`; `--list`); o `make`
chama o mesmo executor, mas não vem instalado no Windows. `python -m pytest` roda os testes; `ruff check .` e
`ruff format --check .` na raiz. **A venv precisa estar ativada** (o kernel do Jupyter resolve o `python` pelo PATH).
Teste rápido sem tocar nos resultados: `PM_N_TRIALS=3 PM_RESULTS_DIR=<pasta> python -m src.run_all mlp`.
Dashboard Optuna: `optuna-dashboard sqlite:///results/optuna/mlp_sisam.db`.

## 7. Status

- [x] EDA do SISAM e da estação (`01`, `02`)
- [x] Correlação de Pearson (`03`) e de Spearman (`04`), com incerteza
- [x] MLP com lag adaptada do base: SISAM → estação, teste 2024 (`05`)
- [x] XGBoost com o protocolo da MLP (`07`), executado (40 trials)
- [x] Testes (41) passam (CPU); lint (`ruff`) não foi rodado: não está instalado na venv; os notebooks 05, 06 e 07 foram reexecutados em CPU em 2026-12-02
- [x] Ablação das entradas, sem o PM10 (`06`; execução completa de 2026-12-02, resultados na seção 8)
- [x] Notebooks v2 (`notebooks_v2/`): MLP e XGBoost para o **dia seguinte** com a reanálise de t e t−1, comparados com a estação; executados em CPU em 2026-12-04 (resultados na seção 8)
- [ ] Revisão pelo mestrando
- [x] Rascunho do artigo (SBC, 6 páginas, autor único, sem a ablação) em `modelosparapublicaodeartigos/Template_SBC/template-latex/` (revisão pelo mestrando pendente)
- [ ] Estudo de desempenho (computação científica), FAIR (`LICENSE`, `CITATION.cff`, DOI) e slides
- [x] Commits: `ae9bb17` (2026-11-27), `b17dd6a` (2026-11-29, XGBoost e revisão dos textos) e `56870b9` (2026-12-02: PM10 fora, baseline linear, ablação, artigo); `main` e `origin/main` no `56870b9`

## 8. Resultados

**Correlações:** seção 3.4 (`results/correlacao_*.csv` e `results/figures/03_*`, `04_*`).

**MLP com lag (notebook 05), sem o PM10, teste 2024, 337 dias com dado da estação** (execução de 2026-12-02, CPU, 1 thread, seed 42):

| Item | Valor |
|---|---|
| Entradas (Spearman, top-4 sem o PM10) | `PM2.5`, `SO2`, `CO`, `NO2` do SISAM, **mesmo dia** (VIF 21,1, 6,2, 15,4 e 4,3) |
| Melhor configuração (Optuna, 39 trials completos, 15 min) | 4 camadas de 32 neurônios, GELU, *dropout* 0,19, taxa 2,2e-3, decaimento 8,4e-4, lote 128, σ 2,6e-4; MSE val 21,56 |
| `TimeSeriesSplit` (5 folds) | RMSE 5,81 µg/m³, R² 0,50 (6,48 → 5,06 entre o 1º e o 5º fold) |
| **Teste 2024** | **RMSE 6,84** (seed 42; **6,82** na média das 5 seeds, IC95% 5,60–8,10), MAE 5,07, R² 0,62, viés +1,2 µg/m³ |
| Referência sem ML (reanálise bruta) | RMSE 30,36, viés +24,2 µg/m³ |
| 5 seeds | RMSE 6,83–6,85 |

**Referência linear (05, seção 13; `results/mlp_vs_linear_2024.csv`, `predictions/baselines_2024.csv`):** regressão linear só com
PM2,5 (lags 0 e 1) RMSE **7,18** (IC95% 6,47–7,97) e com as 4 entradas **7,36** (6,57–8,23), ambas treinadas em 2011–2020. A MLP
(6,82) é melhor em +0,36 e +0,54 µg/m³, mas o IC pareado contém o zero (−0,44 a +1,07 e −0,13 a +1,15; Diebold–Mariano p = 0,36 e
0,095): **a MLP não supera a regressão linear de forma estatisticamente clara**. O viés da linear é +3,5 contra +1,3 da MLP.

**Leitura.** (i) A rede elimina ≈ 78% do erro da reanálise bruta, em essência corrigindo a escala (a linear também). (ii) A busca é plana:
os 5 melhores trials empatam (3 a 5 camadas de 32); com 6 ou 7 camadas o MSE sobe muito. (iii) A validação satura em ~3 épocas; a "melhor
época" (5, 13, 5, 19, 5 nas seeds) é um ponto de platô. (iv) O erro se concentra na fumaça: RMSE mensal de 3,2 a 7,3 de fev. a jul. e 10,0
(ago.) e 13,0 (set.); viés −14,1 nos 20 dias acima de 40 µg/m³. (v) O trial 0 do estudo foi interrompido (consta FAIL); a busca pode ter
rodado em GPU (execução do mestrando, sem `CUDA_VISIBLE_DEVICES`), o que não é reprodutível; o treino final em CPU, sim. Naquela
execução o RMSE da seed 42 foi 6,92 (contra 6,84 em CPU): diferença de variação de treino, não de protocolo.

**XGBoost (notebook 07), mesmo protocolo e mesmas entradas da MLP, teste 2024:**

| Item | Valor |
|---|---|
| Melhor configuração (Optuna, 40 trials, 1,1 min) | profundidade 5, taxa 0,064, *subsample* 0,76, colunas 0,99, `min_child_weight` 31; MSE val 24,41 (MLP: 21,56) |
| `TimeSeriesSplit` | RMSE 6,09 µg/m³, R² 0,44 (MLP: 5,81 e 0,50) |
| **Teste 2024** | **RMSE 7,73** (média das seeds; 7,75 ± 0,06 por seed; IC95% 6,75–8,84), MAE 5,99, R² 0,52, r 0,79, viés +3,5 µg/m³ |
| XGBoost × MLP | −0,91 µg/m³ (IC95% −1,52 a −0,30; DM p = 0,001): XGBoost pior |
| Só PM2,5 | RMSE val 5,74 (contra 5,69); teste 7,46 (contra 7,75): diferença não clara (IC −0,74 a +0,18) |

**Leitura.** A validação do XGBoost satura em ≈ 30 árvores (48 na seed 42) e o RMSE de 2024 sobe um pouco depois; o modelo perde na maior
parte dos meses (11 de 12) e nos dias limpos (viés +7,2 abaixo de 10 µg/m³, contra +5,9 da MLP). Os dois saturam nos picos (máx. previsto
43,0 e 45,5 µg/m³, contra 64,9 observado). O problema é quase linear.

**Ablação das entradas (notebook 06):** ver abaixo (execução completa de 2026-12-02, 40 trials por conjunto; o PM10 não é entrada de nenhum conjunto).

**Resultados da ablação (execução completa em CPU, 2026-12-02, 40 trials por conjunto, 5 seeds; teste 2024 = média das previsões das seeds):**

| Entradas | n | RMSE val | RMSE teste (IC95%) | MAE | R² | viés | Δ = RMSE(só PM2,5) − RMSE(conj.) (IC95%) | p Bonferroni |
|---|---|---|---|---|---|---|---|---|
| `pm25` | 2 | 5,04 | 6,30 (5,46–7,32) | 4,67 | 0,67 | +0,9 | — | — |
| `pm25_co_so2` | 6 | 5,21 | 6,80 (5,76–7,91) | 5,09 | 0,63 | +1,7 | −0,50 (−0,82 a −0,20) | 0,019 |
| `pm25_co_so2_no2` | 8 | 5,51 | 8,33 (6,25–10,45) | 5,81 | 0,44 | +0,2 | −2,04 (−3,34 a −0,58) | 0,135 |
| `sem_pm10` (**escolhido pela validação**) | 10 | **4,49** | 6,40 (5,43–7,49) | 4,72 | 0,66 | +1,6 | −0,10 (−0,50 a +0,32) | 1,000 |
| `spearman_top4_sem_PM10` | 4 | 5,10 | 7,06 (5,94–8,29) | 5,17 | 0,60 | +1,5 | −0,76 (−1,17 a −0,33) | 0,010 |

**Leitura.** (i) Só `sem_pm10` (que inclui o O₃) bate o `pm25` na validação (−11%); no teste empata (Δ −0,10, IC contém 0). (ii) CO, SO₂ e NO₂
não ajudam no teste; a seleção por |ρ| (`spearman_top4_sem_PM10`) é pior que o PM2,5 sozinho. (iii) **O controle não reproduziu o 05:**
seed 42 deu 7,06 (06) contra 6,84 (05), embora as entradas sejam as mesmas e o *hash* do estudo idêntico (`1ee0cba1`): duas buscas
independentes (a do 05 provavelmente em GPU, a do 06 em CPU) acharam arquiteturas diferentes (4×32 contra 1×32) com MSE de validação
praticamente igual (21,56 contra 21,24). A busca move o RMSE de 2024 em ≈ 0,2 µg/m³, do tamanho das diferenças entre conjuntos de validação
parecida: não interpretar diferenças menores que isso. (iv) Comparações pareadas com a regressão linear só com PM2,5 (7,18), feitas depois
da ablação a partir de `ablacao_2024.csv` e `baselines_2024.csv`: `sem_pm10` (escolhido na validação) Δ 0,78 (IC 0,23 a 1,34; DM p = 0,003);
`pm25` Δ 0,88 (0,43 a 1,33; p < 0,001; **posterior ao teste**); `sem_pm10` × MLP do 05: 0,42 (−0,11 a 0,91; p = 0,15). Ou seja, a vantagem da MLP
sobre a linear depende das entradas e da busca; com o modelo do 05 (4 entradas) ela não é clara. (v) Ninguém resolve a fumaça: RMSE de
agosto 9,4–10,2 e de setembro 10,9–12,6 nos quatro melhores (o conjunto com NO₂ chega a 13,6 e 17,6).

**Notebooks v2 — previsão do dia seguinte (t+1), execução de 2026-12-04 (CPU, seed 42, 40 trials), teste 2024, 337 dias com dado da estação.**
Pedido do mestrando: prever **amanhã** com a reanálise de **t e t−1** e comparar com a estação (a verdade), vendo se piora ou melhora em relação ao mesmo dia.
Implementação: `config.yaml` bloco `amanha` (`lags: [1, 2]`, saída em `results/v2`) e `src/amanha.py` (`config_amanha`, `input_sets`, `mlp_cv`,
`baselines_2024`); a data da linha é a do **dia alvo D**, `lag1` = reanálise de D−1 (t) e `lag2` = D−2 (t−1); o mesmo dia D e o futuro nunca
entram (`config_amanha` falha com lag 0). Seleção por |ρ| só em 2011–2023, sem o PM10. Dois conjuntos: **`top4_t_tm1`** (principal: SO₂, PM2,5,
CO e NO₂, cada um em t e t−1, 8 entradas) e `top4_feat` (as 4 *features* de maior |ρ|, regra literal do 05; ficam só as de t, 4 entradas).

| Modelo (entradas) | RMSE teste (IC95%) | R² | viés | Obs. |
|---|---|---|---|---|
| Persistência (estação de t) | 7,17 (5,87–8,47), 320 dias | 0,60 | −0,1 | referência: usa a estação, que os modelos não recebem |
| Regressão linear, só PM2,5 (t, t−1) | 9,05 (7,68–10,47) | 0,34 | +2,4 | |
| Regressão linear, 8 entradas | 9,26 (7,62–11,00) | 0,31 | +2,1 | |
| XGBoost, 8 entradas | 9,25 (8,08–10,49) | 0,31 | +3,4 | CV 7,50; MSE val 36,9 |
| XGBoost, 4 entradas (só t) | 9,36 (8,13–10,66) | 0,29 | +3,3 | CV 7,48 |
| **MLP, 8 entradas (principal)** | **9,59 (7,53–11,71)** | 0,26 | −0,2 | CV 7,29; MSE val 33,5; 4×32, lr 1,1e-4 |
| MLP, 4 entradas (só t) | 9,09 (7,06–11,24) | 0,33 | +0,1 | CV 7,17; MSE val 33,7 |

**Leitura.** (i) Prever amanhã **piora** todos os modelos (v1 → v2: linear 7,18 → 9,05; XGBoost 7,73 → 9,25; MLP 6,82 → 9,59); a MLP perde mais e deixa de ser a
melhor. (ii) Os quatro modelos ficam entre 9,0 e 9,6 e **nenhuma diferença é clara** (a linear está 0,54 abaixo da MLP principal; IC pareado −1,39 a +0,35;
DM p = 0,36). (iii) **t−1 não ajuda:** 4 e 8 entradas dão o mesmo resultado (XGBoost: 9,36 contra 9,25; MLP: 9,09 contra 9,59, Δ 0,50, DM p = 0,15); no XGBoost
os quatro valores de t−1 somam 28% do ganho. (iv) **Nenhum modelo bate a persistência** (diferença clara, p ≤ 0,025), que usa a observação local de t.
(v) O erro está na fumaça: RMSE de agosto/setembro de 16,2/18,5 (MLP), 11,7/15,7 (XGBoost) e 13,3/15,8 (linear); viés de −25, −16 e −20 nos 20 dias acima de 40 µg/m³.
Para melhorar é preciso informação que a reanálise de um dia não traz (observação local recente, meteorologia prevista, focos de queimadas).
Arquivos: `results/v2/` (`comparacao_amanha_*.csv`, `mlp_amanha_entradas.csv`, `xgb_amanha_entradas.csv`, `predictions/`, `figures/`, `optuna/`).

**Artigo (SBC, ≤ 6 páginas; a ablação NÃO entra, por decisão do mestrando em 2026-12-02: só regressão linear × MLP × XGBoost).**
Em `modelosparapublicaodeartigos/Template_SBC/template-latex/` (`sbc-template.tex`, `sbc-template.bib`, `figuras/`), escrito em português, autor único
(Ryan Alves), para colar no Overleaf (subir também `sbc.bst`, `sbc-template.sty`, `caption2.sty` e `figuras/`).
- **Título:** "Estimativa do MP2,5 em Congonhas a partir da reanálise do SISAM com redes neurais".
- **Estrutura:** abstract (inglês) e resumo (português) **sem números**, com a primeira frase "sistemas de monitoramento … como o SISAM … baseiam-se
  em dados de reanálises do CAMS" e o erro restante "nos meses em que houve aumento de queimadas e fumaça, agosto e setembro"; Introdução;
  Metodologia (dados, correlação, MLP e proteção contra vazamento, modelos de comparação e avaliação); Resultados (correlação; MLP em 2024 com a
  Tabela 1 de regressão linear ×2, XGBoost e MLP, Figuras 2 e 3 com as séries de 2024 da MLP e do XGBoost); Conclusões; Agradecimentos.
- **Números do corpo (teste 2024, 337 dias):** MLP 6,82; regressão linear só PM2,5 7,18 e com 4 entradas 7,36 (diferença não clara, p = 0,36 e 0,095);
  XGBoost 7,73 (pior que a MLP em 0,91; p = 0,001); reanálise bruta 30,36 só como referência de erro no texto. Uma segunda busca de hiperparâmetros
  (a do controle do 06) deu 7,06 para as mesmas entradas e está citada nas conclusões como limite.
- **Figuras e tabelas** vêm de `python -m src.paper_figures` (`paper_heatmaps_spearman`, `paper_serie_2024`, `paper_serie_2024_xgb`) e
  `python -m src.paper_tables` (`results/artigo_modelos_2024.csv`, `results/artigo_diferencas_mlp_2024.csv`); copiar para `figuras/`.
- Compila com `pdflatex` + `bibtex` em 6 páginas; folga de meia página na última (o limite de 7 páginas foi liberado pelo mestrando para a Figura 3).

## 9. Problemas e pendências

- **PM10 fora das entradas (2026-12-02):** vale para o 05, o 06 e o 07 (decisão da seção 4). A correlação com o PM10 continua nas
  análises. O notebook 06 perdeu o conjunto `controle_nb05` (que usava o PM10): o controle agora é o `spearman_top4_sem_PM10`, que é a
  seleção do 05. As saídas do 06 foram regeneradas em 2026-12-02 (execução completa, 40 trials, 9.411 s em CPU).
- **Ablação (ver seção 8):** ≈ 20 min por conjunto em CPU (6 conjuntos). O estudo Optuna fica em
  `results/optuna/mlp_sisam_ablacao.db`.
- **Controle do 06 não reproduz o 05 (2026-12-02):** RMSE da seed 42 de 7,06 (06) contra 6,84 (05) para as mesmas quatro entradas;
  as buscas Optuna independentes escolhem arquiteturas diferentes (ver seção 8). Se for preciso um número único, rodar o 05 e o 06 no mesmo
  dispositivo e fixar a arquitetura, ou reportar a faixa 6,8–7,1.
- **Artigo, a confirmar pelo mestrando:** afiliação (CAP–INPE e Programa Queimadas) e e-mail `ryan.quadros@inpe.br` (vindos do artigo do GEOINFO);
  agência de fomento nos Agradecimentos (`TODO` no `.tex`); **referências de métodos escritas de memória** (Optuna, XGBoost, PyTorch, Adam,
  scikit-learn, Künsch, Diebold–Mariano, Bartlett, Inness): conferir volumes e páginas; frase de que o autor já conhecia resultados de 2024.
- **Git (v2):** por pedido explícito do mestrando em 2026-12-04, o trabalho dos notebooks v2 foi commitado numa branch nova (`notebooks-v2-amanha`); a regra "só `main`" da seção 2 vale para o resto.
- **Git:** restam as branches `xgboost-e-revisao-textos` (local e remota, já dentro da `main`) e `origin/previsao-t1-mlp` (commits fora da `main`);
  não apagadas. Os arquivos de build do LaTeX (`.aux`, `.bbl`, `.blg`, `.dvi`, `.log`) do template não foram versionados. O PDF do GEOINFO está no
  repositório (conferir se o repositório é público).
- **Lags (confirmar):** o padrão é lag 0 e 1 (hoje e ontem). `lags: [1]` no `config.yaml` reproduz o base estrito.
- **Riscos mantidos do base:** `DataLoader` sem embaralhar (uma MLP não tem sequência) e early stopping sobre a mesma
  janela usada para medir o erro (otimismo leve na validação e nos folds do `TimeSeriesSplit`).
- **Hipótese dos slides ("melhor que a estação")** precisa ser reformulada: a estação é o ground truth.
- **Deriva da razão reanálise/observado** (seção 3.3, item 6) e **subestimativa dos picos** de fumaça: sem solução ainda.
- **Computação científica (15% da nota):** falta um estudo de desempenho (tempo, memória, paralelização, escalonamento).
- **FAIR:** faltam `LICENSE`, `CITATION.cff`, DOI e a decisão sobre versionar `data/processed`.
- **Fora do git:** o notebook-base `02_MLP_SPM_com_lag.ipynb` (única cópia) e o `.pptx`. O template SBC e o artigo agora estão versionados.
- **Legado:** `src/` ainda tem os módulos do pipeline anterior; decidir se ficam ou saem.
- **Nota de procedimento:** o mestrando e o assistente já conheciam os resultados de 2024 do pipeline anterior quando a MLP
  nova foi desenhada; nenhuma escolha dela (lags, top-k, janelas, busca) usou o teste, que foi avaliado uma vez.
- `make` não está instalado no Windows desta máquina; sem GPU NVIDIA aqui (Radeon RX 460).
- A documentação do SISAM não informa produto CAMS, agregação municipal nem definição do "dia"; o mestrando decidiu não
  consultar o INPE: registrar como limitação no artigo (seção 3.3, itens 10 a 12).

## 10. Log de alterações

- 2026-11-19 a 2026-11-22 — Pipeline anterior (só PM2,5): inspeção dos dados, EDA, alinhamento, baselines, XGBoost, MLP, LSTM,
  comparação; pesos iniciais próximos de zero; previsão de 366 dias; curvas de aprendizado; testes, lint, `run_all`;
  commit e push (`cc1d4db`).
- 2026-11-27 — **Mudança de rumo** (mestrando): removidos os notebooks 03 a 08 antigos e seus resultados; textos desatualizados
  do EDA corrigidos; `src/correlation.py` (+8 testes); notebooks 03 (Pearson) e 04 (Spearman); notebook 05 (MLP adaptada do
  base) executado (40 trials, teste 2024: RMSE 6,80 µg/m³); `src/fetch.py` passa a gerar o conjunto processado; `run_all`,
  `Makefile`, `config.yaml` e READMEs atualizados; este arquivo reescrito. Pipeline reexecutada com resultado idêntico.
- 2026-11-27 (2) — Pedidos do mestrando: removido o gráfico por mês da seção de estabilidade nos notebooks 03 e 04 (fica só por ano);
  criado `src/mlp_sisam.py` (+ testes) e o notebook `06_mlp_sisam_congonhas_ablação` (ablação das entradas, sem PM10, 05 intacto);
  etapa `abl` no `run_all` e no `Makefile`.
- 2026-11-29 — Conclusões do notebook 06 preenchidas a partir da execução provisória (2 trials); revisar após a execução completa.
- 2026-11-29 (2) — Pedidos do mestrando: textos e comentários dos notebooks 05 e 06 resumidos (sem mudar código nem saídas);
  notebook 07 (XGBoost com o protocolo da MLP; teste 2024: RMSE 7,45 contra 6,80 da MLP), `src/xgb_sisam.py` (+5 testes),
  bloco `xgb_sisam` no `config.yaml`, etapa `xgb` no `run_all` e no `Makefile`; `eval_folds` extraída em `src/mlp_sisam.py`.
- 2026-12-02 — Pedidos do mestrando: **PM10 fora das entradas** em todos os modelos (`mlp_sisam.exclude_inputs`, `check_inputs`, estudo Optuna do 05 com *hash* das entradas; correlações com o PM10 mantidas); mapa de calor de Spearman do 05 dividido em **dois (lag 0 e lag 1)**, em triângulo inferior (`05_mlp_sisam_heatmap_spearman_lag0/1.png`); célula `!pip install` (versões do `requirements.txt`, no Python do kernel) no início dos notebooks 01 a 07 (o base já tinha a sua). Resultados do 05 e do 07 sem o PM10 ainda a reexecutar e registrar na seção 8.
- 2026-12-02 (2) — Artigo SBC (autor único, 6 páginas) escrito em `modelosparapublicaodeartigos/Template_SBC/template-latex/`
  (pasta duplicada achatada); título: "Estimativa do MP2,5 em Congonhas a partir da reanálise do SISAM com redes neurais";
  `src/paper_figures.py` e `src/paper_tables.py`; ablação completa (06) executada e levada ao artigo (seção 8); comparações pareadas
  da MLP da ablação com a regressão linear.
- 2026-12-02 (3) — Artigo: ablação retirada (seção, tabela, resumo e conclusão); comparação só entre regressão linear, MLP e XGBoost (notebooks 05 e 07); a reanálise bruta fica só como referência de erro no texto. Ablação segue nos notebook 06 e na seção 8.
- 2026-12-02 (4) — Artigo: figura 3 com a série de 2024 do XGBoost (`paper_serie_2024_xgb.png`, gerada por `src.paper_figures`, que agora aceita o modelo).
- 2026-12-02 (5) — Artigo: abstract e resumo sem números e com a nova frase de abertura; "smoke months" trocado por "meses em que houve aumento de
  queimadas e fumaça"; título final definido (ver seção 8).
- 2026-12-02 (6) — Commit `56870b9` ("artigo SBC, PM10 fora das entradas, baseline linear e ablação completa") feito por engano na branch
  `xgboost-e-revisao-textos` (já existente); a `main` foi avançada até ele (*fast-forward*) e enviada ao GitHub. Regra nova: sem branches novas,
  tudo na `main` (seção 2).
- 2026-12-04 — CLAUDE.md atualizado com o estado completo (regras de git e reprodutibilidade, status, artigo, pendências) e enviado à `main`.
- 2026-12-04 (2) — Pedido do mestrando: **notebooks v2** (`notebooks_v2/`), MLP e XGBoost que preveem o dia seguinte (t+1) com a reanálise de t e t−1, comparados com
  a estação; `config.yaml` bloco `amanha`, `src/amanha.py` (+ 6 testes, 41 no total), `run_all v2`, `run_set(db_name=...)`; executados em CPU (MLP 35 min, XGBoost 2 min);
  resultado na seção 8 (prever amanhã piora; nada bate a persistência). Commit numa branch nova a pedido.

