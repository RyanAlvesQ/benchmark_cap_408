# CLAUDE.md — Estimativa diária de MP2,5 em Congonhas a partir da reanálise do SISAM

Memória do projeto. Atualizar ao final de toda mudança relevante (novo notebook, decisão ou
resultado). Sem dados brutos, credenciais nem caminhos absolutos.

## 1. Visão geral e pergunta de pesquisa

Trabalho final de CAP-408 (Mestrado em Computação Aplicada, INPE).

**Pergunta:** modelos de ML (XGBoost, MLP e LSTM em PyTorch) conseguem estimar o MP2,5 diário
medido na estação CETESB Congonhas (São Paulo-SP) a partir da reanálise do SISAM para o
município de São Paulo, e esse ganho é real em relação (i) ao produto bruto da reanálise,
(ii) à regressão linear e (iii) à climatologia?

É um problema de **estimativa contemporânea** (correção/downscaling de viés do dia *t*), não de
previsão: nenhuma defasagem do ground truth entra como entrada.

**Entradas (decisão de 2026-11-19):** somente o MP2,5 da reanálise do SISAM em *t* (hoje) e
*t*−1 (ontem), mais as variáveis de calendário. Os demais poluentes do SISAM (MP10, O₃, NO₂,
CO, SO₂) ficam de fora por ora. O MP2,5 observado na CETESB nunca é entrada (nem em *t*, nem
em *t*−1, nem em outra defasagem) e a reanálise de dias futuros também não.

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
**Tudo neste projeto é mutável nesta fase** (inclusive as entradas: outros poluentes são
permitidos); as decisões da seção 4 valem até serem revistas explicitamente.

## 2. Papel do Claude e regras de trabalho

- Atuar como professor orientador (PhD em ML e modelagem atmosférica), explicando decisões
  metodológicas e riscos (vazamento, viés, sobreajuste) nas células markdown (em português,
  texto objetivo e impessoal).
- **Não avançar de etapa sem a confirmação do mestrando.** Ao fim de cada etapa: resumo curto
  (o que foi feito, decisões, o que validar). Exceção: em 2026-11-21 o mestrando pediu os
  modelos de MP2,5 "agora", e as etapas 3 a 7 foram executadas em sequência.
- Não presumir nomes de colunas, unidades ou fuso: registrar o que foi verificado; perguntar
  quando ambíguo.
- 2024 não participa de normalização, seleção de variáveis, busca de hiperparâmetros nem
  early stopping; é avaliado uma única vez, no final.
- Proibido KFold aleatório ou shuffle. Sem defasagens do ground truth como entrada (se
  testadas, em experimento separado e identificado).
- Notebooks rodam de cima a baixo (Restart & Run All); código comum em `src/`.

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
   `rea_pm2_5`: PM10 = 1,00; CO = 0,96; SO₂ = 0,89; NO₂ = 0,85; O₃ ≈ −0,03 (hipótese: excluí-los
   custa pouco; testar em ablação futura).
9. **Extremos da reanálise:** 2013-09-01 (232,5 µg/m³) e 21–24/08/2021 (124–160); o notebook 03
   confronta esses dias com o observado.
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
    Fica como limitação que reduz o teto de desempenho (notebook 03, seção 4).
11. **Documentação do SISAM** (páginas do site lidas em 2026-11-21; sem menção a EAC4/NRT,
    resolução, agregação municipal, versão ou citação): o site cita "dados de 2010 a dezembro de
    2025", datas de download em **UTC** e uma opção **"Reanálise Calibrada"** para seis municípios,
    incluindo São Paulo, sem dizer com que dados é calibrada. **O mestrando confirmou que baixou a
    reanálise normal**, o que afasta o risco de a entrada conter informação de estações.
12. **Assimilação no CAMS:** fontes secundárias indicam que o CAMS assimila só satélite (AOD do
    MODIS e do AATSR; O₃, CO e NO₂) e nenhum dado químico in situ de superfície; o PM2,5 de superfície
    é campo do modelo, corrigido indiretamente via AOD. Não confirmado na documentação primária
    (página do Confluence retornou 404); ver Inness et al. (2019, ACP) e a aba Documentation do ADS.

## 4. Decisões metodológicas

| Data | Decisão | Justificativa |
|---|---|---|
| 2026-11-19 | Alvo = MP2,5 diário, estação 73 | Único poluente com ground truth disponível nos arquivos; diretriz diária da OMS = 15 µg/m³ |
| 2026-11-19 | Projeto em `trabalho_final/` reutilizando leitores do `pm25bench` | Evita duplicar leitura/hash; `.gitignore` e `src/` da raiz pertencem ao pacote |
| 2026-11-19 | **Entradas definidas pelo mestrando:** `rea_pm2_5` em *t* e *t*−1 (+ calendário); sem os outros poluentes do SISAM | Isola o ganho de corrigir o MP2,5 da reanálise. Calendário mantido por não ser poluente (**confirmar**). Para o dia 2011-01-01, *t*−1 vem do SISAM de 2010 (sem lacunas) |
| 2026-11-19 | LSTM com `lookback = 2` (confirmado pelo mestrando, "pode") | Os três modelos recebem a mesma informação, para comparar arquiteturas e não conteúdo. Com 2 passos a LSTM pouco difere da MLP: janelas longas (3–60) ficam como experimento separado e identificado |
| 2026-11-19 | `min_coverage = 0,75` (18 h) | Igual ao `pm25bench`; parâmetro no `config.yaml` |
| 2026-11-19 | Dia sem alvo válido é descartado (sem imputação) | Imputar o alvo criaria "verdade" artificial e inflaria métricas |
| 2026-11-19 | **Divisão definida pelo mestrando:** treino 2010–2020 (efetivo 2011–2020, sem alvo em 2010), validação 2021–2023, teste 2024 | Blocos contínuos de tempo. Substitui o desenho inicial (TimeSeriesSplit de 5 dobras sobre 2011–2023) |
| 2026-11-19 | Validação = bloco fixo 2021–2023 para Optuna e early stopping; modelo final reajustado em 2011–2023 (confirmado pelo mestrando, "pode") | Reajustar com os anos mais próximos de 2024 reduz o efeito do deslocamento de distribuição e da deriva da razão reanálise/observado (EDA). Alternativa descartada por ora: folds expansivos que validam 2021, 2022 e 2023 |
| 2026-11-19 | `gap_days = 7` entre blocos (confirmado) | EDA: autocorrelação do alvo de 0,67 (1 d), 0,42 (2 d), 0,30 (3 d), 0,23 (7 d) e patamar ≈ 0,2 (sazonalidade): em 7 dias resta só a dependência sazonal |
| 2026-11-19 | Calendário: sin/cos do dia do ano; dia da semana em one-hot (confirmado) | EDA: o ciclo semanal está só no alvo e se concentra no domingo (−13%); um sin/cos de período 7 não o representa e o rótulo numérico impõe ordem falsa. Ablação na etapa 3 |
| 2026-11-19 | Nenhum outlier removido nem winsorizado; sem imputação de entradas ou alvo; `log` de entrada/alvo só como experimento identificado | EDA: extremos são episódios reais (jun–set); `log(rea_pm2_5)` é simétrico (assimetria 0,03) e `log1p(alvo)` quase (0,09), mas a escolha só pode ser feita na validação |
| 2026-11-19 | Sem variável de tendência (ano) por ora | A tendência do alvo (−32% entre 2011 e 2022) exigiria extrapolar para 2024; só com validação explícita |
| 2026-11-19 | Treino em CPU nesta máquina; GPU NVIDIA do mestrando para a busca pesada | A GPU local é uma Radeon RX 460 (sem CUDA). Dispositivo automático CUDA → MPS → CPU; estudos Optuna em SQLite são retomáveis entre máquinas |
| 2026-11-21 | **Sem reanálise de *t*+1; dia local mantido; sem e-mail ao INPE** (mestrando) | *t*+1 não existiria em uso em tempo real; a limitação (R² +0,05 com *t*+1) vai para a discussão |
| 2026-11-21 | Primeiro só MP2,5 (t, t−1); ablação com os outros poluentes depois (mestrando) | Isola o efeito de cada grupo de entradas; o código já lê as entradas do `config.yaml` (`sisam_features`) |
| 2026-11-21 | **Espaço de busca das redes reduzido:** MLP 1–4 camadas × 16–256 neurônios; LSTM oculto 16–128, 1–2 camadas, cabeça 0–2 × 16–128; janela da LSTM fixa em 2; `max_epochs` 200, paciência 20 | O enunciado autoriza ajustar ao volume de dados. Medido em CPU: MLP 6×1024 = 6,7 s/época e BiLSTM 512×4 = 42 s/época (horas por trial); com ≈ 3,4 mil dias de treino a capacidade seria excessiva |
| 2026-11-21 | XGBoost também com 5 seeds; Random Forest como baseline extra; métricas categóricas (POD/FAR/CSI) a 15 e 25 µg/m³ | A seed influencia a amostragem de linhas/colunas; o slide 12 cita Random Forest; os slides pedem POD/FAR/CSI |
| 2026-11-21 | Diebold–Mariano com perda quadrática diária (média entre seeds nas redes), variância de Newey–West (7 defasagens) e correção de Holm | Perdas diárias são autocorrelacionadas; 21 comparações pareadas |
| 2026-11-21 | `ReduceLROnPlateau` monitora a perda de **treino** | O ajuste com validação e o reajuste final (sem validação) se comportam igual |
| 2026-11-22 | **Pesos iniciais próximos de zero nas redes** (mestrando), em vez da inicialização padrão do PyTorch: `N(0, σ²)`, vieses nulos, σ buscado pelo Optuna em [1e-4, 5e-2] (escala log); vale para MLP e LSTM | Pesos exatamente zero criariam simetria (neurônios idênticos); com σ = 0,01 os pesos ficam ≈ 20× menores que os padrão. Risco: sinal e gradiente iniciais encolhem com camadas e σ pequenos (pior com SGD). As buscas de MLP e LSTM foram **refeitas do zero** (a versão anterior, com inicialização padrão, deu RMSE de 6,92 na MLP e 7,38 na LSTM em 2024 e foi descartada) |
| 2026-11-22 | **Cada modelo prevê os 366 dias de 2024** e grava `results/predictions/<modelo>_2024.csv` (`obs`, `pred`, uma coluna por seed); `results/previsoes_2024.csv` reúne todos os modelos; métricas só nos 337 dias com dado da estação (mestrando) | O objetivo é a série do ano inteiro contra a estação; as entradas do SISAM existem em todos os dias |
| 2026-11-22 | Gráfico da série de 2024 × estação de Congonhas ao final dos notebooks 04 a 07 e painéis por modelo e sobreposição no 08 (mestrando) | Ver qual modelo ficou mais próximo da estação ao longo do ano |
| 2026-11-22 | **Curvas de aprendizado** (RMSE de treino, validação e teste por época ou árvore, 5 seeds) nos notebooks 05 a 07 (mestrando): (a) ajuste só no treino, (b) reajuste final em 2011–2023 | Diagnosticar sobreajuste e variância. **O teste entra só como diagnóstico, calculado depois de todas as decisões, e nunca decide época, árvores ou hiperparâmetros** (usá-lo para isso seria vazamento). Medir as curvas não altera o treino, e os resultados não mudaram |
| 2026-11-22 | Testes unitários (`tests/`), lint (`ruff.toml`, notebooks excluídos), executor `src/run_all.py` | O Windows desta máquina não tem `make`; os testes cobrem as regras do protocolo (sem dia futuro, blocos e gap, sem vazamento no registro, determinismo das redes) |

## 5. Protocolo do benchmark

Idêntico para todos os modelos (detalhes completos no enunciado do trabalho).

**Entradas:** `rea_pm2_5(t)`, `rea_pm2_5(t-1)` e calendário (sin/cos do dia do ano, dia da
semana). Descritivo no treino 2011–2020 (n = 3362 dias): r(obs, rea_t) = 0,68; r(obs, rea_t−1)
= 0,44; r(rea_t, rea_t−1) = 0,62. Numa regressão linear simples o *t*−1 não melhora o ajuste
(R² = 0,459 com e sem ele; coeficiente 0,015): qualquer ganho do dia anterior teria de vir de
efeitos não lineares ou de interação.

1. Treino 2011–2020, validação 2021–2023, teste 2024 (holdout, avaliado uma vez). Blocos de
   tempo; sem KFold/shuffle. (Divisão do mestrando; ver seção 4 sobre o uso da validação.)
2. Validação: bloco fixo 2021–2023 como objetivo do Optuna e para early stopping.
3. `StandardScaler` nas entradas ajustado só no treino (e em treino+val no modelo final);
   alvo padronizado em MLP/LSTM, com inversão antes das métricas (µg/m³).
4. Perda/otimização: RMSE (`sqrt(mse + 1e-8)` no PyTorch; `reg:squarederror` no XGBoost).
   Objetivo do Optuna = RMSE (µg/m³) na validação.
5. Optuna: `TPESampler(seed)` + `MedianPruner`; um SQLite por modelo em `results/optuna/`.
6. Modelo final reajustado em treino+validação (2011–2023, sem os últimos 7 dias), com as épocas
   (média das melhores épocas em 5 seeds) ou o nº de árvores obtidos no early stopping; XGBoost,
   MLP e LSTM com 5 seeds (média ± desvio).
7. Previsão dos 366 dias de 2024 por modelo (`results/predictions/<modelo>_2024.csv`, combinado em
   `results/previsoes_2024.csv`) e métricas nos 337 dias com dado da estação (as mesmas para todos):
   RMSE (principal), MAE, R², MB, NMB, Pearson e POD/FAR/CSI a 15 e 25 µg/m³ →
   `results/benchmark.csv` (uma linha por modelo e seed). IC 95% do RMSE por bootstrap em blocos de 7 dias.
   Redes: pesos iniciais próximos de zero (σ buscado no Optuna).
8. Baselines: reanálise bruta (`rea_pm2_5`), climatologia (±15 dias do dia do ano), regressão
   linear e Random Forest (extra), todos sob o mesmo protocolo.
9. Comparação (notebook 08): teste de Diebold–Mariano sobre as perdas de 2024, Holm.
10. Cortes de interpretação: resíduos por mês e por faixa de concentração.

## 6. Estrutura e comandos

```
trabalho_final/
├── CLAUDE.md  README.md  requirements.txt  config.yaml  Makefile  .gitignore
├── pytest.ini  ruff.toml
├── data/raw (fora do git)  data/processed
├── notebooks/   # 01 a 08
├── src/         # config, fetch, run_all, data (leitura, alvo, conjunto processado), features
│                # (entradas, blocos, sequências), stats, plots, metrics (métricas, bootstrap,
│                # Diebold–Mariano), baselines, nn (MLP/LSTM), tuning (Optuna), benchmark, utils
├── tests/       # pytest: entradas, blocos de tempo, métricas, redes, registro de resultados
└── results/     # benchmark.csv, tabela_resultados.csv, previsoes_2024.csv, predictions/, optuna/,
                 # best_params/, models/ (fora do git), figures/
```

Comandos (venv ativa, dentro de `trabalho_final/`): `python -m src.run_all` executa os 8 notebooks em
ordem (ou só etapas: `python -m src.run_all baselines xgb`; `--list` mostra as etapas); o `make` chama o
mesmo executor (`make setup`, `eda`, `baselines`, `xgb`, `mlp`, `lstm`, `compare`, `all`), mas não vem
instalado no Windows. `python -m src.fetch` baixa os dados; `python -m pytest` roda os testes; `ruff check .`
e `ruff format --check .` na raiz. **A venv precisa estar ativada** (o kernel do Jupyter resolve o `python`
pelo PATH). Teste rápido sem tocar nos resultados: `PM_N_TRIALS=3 PM_RESULTS_DIR=<pasta>
python -m src.run_all xgb`. Dashboard Optuna: `optuna-dashboard sqlite:///results/optuna/<modelo>.db`.

## 7. Status

- [x] 1. Inspeção dos dados, CLAUDE.md, estrutura, config.yaml, requirements.txt, Makefile
- [x] 2. EDA (`01_eda_sisam`, `02_eda_ground_truth`) — executados sem erros
- [x] 3. Alinhamento e baselines (`03`, `04`)
- [x] 4. XGBoost (`05`): 100 trials, 5 seeds
- [x] 5. MLP (`06`): 100 trials, 5 seeds
- [x] 6. LSTM (`07`): 60 trials, 5 seeds
- [x] 7. Comparação final (`08`)
- [x] Curvas de aprendizado (treino, validação e teste) nos notebooks 05 a 07
- [x] Verificação de execução em ambiente limpo (testes, lint, CLI do `pm25bench`, pipeline completa)
- [ ] Revisão dos resultados pelo mestrando; ablação com os outros poluentes; slides e artigo (SBC)

Etapas 3–7 executadas em sequência a pedido do mestrando (2026-11-21); aguardando a revisão.

## 8. Resultados

Previsão dos 366 dias de 2024 por modelo (`results/predictions/<modelo>_2024.csv`; todos reunidos em
`results/previsoes_2024.csv`) e métricas nos 337 dias com dado da estação, as mesmas para todos.
Modelos ajustados em 2011–2023 só com `rea_pm2_5` em *t* e *t*−1 e calendário; redes com pesos
iniciais próximos de zero. RMSE médio ± desvio entre 5 seeds; IC 95% do RMSE por bootstrap em blocos
de 7 dias (`results/benchmark.csv`, `results/tabela_resultados.csv`).

| Modelo | RMSE (µg/m³) | IC 95% | RMSE da média das seeds | MAE | R² | MB | r | \|erro\| ≤ 5 |
|---|---|---|---|---|---|---|---|---|
| regressão linear | 6,82 | 6,06–7,60 | 6,82 | 5,34 | 0,63 | +2,87 | 0,83 | 57% |
| XGBoost | 7,03 ± 0,10 | 6,19–7,95 | 7,00 | 5,38 | 0,60 | +2,98 | 0,82 | 58% |
| Random Forest (extra) | 7,23 ± 0,02 | 6,32–8,25 | 7,23 | 5,47 | 0,58 | +3,06 | 0,81 | 56% |
| MLP | 7,44 ± 1,29 | 6,45–8,43 | **6,46** | 5,66 | 0,54 | +2,00 | 0,82 | 54% |
| LSTM | 7,88 ± 1,46 | 7,02–8,83 | 7,30 | 6,17 | 0,49 | +3,49 | 0,81 | 49% |
| climatologia | 9,76 | 7,27–12,19 | 9,76 | 6,78 | 0,23 | −0,49 | 0,56 | 51% |
| reanálise bruta | 30,36 | 26,60–34,53 | 30,36 | 24,26 | −6,42 | +24,21 | 0,83 | 12% |

RMSE por seed: MLP 6,51–9,67 e LSTM 6,63–10,10 (XGBoost 6,89–7,15).

**Leitura.** (i) Todos os modelos superam a reanálise bruta de forma significativa (Diebold–Mariano,
p < 0,001 com Holm). (ii) Nenhum modelo de ML se distingue claramente da regressão linear; a LSTM é
significativamente pior que a regressão linear, o XGBoost e a Random Forest (Holm < 0,01) e a MLP fica
no limite (Holm 0,05, a favor da regressão linear). (iii) Como **conjunto** (média das 5 seeds), a MLP
tem o menor RMSE (6,46) e o menor RMSE mensal em 9 de 12 meses entre as quatro principais, mas é uma
medida descritiva, não testada. (iv) O problema das redes é a **instabilidade entre seeds** (melhor
época de 3 a 40), não o nível médio. (v) Pesos iniciais próximos de zero não ajudaram: a importância
do σ é 0,02 (MLP) e 0,04 (LSTM); a versão anterior (inicialização padrão, descartada) deu 6,92 ± 0,24
e 7,38 ± 0,76, mas a busca também mudou. (vi) O erro se concentra na fumaça: RMSE de 10–11 µg/m³ em
ago–set, e todos os modelos achatam os picos (viés de −9,0 a −10,9 µg/m³ nos 20 dias com observado
acima de 40). Detalhes e causas: notebook 08.

## 9. Problemas e pendências

- **Independência da entrada:** versão normal confirmada; a não assimilação de Congonhas pelo CAMS
  é sustentada por fontes secundárias (seção 3.3, item 12) e deve ser citada na documentação primária
  (Inness et al., 2019) no artigo.
- Produto CAMS (EAC4 vs. near-real-time), agregação municipal e definição do "dia" do SISAM: não constam
  no site e o mestrando decidiu não consultar o INPE; registrar como limitação no artigo.
- **Hipótese dos slides ("melhor que a estação") precisa ser reformulada:** a estação é o ground truth;
  o ML pode estar mais perto dela que a reanálise bruta, não "melhor" que ela. O objetivo fala em
  PM2,5 "no município", mas só há uma estação de tráfego.
- **Deriva da razão reanálise/observado** (seção 3.3, item 6): superestimativa residual positiva em
  todos os modelos; discutir (e testar, se houver tempo) uma variável de tendência ou pesos por ano.
- **Instabilidade das redes entre seeds** (RMSE de 6,5 a 10,1 µg/m³): decidir se o protocolo muda
  (objetivo do Optuna promediado em várias seeds, taxa de aprendizado menor, conjunto de seeds como modelo
  final). Qualquer mudança deve ser decidida com a validação, não com o teste. **Diagnóstico das curvas
  de aprendizado (notebooks 06 e 07):** as curvas de validação oscilam muito entre épocas; o "melhor
  número de épocas" de cada seed é um extremo do ruído, e a média (15 na MLP) cai num ponto ruim da
  curva média, cujo mínimo de validação está na época 68. Nos três modelos o teste fica ≈ 1,5–1,7 µg/m³
  acima da validação com treino ≈ validação: a distância vem da mudança de regime de 2024, não de variância.
- **Computação científica (15% da nota)**: falta um estudo de desempenho (tempo, memória, paralelização,
  CSV × Parquet, escalonamento para vários municípios/estações).
- **FAIR:** faltam `LICENSE`, `CITATION.cff`, DOI e a decisão sobre versionar `data/processed`.
- **Nota de procedimento (2026-11-21):** o teste de fumaça das redes (3 trials) imprimiu métricas de 2024
  antes da busca real; nada foi ajustado com base nelas, e a busca real foi executada do zero.
- **Nota de procedimento (2026-11-22):** as buscas das redes foram refeitas com pesos iniciais próximos de
  zero depois de já conhecidos os resultados de 2024 da versão anterior. A mudança foi pedida pelo
  mestrando por razão metodológica (não por desempenho no teste) e nenhum outro item foi ajustado.
- Os dois EDA usam `min_periods` de metade da janela na média móvel: as pontas da série têm
  artefato de borda (documentado nos notebooks).
- **Deslocamento entre blocos:** obs. média 19,6 (treino) → 16,4 (validação) → 19,2 (teste), e
  reanálise 33,7 → 33,0 → 43,4. Hiperparâmetros escolhidos em 2021–2023 (mais limpo) são
  avaliados em 2024 (episódio de fumaça): ler o erro por mês.
- **Nota de procedimento:** a inspeção da etapa 1 olhou estatísticas descritivas de 2024. Nenhuma
  decisão de modelagem se baseou nelas, mas a EDA (etapa 2) restringe o que orienta decisões ao
  período treino+validação (2011–2023) e mostra 2024 apenas separado, de forma descritiva.
- `make` não está instalado no Windows desta máquina.
- Sem GPU NVIDIA nesta máquina (Radeon RX 460, sem CUDA): LSTM e Optuna em CPU; `n_trials` da
  LSTM reduzido. Para a GPU NVIDIA, instalar o torch do índice CUDA antes do `requirements.txt`.

## 10. Log de alterações

- 2026-11-19 — Etapa 1: inspeção dos dados, criação da estrutura, `config.yaml`,
  `requirements.txt`, `Makefile`, `src/config.py`, `src/fetch.py` e este arquivo.
- 2026-11-19 — Etapa 1 (revisão): unidades, fuso e localização confirmados; nova divisão
  (treino 2010–2020, validação 2021–2023, teste 2024) registrada em `config.yaml` e neste
  arquivo; constatado que a CETESB não tem alvo em 2010; GPU local identificada (sem CUDA).
- 2026-11-19 — Entradas redefinidas: só `rea_pm2_5` em *t* e *t*−1 (+ calendário); `config.yaml`
  (`sisam_features`, `sisam_lags_days`, `lstm_lookback`) e este arquivo atualizados.
- 2026-11-19 — Etapa 2: `src/data.py`, `src/stats.py`, `src/plots.py`; notebooks
  `01_eda_sisam` e `02_eda_ground_truth` (período de decisão 2010/2011–2023; 2024 só em apêndice
  descritivo); decisões provisórias confirmadas pelo mestrando; achados da EDA registrados
  (seção 3.3, itens 6–9) e decisões de pré-processamento (seção 4).
- 2026-11-21 — Leitura dos slides e dos critérios de nota (seção 1); verificação da assimilação do
  CAMS e da documentação do SISAM; achado do deslocamento temporal de ≈ +10 h (seção 3.3, itens
  10–12); nova lista de pendências. Nenhuma decisão da seção 4 foi alterada ainda.
- 2026-11-21 — Etapas 3–7: `src/features.py`, `metrics.py`, `baselines.py`, `nn.py`, `tuning.py`,
  `benchmark.py`, `utils.py`; conjunto processado e `metadata.json`; notebooks 03 a 08 executados
  (buscas Optuna: 100, 100 e 60 trials); espaço de busca das redes reduzido (seção 4); resultados na
  seção 8. Reexecução completa dos 8 notebooks verificou a reprodutibilidade.
- 2026-11-22 — Pedido do mestrando antes do commit: curvas de aprendizado (treino, validação e teste)
  nos modelos de ML e garantia de que tudo roda. Feito: `src/nn.py` (`track`, `learning_curves`),
  `src/plots.py` (`learning_curves_figure`), seção 5 dos notebooks 05 a 07; `src/run_all.py`;
  `tests/` (13 testes); `ruff.toml`; BOM removido de 3 arquivos. Verificado em venv nova a partir do
  `requirements.txt`: 34 testes do `pm25bench` e 13 do `trabalho_final`, mypy estrito, `ruff check` e
  `ruff format --check`, `pm25bench run` (sintético e dados reais) e a pipeline completa dos 8 notebooks.
- 2026-11-22 — Revisão do escopo dos modelos (pedido do mestrando): previsão dos 366 dias de 2024 por
  modelo, CSV por modelo e combinado, gráfico da série × estação ao final dos notebooks 04 a 07 e
  painéis no 08; redes com pesos iniciais próximos de zero (`init_near_zero`, σ no Optuna); buscas de MLP e
  LSTM refeitas do zero (versão anterior descartada); novas métricas no 08 (RMSE da média das seeds,
  acerto a ±5 µg/m³); resultados da seção 8 substituídos. Reexecução idêntica verificada.
