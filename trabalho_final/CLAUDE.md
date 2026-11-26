# CLAUDE.md — Previsão diária de MP2,5 em Congonhas a partir da reanálise do SISAM

Memória do projeto. Atualizar ao final de toda mudança relevante (novo notebook, decisão ou
resultado). Sem dados brutos, credenciais nem caminhos absolutos.

## 0. Antes de qualquer código (obrigatório)

Vale para toda tarefa que escreva, revise, execute ou explique código, notebook, análise ou
resultado deste projeto. Nenhuma linha de código antes destes passos.

1. **Carregar a skill `ml-expert`** (cópia versionada em `../.claude/skills/ml-expert/SKILL.md`;
   também instalada como `anthropic-skills:ml-expert`). Se a skill não estiver disponível, ler o
   arquivo e seguir o conteúdo.
2. **Identificar o modo** da skill: *revisor* (código, notebook ou resultado existente),
   *construtor* (pipeline ou notebook novo) ou *professor* (conceito).
3. **Aplicar os princípios inegociáveis** antes do código: (i) procurar vazamento primeiro
   (escalonamento, seleção ou tuning que veja validação/teste; defasagem que olhe o futuro);
   (ii) baseline trivial antes de ML (persistência, climatologia, reanálise bruta, regressão
   linear), e ganho só conta se for estatisticamente significativo; (iii) métrica antes do
   algoritmo; (iv) reprodutibilidade (seed do `config.yaml`, versões fixadas, blocos
   determinísticos); (v) código reutilizável em `src/` (funções puras, type hints, testes), notebook
   só orquestra e explica.
4. **Didática nos notebooks:** cada seção abre com a pergunta que responde e fecha com "o que isso
   implica para o modelo"; todo conceito novo segue **intuição → exemplo numérico pequeno com os
   dados reais → fórmula** (nunca a fórmula antes do exemplo). Texto em português, objetivo.
5. **Checklist final da skill** antes de entregar (modo, vazamento, seeds, métrica, baseline,
   trade-offs explicados).

## 1. Visão geral e pergunta de pesquisa

Trabalho final de CAP-408 (Mestrado em Computação Aplicada, INPE).

**Pergunta (redefinida pelo mestrando em 2026-11-23):** três modelos de ML (**XGBoost, MLP e
LSTM** em PyTorch) conseguem **prever o MP2,5 diário de amanhã (*t*+1)** medido na estação CETESB
Congonhas (São Paulo-SP), usando como entrada **apenas** o **MP2,5 da reanálise do SISAM do município
de São Paulo de hoje (*t*) e de ontem (*t*−1)**, e esse ganho é real em relação aos baselines
(persistência, climatologia, reanálise bruta, regressão linear, Random Forest)?

É um problema de **previsão um dia à frente** (horizonte de 1 dia). Até 2026-11-22 o projeto era de
*estimativa contemporânea* (entradas *t* e *t*−1 para o alvo de *t*). Desde 2026-11-23 todo o
projeto (`src/`, notebooks 01–08 e resultados) segue a previsão de *t*+1.

**Entradas e alvo (mestrando, 2026-11-23):** entradas = **só** `rea_pm2_5(t)` e `rea_pm2_5(t−1)`,
como vêm do SISAM (sem calendário, sem o observado da estação, sem outros poluentes); saída = previsão
do MP2,5 diário de *t*+1, comparada com a média diária da CETESB Congonhas (ground truth; só o dado
horário da estação é agregado em média diária). **Toda tabela de modelagem é indexada pelo dia
previsto D = *t*+1** (`src/features.py`). A reanálise de *t*+1 é proibida (vazamento).

Este projeto vive em `trabalho_final/` dentro do repositório do benchmark da turma (`pm25bench`,
pasta acima) e reutiliza seus leitores e o download verificado por hash. O protocolo daqui
(treino 2011–2019, validação 2020–2023, teste 2024) **difere** do contrato v0.1 do `pm25bench`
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

| Bloco (definido pelo mestrando em 2026-11-23) | Dias | Alvo válido | Faltante | Obs. média / p95 | Reanálise média | Dias > 15 µg/m³ |
|---|---|---|---|---|---|---|
| Treino 2011–2019 | 3287 | 3046 | 7,3% | 19,9 / 37 | 33,9 | 68% |
| Validação 2020–2023 | 1461 | 1320 | 9,7% | 16,4 / 32 | 32,7 | 47% |
| Teste 2024 | 366 | 337 | 7,9% | 19,2 / 44 | 43,4 | 52% |

(Contagens por dia previsto. A reanálise só é usada a partir de 2011, como a estação: 2011-01-01 e 02
ficam sem entrada completa; com os 7 dias de alvo descartados no fim de cada bloco de ajuste, entram
3044 dias de treino (2011-01-03 a 2019-12-20) e 4359 de treino + validação. Divisão anterior, de
2026-11-19: treino 2011–2020, validação 2021–2023.)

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
   limite de detecção). O alvo diário não tem zeros (mín. 3,9 µg/m³). A EDA é feita só sobre valores
   **diários** (a reanálise é diária); o horário serve apenas para construir o alvo e medir lacunas.
6. **Relação reanálise→observado não estacionária (EDA, notebook 02):** o observado cai de 23,1
   (2011) para 15,8 µg/m³ (2022) enquanto a reanálise é estável (31,7–36,3); a razão
   reanálise/observado sobe de ≈ 1,5 (2011) para ≈ 2,0–2,1 (2021–2023). Esperado: viés positivo
   (superestimativa) de um modelo ajustado em 2011–2020 nos anos seguintes; ler MB/NMB por ano.
7. **O ciclo semanal está só no alvo (EDA):** o observado tem efeito significativo (domingo ≈ −13%
   frente a seg–sáb; IC 95% por bootstrap do domingo separado dos demais); a reanálise não tem
   (médias 33,0–34,7 µg/m³, ICs sobrepostos). O dia da semana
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
    Fica como limitação que reduz o teto de desempenho. **Em 2026-11-23 o mestrando pediu que a análise
    saísse dos notebooks:** a reanálise é usada exatamente como vem do SISAM (um valor por dia de
    calendário); só o dado horário da estação é convertido em média diária.
11. **Documentação do SISAM** (páginas do site lidas em 2026-11-21; sem menção a EAC4/NRT,
    resolução, agregação municipal, versão ou citação): o site cita "dados de 2010 a dezembro de
    2025", datas de download em **UTC** e uma opção **"Reanálise Calibrada"** para seis municípios,
    incluindo São Paulo, sem dizer com que dados é calibrada. **O mestrando confirmou que baixou a
    reanálise normal**, o que afasta o risco de a entrada conter informação de estações.
12. **Assimilação no CAMS:** fontes secundárias indicam que o CAMS assimila só satélite (AOD do
    MODIS e do AATSR; O₃, CO e NO₂) e nenhum dado químico in situ de superfície; o PM2,5 de superfície
    é campo do modelo, corrigido indiretamente via AOD. Não confirmado na documentação primária
    (página do Confluence retornou 404); ver Inness et al. (2019, ACP) e a aba Documentation do ADS.
13. **Informação disponível para a previsão de *t*+1 (EDA, notebook 02, seção 7; treino 2011–2019,
    regressão linear no próprio treino, n = 2984, descritivo).** Correlação com obs(*t*+1):
    `rea(t)` 0,43; `rea(t−1)` 0,26; `obs(t)` 0,67; `rea(t+1)` (proibida) 0,67. R² / RMSE (µg/m³): média
    0 / 8,53; `rea(t)` 0,19 / 7,70; **`rea(t)` + `rea(t−1)` 0,19 / 7,70** (o dia anterior não soma
    linearmente); **persistência `obs(t)` 0,44 / 6,37**; `rea(t+1)` 0,45 / 6,35. Leitura: com as
    entradas definidas o teto linear é baixo, e um modelo só com o SISAM tende a perder para "amanhã =
    hoje".
14. **Distribuições diárias na escala original (EDA, notebooks 01 e 02, sem transformação log):**
    assimetria à direita em entrada (1,43) e alvo (1,22); os 5% de dias mais altos respondem por 37%
    (reanálise) e 39% (alvo) da soma dos quadrados dos desvios → RMSE dominado pelos picos, reportar
    MAE junto. Q-Q nos mesmos dias: razão reanálise/observado ≈ 1,5 (p5) → 1,7 (p50) → ≈ 2,0
    (p90–p95) → 1,8 (p99); por mês, 1,4 (nov) a 2,3 (jun). O viés não é um fator único.
15. **Baselines da previsão de *t*+1 (notebook 04; ajuste no treino 2011–2019, validação 2020–2023,
    1270 dias com previsão de todos; 2024 não usado).** RMSE (µg/m³; IC 95% bootstrap em blocos):
    persistência **6,60** (5,98–7,20); regressão linear com rea(*t*), rea(*t*−1) **7,60** (7,25–8,01; skill
    × persistência −0,33); Random Forest 7,95 (treino 5,96: sobreajuste); climatologia 8,12; reanálise
    bruta 23,2. A persistência erra menos que a regressão em 11 de 12 meses. Coeficientes: `rea(t)`
    0,21, `rea(t−1)` ≈ 0, intercepto 13,0. Viés da regressão na validação ≈ +3 a +4 µg/m³ por ano.
    Reanálise bruta como previsão: MB +14,3 (treino) / +16,7 (validação), r 0,43 (0,67 no mesmo dia);
    nos 15 maiores valores, razão rea(*t*)/obs(*t*+1) = 4,6 (2,0 em geral).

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
| 2026-11-19 | Nenhum outlier removido nem winsorizado; sem imputação de entradas ou alvo; entrada e alvo na escala original (µg/m³) | EDA: extremos são episódios reais (jun–set). Em 2026-11-23 o mestrando pediu a EDA sem transformação log |
| 2026-11-19 | Sem variável de tendência (ano) por ora | A tendência do alvo (−32% entre 2011 e 2022) exigiria extrapolar para 2024; só com validação explícita |
| 2026-11-19 | Treino em CPU nesta máquina; GPU NVIDIA do mestrando para a busca pesada | A GPU local é uma Radeon RX 460 (sem CUDA). Dispositivo automático CUDA → MPS → CPU; estudos Optuna em SQLite são retomáveis entre máquinas |
| 2026-11-21 | **Sem reanálise de *t*+1; dia local mantido; sem e-mail ao INPE** (mestrando) | *t*+1 não existiria em uso em tempo real; a limitação (R² +0,05 com *t*+1) vai para a discussão |
| 2026-11-21 | Primeiro só MP2,5 (t, t−1); ablação com os outros poluentes depois (mestrando) | Isola o efeito de cada grupo de entradas; o código já lê as entradas do `config.yaml` (`sisam_features`) |
| 2026-11-21 | **Espaço de busca das redes reduzido:** MLP 1–4 camadas × 16–256 neurônios; LSTM oculto 16–128, 1–2 camadas, cabeça 0–2 × 16–128; janela da LSTM fixa em 2; `max_epochs` 200, paciência 20 | O enunciado autoriza ajustar ao volume de dados. Medido em CPU: MLP 6×1024 = 6,7 s/época e BiLSTM 512×4 = 42 s/época (horas por trial); com ≈ 3,4 mil dias de treino a capacidade seria excessiva |
| 2026-11-21 | XGBoost também com 5 seeds; Random Forest como baseline extra; métricas categóricas (POD/FAR/CSI) a 15 e 25 µg/m³ | A seed influencia a amostragem de linhas/colunas; o slide 12 cita Random Forest; os slides pedem POD/FAR/CSI |
| 2026-11-21 | Diebold–Mariano com perda quadrática diária (média entre seeds nas redes), variância de Newey–West (7 defasagens) e correção de Holm | Perdas diárias são autocorrelacionadas; 21 comparações pareadas. **Substituída em 2026-11-23** (abaixo) |
| 2026-11-23 | **Sem Diebold–Mariano (mestrando):** comparações por IC 95% do RMSE (bootstrap em blocos de 7 dias), skill score e erro por mês. Funções `diebold_mariano`/`holm` removidas do `src/` | Simplificação pedida; o IC em blocos já leva em conta a autocorrelação |
| 2026-11-23 | **Reanálise usada como está no SISAM** (mestrando); sem análise de deslocamento do "dia" nos notebooks | Só o dado horário da estação é agregado em média diária |
| 2026-11-23 | **Entradas dos modelos = só `rea_pm2_5(t)` e `rea_pm2_5(t−1)`** (mestrando): sem calendário e sem obs(*t*); referências com obs(*t*) removidas do notebook 04 | Decisão (A) da seção 9 anterior; substitui o calendário de *t*+1 adotado antes no mesmo dia |
| 2026-11-23 | **Nova divisão (mestrando): treino 2011–2019, validação 2020–2023, teste = todo 2024**; **reanálise só a partir de 2011** ("para ser justo" com a estação, que começa em 2011) | O SISAM de 2010 não entra: o 1º dia previsto é 2011-01-03 (`load_modeling_data` corta a reanálise no início do treino; `split_dates` exige entradas completas) |
| 2026-11-23 | **Perda RMSE e pesos iniciais próximos de zero** em todas as redes (mestrando); XGBoost com `reg:squarederror` (mesmo ótimo do RMSE; métrica `rmse`) | Pedido explícito; árvores não têm pesos iniciais |
| 2026-11-23 | **Curvas de treino e validação** (sem early stopping) em cada modelo; **validação com 1 seed** (mestrando: "não quero validação com 5 seeds") | O teste não entra nas curvas |
| 2026-11-23 | **Modelos um por um, entendendo cada um (mestrando):** XGBoost, LSTM e a MLP antiga apagados (notebooks 05 e 07, estudos Optuna, `best_params`, previsões e figuras de 2024, `benchmark.csv`); começa-se pela MLP | A execução paralela dos três (busca Optuna completa) foi interrompida antes do fim; nenhum resultado dela foi usado |
| 2026-11-23 | MLP, etapa 1: configuração fixa no `config.yaml` (`mlp.initial`: 2 → 32 → 16 → 1, ReLU, Adam 10⁻³, lote 64, σ = 0,01), 200 épocas, 1 seed, só validação | Entender a rede antes de buscar hiperparâmetros; Optuna (`study_tag: t1_v1`) só se o mestrando decidir |
| 2026-11-23 | `torch_threads: 4` | Medido: LSTM ≈ 10× mais rápida com 4 threads que com 1 nesta máquina |
| 2026-11-23 | **Alvo mantido em Congonhas (73)** (mestrando), depois de comparar 20 estações da cidade só no treino (repositório da turma, commit `90d9f6a`) | A reanálise fica ≈ 1,6–2,4× acima de **todas** as estações; outras correlacionam melhor no mesmo dia (até 0,80; média de 5 estações 0,74), mas o R² para amanhã quase não muda (0,19 → 0,20–0,26), as melhores têm pouco treino e a média de 5 muda de composição até 2014 |
| 2026-11-23 | **Validação cruzada temporal (`TimeSeriesSplit`, mestrando)**: 4 dobras de janela expansiva em 2011–2023, validações de 330 dias cobrindo 2020–2023, gap de 7 dias (`time_series_folds`, `split.cv_splits: 4`); padronização por dobra; baselines avaliados nas mesmas dobras | Dados temporais e autocorrelacionados: cada dobra treina só com o passado. Substitui o bloco fixo de validação na busca da MLP |
| 2026-11-23 | **MLP (mestrando): seed 42, pesos iniciais próximos de zero, Optuna com ativação, dropout, normalização, σ, otimizador, lr, weight decay, lote e scheduler; early stopping (paciência 20, até 200 épocas) em cada dobra; objetivo = RMSE médio das 4 dobras**; `MedianPruner` por dobra (10 trials iniciais, a partir da 2ª dobra); estudo `mlp_t1_tss_v1`; nº de épocas final = mínimo da curva média de validação das 4 dobras | Etapa 1 (configuração fixa) substituída. Teste 2024 só com confirmação |
| 2026-11-23 | **MLP simples (mestrando):** busca só camadas (1–6), neurônios (16–256, iguais em todas as camadas), ativação (ReLU, LeakyReLU, ELU, Tanh), dropout (0–0,5), σ inicial (0,001–0,05), lr (0,0001–0,01), weight decay (0–0,001) e lote (16, 32, 64; mestrando); **todos em escala linear**; otimizador fixo Adam; sem scheduler; sem BatchNorm/LayerNorm (as entradas já são padronizadas pelo `StandardScaler` por dobra, verificado no notebook); estudo `mlp_t1_tss_v4`, depois `v5` (linha abaixo) (o `v2`, com lote até 256, foi interrompido e apagado; o `v3` foi contaminado por um kernel do VS Code com o `src/tuning.py` antigo em memória e descartado; `make_study` agora guarda uma impressão digital do espaço de busca e recusa misturar espaços) |
| 2026-11-23 | **Busca da MLP mais rápida (mestrando: 106 min com 48 de 100 trials):** camadas 1–4, neurônios 16–128, lote 32 ou 64, até 100 épocas com paciência 15, 40 trials; estudo `mlp_t1_tss_v5` (substituído pela linha abaixo antes de rodar) | Medido no estudo `v4` (48 trials, interrompido): lote 16 ≈ 10× mais lento que 64 (2,6 × 0,24 min/trial) e TPE concentrado nele (41 de 48); > 180 neurônios 3× mais lento; 6 camadas com RMSE mediano pior (7,98); melhor época por dobra com mediana 16, p90 47, máx. 61. Os melhores trials ficaram todos em 6,98–7,09 (diferenças dentro do ruído entre dobras); persistência 6,59 |
| 2026-11-23 | **Neurônios por camada escolhidos numa lista: 16, 32, 64, 128 ou 256** (mestrando), cada camada com o seu valor (`units_0` … `units_3`); estudo `mlp_t1_tss_v6` | Busca categórica em vez de inteiro contínuo; demais limites da linha anterior mantidos |
| 2026-11-23 | **Barras de progresso (tqdm)** no treino (`fit(progress=...)`: época, RMSE de treino e de validação), na busca (`run_study(show_progress_bar=True)`: trials e melhor RMSE), nas curvas e na validação por dobra (mestrando); o teste usará o mesmo `refit_predict(progress=...)` | Só exibição: teste garante que a barra não altera o treino (pesos idênticos). Sem `ipywidgets` instalado, as barras são em texto |
| 2026-11-23 | **Teste da MLP em 2024 pedido pelo mestrando** (seção 7 do `06_mlp`): modelo final treinado uma vez em 2011-01-03 a 2023-12-24 (gap de 7 dias antes do teste) com a configuração e o nº de épocas da validação cruzada, seed 42; previsão dos 366 dias de 2024 em `results/predictions/mlp_2024.csv` (`date`, `obs`, `pred`, `seed_42`) e métricas em `results/benchmark.csv`; baselines ajustados no mesmo período e comparados nos mesmos dias; RMSE por mês e série do ano contra a estação | Avaliação única: nada de 2024 volta para ajustar o modelo |
| 2026-11-25 | **Referência dos modelos = regressão linear** (mestrando: "pare de comparar com a persistência"): MLP e XGBoost comparados só com a regressão linear de `rea(t)`, `rea(t−1)` nas mesmas dobras e em 2024; skill score = 1 − MSE(modelo)/MSE(regressão); comparações em todos os dias com alvo | A regressão usa exatamente a mesma informação dos modelos: mede o ganho da não linearidade. Trade-off registrado: a persistência (que vence todos na validação) deixa de aparecer nas tabelas dos modelos; continua descrita nos notebooks 02 e 04 |
| 2026-11-25 | **XGBoost (notebook 05) com as ferramentas mais simples** (mestrando): `XGBRegressor` (API scikit-learn), `TimeSeriesSplit` do scikit-learn (as mesmas 4 dobras da MLP, conferidas), grade `ParameterGrid` + `cross_validate` (144 combinações: `n_estimators` 100/300/600, `max_depth` 2/3/4/6, `learning_rate` 0,01/0,05/0,1, `subsample` 0,7/1,0, `min_child_weight` 1/10), perda quadrática, seed 42, sem padronização (árvores); sem Optuna. Curvas de treino e validação árvore a árvore; função aprendida desenhada contra a regressão; teste 2024 com `results/predictions/xgboost_2024.csv` | Notebook didático: árvore de exemplo com os dados, boosting passo a passo (resíduos, η) antes da fórmula | "Uma MLP simples de entender e de implementar". Trade-off registrado: em escala linear, ≈ 90% dos sorteios de lr caem acima de 0,001. A busca anterior (`mlp_t1_tss_v1`, espaço amplo) foi interrompida com 53 trials e não foi usada |
| 2026-11-21 | `ReduceLROnPlateau` monitora a perda de **treino** | O ajuste com validação e o reajuste final (sem validação) se comportam igual |
| 2026-11-22 | **Pesos iniciais próximos de zero nas redes** (mestrando), em vez da inicialização padrão do PyTorch: `N(0, σ²)`, vieses nulos, σ buscado pelo Optuna em [1e-4, 5e-2] (escala log); vale para MLP e LSTM | Pesos exatamente zero criariam simetria (neurônios idênticos); com σ = 0,01 os pesos ficam ≈ 20× menores que os padrão. Risco: sinal e gradiente iniciais encolhem com camadas e σ pequenos (pior com SGD). As buscas de MLP e LSTM foram **refeitas do zero** (a versão anterior, com inicialização padrão, deu RMSE de 6,92 na MLP e 7,38 na LSTM em 2024 e foi descartada) |
| 2026-11-22 | **Cada modelo prevê os 366 dias de 2024** e grava `results/predictions/<modelo>_2024.csv` (`obs`, `pred`, uma coluna por seed); `results/previsoes_2024.csv` reúne todos os modelos; métricas só nos 337 dias com dado da estação (mestrando) | O objetivo é a série do ano inteiro contra a estação; as entradas do SISAM existem em todos os dias |
| 2026-11-22 | Gráfico da série de 2024 × estação de Congonhas ao final dos notebooks 04 a 07 e painéis por modelo e sobreposição no 08 (mestrando) | Ver qual modelo ficou mais próximo da estação ao longo do ano |
| 2026-11-22 | **Curvas de aprendizado** (RMSE de treino, validação e teste por época ou árvore, 5 seeds) nos notebooks 05 a 07 (mestrando): (a) ajuste só no treino, (b) reajuste final em 2011–2023 | Diagnosticar sobreajuste e variância. **O teste entra só como diagnóstico, calculado depois de todas as decisões, e nunca decide época, árvores ou hiperparâmetros** (usá-lo para isso seria vazamento). Medir as curvas não altera o treino, e os resultados não mudaram |
| 2026-11-22 | Testes unitários (`tests/`), lint (`ruff.toml`, notebooks excluídos), executor `src/run_all.py` | O Windows desta máquina não tem `make`; os testes cobrem as regras do protocolo (sem dia futuro, blocos e gap, sem vazamento no registro, determinismo das redes) |
| 2026-11-23 | **Problema redefinido (mestrando): previsão de *t*+1** a partir de `rea_pm2_5(t)` e `rea_pm2_5(t−1)`; alvo = CETESB Congonhas em *t*+1 | Objetivo do trabalho. Consequência medida na EDA (notebook 02, seção 7): a informação linear das entradas sobre o alvo de amanhã é bem menor que sobre o de hoje; ver seção 3.3, item 13 |
| 2026-11-23 | Skill `ml-expert` obrigatória antes de qualquer código (seção 0); venv local em `trabalho_final/.venv` com kernel Jupyter próprio | Rigor (vazamento, baseline, reprodutibilidade) e didática padronizados |
| 2026-11-23 | **Tabela de modelagem indexada pelo dia previsto D** (`forecast_horizon_days: 1` no `config.yaml`): entradas `rea(D−1)`, `rea(D−2)` e calendário de D; blocos, gap e previsões de 2024 referidos a D; `make_sequences` exige `horizon` (sem padrão) | Blocos e métricas continuam referidos ao alvo; uma chamada antiga, escrita para a estimativa do mesmo dia, falha em vez de vazar a reanálise de D |
| 2026-11-23 | Calendário do dia previsto (decisão (c) da seção 9, adotada por ser conhecida de antemão) | Sem vazamento; o efeito domingo é do dia previsto |
| 2026-11-23 | **Persistência como baseline obrigatório**; referências `ref_obs_cal` e `ref_obs_cal_rea` (com obs(*t*)) só para medir o valor do SISAM | Regra da skill (baseline trivial primeiro); obs(*t*) continua fora das entradas até decisão do mestrando |
| 2026-11-23 | **Notebook 04 sem 2024:** baselines avaliados só na validação; a avaliação em 2024 de baselines e modelos será única, no fim | Ver números de 2024 antes de desenhar os modelos seria vazamento pelo pesquisador. As previsões de validação ficam em `results/baselines_validacao.csv` para comparar os modelos nos mesmos dias |

## 5. Protocolo do benchmark

Idêntico para todos os modelos (detalhes completos no enunciado do trabalho).

**Entradas (previsão de *t*+1, linha = dia previsto D):** só `rea_pm2_5(t)` = reanálise de D−1 e
`rea_pm2_5(t-1)` = de D−2, como vêm do SISAM. Descritivo no treino: r(obs(D), rea(t)) = 0,43;
r(obs(D), rea(t−1)) = 0,26; R² linear 0,19 com e sem *t*−1 (seção 3.3, itens 13 e 15). O observado de
*t* não é entrada (só o baseline de persistência). A LSTM recebe a janela `[rea(t−1), rea(t)]` (2
passos, 1 variável): a mesma informação da MLP e do XGBoost.

1. Treino 2011–2019 (reanálise e estação; 1º dia previsto 2011-01-03), validação 2020–2023, teste =
   **todo o ano de 2024** (avaliado uma vez). Blocos pelo dia previsto; 7 dias de alvo descartados no fim de cada bloco de ajuste; sem
   KFold/shuffle.
2. Validação: objetivo do Optuna e escolha do nº de épocas/árvores.
3. `StandardScaler` nas entradas e no alvo (redes) ajustado só nos dias de ajuste (`net_inputs`);
   previsões voltam a µg/m³ antes das métricas.
4. Perda: RMSE (`sqrt(mse + 1e-8)` no PyTorch; `reg:squarederror` + métrica `rmse` no XGBoost).
   Redes com pesos iniciais `N(0, σ²)`, σ ∈ [1e-4, 5e-2] (Optuna), vieses nulos.
5. Busca de hiperparâmetros (se adotada): Optuna `TPESampler(seed)` + `MedianPruner`, um SQLite por
   modelo e formulação (`results/optuna/<modelo>_t1_v1.db`).
6. Curvas de treino e validação (1 seed, sem early stopping); época/nº de árvores escolhido na
   validação. Modelo final e avaliação em 2024: a definir com o mestrando, modelo a modelo.
7. Previsão dos 366 dias de 2024 por modelo (`results/predictions/<modelo>_2024.csv`, combinado em
   `results/previsoes_2024.csv`) e métricas nos 337 dias com dado da estação (as mesmas para todos):
   RMSE (principal), MAE, R², MB, NMB, Pearson e POD/FAR/CSI a 15 e 25 µg/m³ →
   `results/benchmark.csv` (uma linha por modelo e seed). IC 95% do RMSE por bootstrap em blocos de 7 dias.
   Redes: pesos iniciais próximos de zero (σ buscado no Optuna).
8. Baselines (`src/baselines.py`): **persistência** obs(*t*), climatologia (±15 dias do dia do ano de
   D), reanálise bruta `rea(t)`, regressão linear e Random Forest (extra; ambas com rea(*t*), rea(*t*−1)).
   Notebook 04: só validação; 2024 depois, junto com os modelos.
9. Comparação (`comparison_table`): nos mesmos dias, IC 95% do RMSE por bootstrap em blocos, skill
   score (persistência e climatologia), erro por mês e por dia da semana; sem Diebold–Mariano.
10. Cortes de interpretação: resíduos por mês e por faixa de concentração.

## 6. Estrutura e comandos

```
trabalho_final/
├── CLAUDE.md  README.md  requirements.txt  config.yaml  Makefile  .gitignore
├── pytest.ini  ruff.toml
├── data/raw (fora do git)  data/processed
├── notebooks/   # 01 a 08
├── src/         # config, fetch, run_all, data (leitura, alvo, conjunto processado), features
│                # (entradas, blocos, sequências, padronização), stats, plots, metrics (métricas,
│                # skill score, bootstrap), baselines, nn (MLP/LSTM), tuning (Optuna), benchmark, utils
├── tests/       # pytest: entradas, blocos de tempo, métricas, redes, registro de resultados
└── results/     # benchmark.csv, tabela_resultados.csv, previsoes_2024.csv, predictions/, optuna/,
                 # best_params/, models/ (fora do git), figures/
```

**Ambiente local (2026-11-23):** venv em `trabalho_final/.venv` (Python 3.13 — o 3.12 não está
instalado nesta máquina; `requires-python >= 3.12`), criada com `py -3.13 -m venv .venv` e
`pip install -r requirements.txt` (+ `pytest`, `ruff`); kernel Jupyter registrado como
`pm25-congonhas` ("Python (.venv pm25 Congonhas)"); no VS Code, selecionar o interpretador `.venv`.
Os notebooks guardam o kernelspec genérico `python3` (portável); com a venv ativada ele aponta para ela.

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
- [x] 4. XGBoost (`05`): 100 trials, 5 seeds — formulação antiga, apagado em 2026-11-23
- [x] 5. MLP (`06`): 100 trials, 5 seeds — formulação antiga, apagado em 2026-11-23
- [x] 6. LSTM (`07`): 60 trials, 5 seeds — formulação antiga, apagado em 2026-11-23
- [x] 7. Comparação final (`08`)
- [x] Curvas de aprendizado (treino, validação e teste) nos notebooks 05 a 07
- [x] Verificação de execução em ambiente limpo (testes, lint, CLI do `pm25bench`, pipeline completa)
- [x] 2026-11-23: skill `ml-expert` (seção 0), venv local, EDA 01 e 02 refeitos em versão didática
      para a tarefa de previsão *t*+1 (executados sem erros na venv nova)
- [x] 2026-11-23: `src/` na previsão de *t*+1 (`features`, `baselines`, `metrics`: skill score e Holm;
      16 testes) e notebooks 03 (alinhamento) e 04 (baselines, só validação) refeitos e executados
- [x] 2026-11-23: entradas só rea(*t*), rea(*t*−1); divisão 2011–2019 / 2020–2023 / 2024 (reanálise
      só a partir de 2011); notebooks 01–04 ajustados e executados
- [x] 2026-11-23: modelos antigos apagados; **MLP etapa 1** (`06_mlp`: configuração fixa, 1 seed,
      curvas de treino e validação, comparação com baselines na validação)
- [ ] MLP: estabilizar o treino / busca de hiperparâmetros / avaliação em 2024 (decisão do mestrando)
- [ ] XGBoost (05) e LSTM (07), um por vez; depois a comparação (08, ainda da formulação antiga)
- [ ] Revisão dos resultados pelo mestrando; ablação com os outros poluentes; slides e artigo (SBC)

As etapas 3–7 de 2026-11-21 foram da formulação antiga (estimativa contemporânea) e foram
substituídas em 2026-11-23.

## 8. Resultados

**Situação em 2026-11-23:** modelos refeitos um a um; **nenhum modelo avaliado em 2024 ainda**. Tudo
abaixo é validação 2020–2023 (ajuste no treino 2011–2019), nos mesmos 1270 dias, com IC 95% do RMSE por
bootstrap em blocos de 7 dias. Entradas: só `rea(t)` e `rea(t−1)`.

| Previsão | RMSE (µg/m³) | IC 95% | MB | r | skill × persistência |
|---|---|---|---|---|---|
| persistência | **6,60** | 5,98–7,20 | +0,02 | 0,65 | 0 |
| MLP etapa 1 (melhor época, 104) | 7,35 | 6,98–7,79 | +2,65 | 0,49 | −0,24 |
| regressão linear | 7,60 | 7,25–8,01 | +3,26 | 0,49 | −0,33 |
| Random Forest | 7,95 | 7,57–8,37 | +3,29 | 0,42 | −0,45 |
| climatologia | 8,12 | 7,66–8,62 | +3,61 | 0,38 | −0,52 |
| reanálise bruta | 23,20 | 21,50–25,19 | +16,89 | 0,49 | −11,4 |

**MLP etapa 1 (`06_mlp`, 2 → 32 → 16 → 1, ReLU, Adam 10⁻³, lote 64, σ = 0,01, 1 seed).** RMSE de
treino cai de 8,45 a ≈ 7,7 em 10 épocas e fica parado (= regressão linear no treino, 7,72): a rede
converge para quase a solução linear e não sobreajusta. A validação oscila entre ≈ 7,35 e 7,80 de uma
época para outra, sem tendência: a "melhor época" (104) é o ponto mais baixo da oscilação, e a vantagem
sobre a regressão vem do viés menor (MB +2,65 × +3,26), dentro dos intervalos. As previsões têm desvio
3,6 µg/m³ contra 7,9 do observado (achatadas perto da média). Antes de treinar, a rede prevê a média
do treino (19,92) em todos os dias, com RMSE inicial = desvio do alvo (8,57).

**XGBoost (`05_xgboost`, 2026-11-25; grade de 144 combinações, TimeSeriesSplit de 4 dobras, seed 42).**
Escolhido: `max_depth` 2, `learning_rate` 0,01, 600 árvores, `subsample` 0,7, `min_child_weight` 1. Validação
cruzada 2020–2023 (1320 dias, previsões fora da amostra): **XGBoost 7,41 (IC 7,00–7,87) × regressão linear
7,42 (7,02–7,88)**, skill 0,00. **Teste 2024 (337 dias): XGBoost 8,81 (7,42–10,19) × regressão 8,88
(7,45–10,39)**, skill +0,02, MB +1,87. Usa quase só `rea(t)` (importância 0,89); acompanha a reta entre 10 e
80 µg/m³ de reanálise e **satura em ≈ 36 µg/m³** acima de ≈ 85 (árvores não extrapolam), sem alcançar os
picos de 60+ de ago–set/2024. Árvores profundas sobreajustam (treino 3,6–5 × validação 8,0–8,7). Previsões em
`results/predictions/xgboost_2024.csv`.

## 9. Problemas e pendências

- Pendências de *t*+1: janela da LSTM (fixa em 2 passos); a reanálise CAMS não existe em tempo real
  (em operação o insumo seria a previsão do CAMS): limitação; ablação com calendário, obs(*t*) ou outros
  poluentes só como experimento identificado, se o mestrando quiser.
- **Nota de procedimento (2026-11-23):** os testes de fumaça dos notebooks 05–07 (2 trials, épocas
  encurtadas, pasta de resultados temporária e apagada) imprimiram métricas de 2024 de configurações
  triviais, e a execução paralela interrompida gravou previsões do XGBoost, apagadas sem análise.
  Nada foi decidido com base nelas.
- **Nota de procedimento (2026-11-23):** o teste de fumaça da seção 7 do `06_mlp` (3 trials, 6 épocas,
  pasta temporária apagada) imprimiu métricas de 2024 de uma configuração trivial (MLP ≈ 9,1;
  persistência ≈ 7,2 µg/m³). Nada foi decidido com base nelas; a configuração real sai da busca.
- **Nota de procedimento (2026-11-25):** o teste de fumaça do `05_xgboost` (grade de 1 combinação,
  pasta temporária apagada) imprimiu métricas de 2024 de uma configuração trivial (XGBoost ≈ 9,5;
  regressão ≈ 8,9 µg/m³). Nada foi decidido com base nelas. Daqui em diante, testes de fumaça devem
  parar antes da seção de teste.
- `notebooks/08_comparacao.ipynb` ainda é o da formulação antiga (fora do `run_all`); será refeito
  depois dos três modelos.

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
- **Computação científica (15% da nota)**: falta um estudo de desempenho (tempo, memória, paralelização,
  CSV × Parquet, escalonamento para vários municípios/estações).
- **FAIR:** faltam `LICENSE`, `CITATION.cff`, DOI e a decisão sobre versionar `data/processed`.
- **Nota de procedimento (2026-11-21):** o teste de fumaça das redes (3 trials) imprimiu métricas de 2024
  antes da busca real; nada foi ajustado com base nelas, e a busca real foi executada do zero.
- **Nota de procedimento (2026-11-22):** as buscas das redes foram refeitas com pesos iniciais próximos de
  zero depois de já conhecidos os resultados de 2024 da versão anterior. A mudança foi pedida pelo
  mestrando por razão metodológica (não por desempenho no teste) e nenhum outro item foi ajustado.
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
- 2026-11-23 — Pedido do mestrando: (i) skill `ml-expert` obrigatória antes de qualquer código (seção 0;
  cópia em `../.claude/skills/ml-expert/SKILL.md`); (ii) problema redefinido para **previsão de *t*+1** com
  `rea_pm2_5(t)` e `rea_pm2_5(t−1)` (seções 1 e 4); (iii) venv local `trabalho_final/.venv` (Python 3.13,
  kernel `pm25-congonhas`), dados baixados de novo com hash verificado, 13 testes ok e
  `pm25_congonhas_diario.csv` regenerado byte a byte idêntico; (iv) notebooks 01 e 02 reescritos em
  versão didática (mapa de perguntas, exemplo numérico antes de cada fórmula, "implicação para o modelo"
  em cada seção, tabela de conclusões); novas análises: matriz de defasagens (01, seção 6) e informação
  disponível para *t*+1 com persistência como referência (02, seção 7; seção 3.3, item 13). Novas
  figuras `01_defasagens.png` e `02_informacao_t+1.png`.
- 2026-11-23 — Ajustes pedidos pelo mestrando nos notebooks 01 e 02: removidos Kruskal-Wallis (ciclo
  semanal agora por média e IC 95% bootstrap), VIF, séries com média móvel (figuras `01_series`,
  `02_serie` apagadas) e transformação log; distribuições na escala original para as duas séries
  (percentis, peso dos 5% maiores dias no erro quadrático, Q-Q observado × reanálise, `02_qq.png`);
  notebook 02 só com valores diários (removidos estatísticas e histograma horários, ciclo diurno
  `02_box_hora`, sensor travado e a comparação com a média diurna de 8–19 h), mantido o mapa de horas
  ausentes. Seção 3.3, item 14 substituído.
- 2026-11-23 — Etapa de alinhamento e baselines para a previsão de *t*+1 (versão simplificada no item
  seguinte): `config.yaml`
  (`forecast_horizon_days`); `src/features.py` (tabela indexada pelo dia previsto, `shift_days` por data,
  `persistence` em `ModelingData`, `make_sequences` com `horizon` obrigatório); `src/baselines.py`
  (persistência, referências com obs(*t*), `fit_predict_baselines` com `Pipeline`,
  `linear_coefficients`); `src/metrics.py` (`skill_score`, `holm`); testes (16). Notebook 03 refeito
  (linha do tempo da previsão, 6 verificações automáticas de vazamento, blocos e gap, deslocamento do
  "dia", reanálise bruta como previsão, viés por ano/mês, extremos; sem série de média móvel; figura
  `03_dispersao` substitui `03_serie_dispersao`). Notebook 04 refeito só na validação (exemplo real,
  skill score, IC por bootstrap em blocos, Diebold–Mariano + Holm em 6 perguntas fixadas antes,
  erro por mês e ano, coeficientes, sobreajuste da RF; `results/baselines_validacao.csv`). Seção 3.3,
  item 15. CSV processado idêntico.
- 2026-11-23 — Simplificação pedida pelo mestrando: notebook 03 sem a seção do deslocamento do "dia" do
  SISAM (figura `03_deslocamento` apagada; reanálise usada como vem); notebook 04 sem Diebold–Mariano
  (comparação por IC 95% bootstrap em blocos, skill score e erro por mês). Seções 3.3 (itens 10 e 15),
  4 e 5 atualizadas.
- 2026-11-23 — Entradas só `rea(t)`, `rea(t−1)` (sem calendário nem obs(*t*)); divisão treino 2011–2019,
  validação 2020–2023, teste 2024 inteiro, com reanálise só a partir de 2011; `src/features.py`
  (`net_inputs`, `split_dates` com entradas completas), `src/benchmark.py` (`comparison_table`,
  `save_val_predictions`); Diebold–Mariano e Holm removidos do `src/`; notebooks 01–04 ajustados (sem o
  comentário do "dia" do SISAM no 02). Execução paralela de XGBoost/MLP/LSTM interrompida a pedido do
  mestrando; modelos antigos apagados; **MLP etapa 1** (`06_mlp`): configuração fixa, 1 seed, RMSE de
  validação 7,35 na melhor época (regressão 7,60; persistência 6,60). 14 testes.
