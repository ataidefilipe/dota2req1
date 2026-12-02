# Processo de avaliação e raciocínio: do diagnóstico às Fases 0–4

Este documento registra todo o processo de avaliação feito em dezembro de 2026:
- o diagnóstico do estado do projeto;
- as três análises especializadas (Dota, dados/ML e mercados preditivos);
- o plano em fases;
- as decisões de implementação e o porquê de cada uma;
- a forma de avaliação sem acesso à rede;
- o que se aprendeu, incluindo um bug encontrado no meio do caminho;
- os critérios para colocar o modelo em operação.

O relatório numérico detalhado da avaliação sintética está em [AVALIACAO_FASES_0_4.md](AVALIACAO_FASES_0_4.md). O código das fases entrou no commit `fb7c771`.

---

## Sumário

1. [Ponto de partida: o estado do projeto](#1-ponto-de-partida-o-estado-do-projeto)
2. [Três linhas de análise](#2-três-linhas-de-análise)
3. [A síntese: um diagnóstico único](#3-a-síntese-um-diagnóstico-único)
4. [Plano em fases e o raciocínio da ordem](#4-plano-em-fases-e-o-raciocínio-da-ordem)
5. [Restrições do ambiente e decisões tomadas](#5-restrições-do-ambiente-e-decisões-tomadas)
6. [Implementação, fase por fase, com o porquê](#6-implementação-fase-por-fase-com-o-porquê)
7. [Como avaliar sem dados: o cenário sintético](#7-como-avaliar-sem-dados-o-cenário-sintético)
8. [Resultados e interpretação](#8-resultados-e-interpretação)
9. [O bug descoberto durante a avaliação](#9-o-bug-descoberto-durante-a-avaliação)
10. [Lições e conhecimento consolidado](#10-lições-e-conhecimento-consolidado)
11. [Limitações desta avaliação](#11-limitações-desta-avaliação)
12. [Próximos passos e critério de operação](#12-próximos-passos-e-critério-de-operação)
13. [Mapa de arquivos](#13-mapa-de-arquivos)

---

## 1. Ponto de partida: o estado do projeto

A conclusão da primeira avaliação foi direta. **O projeto não tinha vantagem sobre o mercado.** A infraestrutura funcionava, mas o modelo errava mais que a Polymarket e o paper trading dava prejuízo.

### 1.1 Métricas offline depois da correção do vazamento

O commit `dc859b4` eliminou o vazamento de alvo no `matchup_advantage`. Depois dele, os números foram estes:

| Modelo | Teste | AUC | Brier | Acurácia |
|---|---|---|---|---|
| LR stacking (Elo+Draft) | CM Patch 61 (n=1396) | 0,525 | 0,2505 | 52,6% |
| Rede neural | CM Patch 61 (n=1077) | 0,516 | 0,2531 | 51,9% |
| NN, só partidas pro | n=28 | **0,40** | 0,288 | 46% |
| Só Elo, pro fora do período de treino | n=500 | 0,621 | 0,2383 | 59,0% |
| Stacking, pro fora do período de treino | n=500 | **0,626** | **0,2375** | 59,6% |

O que se concluiu:

- **Quase todo o sinal vinha do Elo.** O draft somava cerca de +0,005 de AUC. No stacking, o peso do draft era de 0,28 a 0,40, contra cerca de 1,08 do Elo.
- **A rede neural estava em overfitting.** O melhor `val_loss` aparecia entre as épocas 5 e 7. Depois, o `train_loss` caía de 0,66 para 0,51 enquanto a AUC de validação voltava para cerca de 0,50. Nas partidas pro, ela ficava abaixo do acaso.
- **A documentação estava desatualizada.** O README e o EVOLUCAO anunciavam ROC-AUC de 0,78 a 0,81. Esses números eram efeito do vazamento.

### 1.2 Paper trading no Railway (22 mapas liquidados)

- **Maker:** 5 vitórias e 12 derrotas, PnL de **−$196 (ROI −27%)**.
- **Taker:** PnL de −$220 (ROI −33%).
- **Brier (menor é melhor):** **mercado 0,163**, LR 0,218, ensemble 0,222, NN 0,240.
- **As perdas se concentravam em azarões.** Com preço de entrada abaixo de 0,45, o ROI foi de −39%.
- **Amostra pequena:** o IC de 95% do ROI era de −27% ± 67 pp. O PnL sozinho não prova nada, mas o Brier mostra com clareza que o mercado é mais calibrado que o modelo.

### 1.3 Primeira hipótese causal

Três causas se somavam para produzir o viés pró-azarão:

1. Times sem histórico começavam com Elo 1500, otimista demais.
2. A NN puxava as probabilidades para 50%, e o ensemble 50/50 herdava essa distorção.
3. O Kelly não tinha trava. Um erro de 20 pp numa odd de 0,06 virava EV de +300%, e a aposta ia sempre ao teto.

---

## 2. Três linhas de análise

O pedido foi analisar o projeto sob três ópticas, todas com o mesmo objetivo: **melhorar o desempenho geral**. Cada afirmação importante foi conferida no código.

### 2.1 Especialista em Dota: o que importa e o que está sobrando

**O que estava atrapalhando:**

- **O filtro de duração de 30 minutos** (`filters.py:40` e `build_features.py:63`) descartava justamente os atropelos, em que o favorito esmaga o azarão.
  - O modelo aprendia só com jogos disputados e por isso subestimava favoritos.
  - Essa é uma causa direta da compressão das probabilidades e do viés pró-azarão.
- **O treino era dominado por pubs.** No Patch 61 eram 1.200 partidas de Ranked AP e 600 de public CM, contra 85 pro. Nas pubs o Elo vale zero, então o modelo aprendia o comportamento de pubs.
- **Features que não servem para o cenário pro:**
  - sinergias de Ranked AP;
  - `early/late_power` calculado sobre durações de todos os patches;
  - tags estáticas de herói;
  - MMR e rank_tier, que nem chegam ao worker em produção;
  - 508 one-hots de pick separados por lado.

**O que faltava, em ordem de impacto:**

1. **Rating com noção de tier e de incerteza.** O `leagueid` estava no banco e não era usado. 413 dos 778 times tinham menos de 5 jogos e partiam de 1500, como se fossem um time pro mediano.
2. **Continuidade do roster e detecção de stand-in**, a partir dos `account_ids` já existentes.
3. **Domínio do jogador sobre o herói** (comfort e signature picks). O modelo via o herói, mas não quem o jogava.
4. **Meta pro do patch**: win rate e taxa de contestação (pick+ban) no cenário pro.
5. **Ordem do draft** (first e last pick). A coluna `draft_events.order` existia e era ignorada.
6. **Contexto de série:** número do jogo, placar, tipo BO1/BO3/BO5.
7. **Bans ao vivo**, que dependem da `STEAM_API_KEY` no Railway.

### 2.2 Especialista em dados e ML: as técnicas estão adequadas?

**Problemas graves:**

- **A probabilidade do modelo não passava de cerca de 0,80,** mesmo quando o mercado precificava 0,88 a 0,94. As causas:
  - ratings comprimidos (do percentil 5 ao 95, só de 1439 a 1566);
  - `C=0.05` no LR do Elo, uma regularização forte demais;
  - Elo de time com coeficiente quase zero;
  - histórico começando só em março de 2026.
- **O Elo ficava congelado em produção.** O worker nunca chamava `update_match`, e a inferência não passava `current_ts`, então o decaimento usado no treino não acontecia ao vivo.
- **A NN não tinha sinal e comprimia o ensemble.** Usava `label_smoothing=0.06`, que comprime a saída de propósito. A temperatura foi ajustada com só 324 partidas, e o ramo de MMR ficava vazio em produção.
- **A métrica de seleção enganava.** 97% do teste era public CM, onde o Elo vale zero. O teste pro tinha n=47, e os hiperparâmetros foram escolhidos olhando o próprio teste várias vezes.

**Problemas médios:**

- O modelo de produção não era retreinado com todos os dados.
- O intercepto do stacking criava um viés de −2,6 pp contra o Radiant.
- O meta-modelo do stacking foi ajustado com modelos-base menos confiantes que os de produção.

**Tecnologias avaliadas:**

| Tecnologia | Custo | Ganho esperado | Decisão |
|---|---|---|---|
| Glicko (RD/incerteza) com prior por tier e histórico longo | baixo | alto | **implementado** |
| Atualização online do rating no worker | baixo | alto | **implementado** |
| Modelo residual do mercado `logit p = a·logit p_mkt + b·logit p_model + c` | baixo | muito alto | **implementado** |
| Boosting (HGB/LightGBM) sobre features densas | médio | médio | implementado como opção; perdeu para o LR |
| Embeddings e redes profundas | alto | baixo com ~poucos milhares de jogos pro | **descartado** |

O raciocínio do residual: o preço da Polymarket é a melhor informação disponível. Em vez de competir com ele, a pergunta certa é *o que o modelo acrescenta ao preço*. O coeficiente `b` responde isso diretamente.

### 2.3 Especialista em mercados preditivos: regras e padrão de negociação

**Problemas na execução:**

- **Edge medido pela razão p/preço** (`engine.py:441`). Um erro de 15 pp numa odd de 0,06 vira +300% de EV, e o Kelly aposta o teto. A vantagem deve ser medida em **pontos percentuais de probabilidade**.
- **Simulação maker otimista.** Assumia execução total a `best_bid + tick` com tick fixo de 0,01. Na prática, uma ordem passiva só executa quando o fluxo vai contra você (seleção adversa).
- **O matcher podia casar o jogo errado.** Escolhia o mercado aberto de menor `game_number` ainda não visto, sem olhar o placar da série (`matcher.py:107-117`).
  - Se o worker perdia o G1, o G2 podia ser casado com o mercado do G1, já decidido (0,001/0,999).
  - Isso também pode contaminar o Brier do mercado.
- **Liquidação incompleta.** Só liquidava com um lado a ≥0,99. Mapas cancelados, que resolvem em 50-50, ficavam abertos para sempre, e remakes não eram tratados.
- **O delay da transmissão não era salvo.** Quando o worker vê o draft, o mercado provavelmente já precificou.
- **Sem limite de exposição por série.** Por exemplo, Yandex vs HULIGANI G1 e G2 foram duas apostas no mesmo azarão.

**Regras de mercado que precisam ser respeitadas:**

- **Taxa taker parabólica:** `feeRate · p · (1−p)` por ação. Maker não paga taxa, mas sofre seleção adversa.
- **Tick variável:** cada livro informa o próprio `tick_size` e o `min_order_size`.
- **Mapas não jogados resolvem em 50-50.**
- **Mercados de mapa já decididos** continuam listados por um tempo com preço próximo de 0/1 e não podem ser negociados como se estivessem abertos.

**Padrão de negociação recomendado:**

- **Combinar em logit:** `logit p* = 0,75·logit p_mkt + 0,25·logit p_model`, e ajustar os pesos por regressão quando houver dados (Fase 4).
- **Regras de entrada:**
  - edge de pelo menos 4 pp e EV de pelo menos 3%;
  - preço entre 0,25 e 0,75;
  - spread de no máximo 0,03;
  - liquidez de pelo menos $5k.
- **Dimensionamento:** Kelly de 0,10 a 0,15 sobre p*. Teto de 2% por mapa, 4% por série e 10% de exposição aberta.
- **Momento:** entrar só entre o fim do draft e a buzina (`game_time ≤ 0`).
- **Métricas principais:**
  - **CLV**: preço de entrada comparado ao preço na buzina e alguns minutos depois;
  - **Brier pareado com o mercado**, com IC.
- **Tamanho de amostra:** para detectar +10% de ROI com significância são precisas cerca de **400 apostas**. Antes disso, o PnL é ruído.

---

## 3. A síntese: um diagnóstico único

As três linhas chegaram ao mesmo diagnóstico por caminhos diferentes:

1. **O pouco sinal que existe está no rating** (Elo), não no draft.
2. **O modelo comprime as probabilidades em direção a 50%,** por causas que se somam:
   - o filtro de 30 min;
   - o treino com pubs;
   - a regularização forte;
   - o rating congelado e com prior otimista;
   - o label smoothing da NN e o ensemble 50/50.
3. **A execução transformava compressão em prejuízo.** Um modelo comprimido "vê valor" em todo azarão, e o EV relativo mais o Kelly sem trava apostavam o teto justamente nesses casos.
4. **O código ignorava o preço da Polymarket,** que é a melhor informação disponível.

A cadeia causal: **compressão → falsa vantagem no azarão → EV relativo infla → Kelly no teto → perdas concentradas em long-shots.**

---

## 4. Plano em fases e o raciocínio da ordem

| Fase | Objetivo | Por que nessa ordem |
|---|---|---|
| **0. Estancar a perda** | Travas de execução, blend com o mercado, NN fora, matcher e liquidação corrigidos | É barata e protege o capital imediatamente, independe de qualquer melhoria do modelo |
| **1. Instrumentar** | CLV, Brier pareado com IC, fill maker simulado, snapshots, replay de política | Sem medição confiável não dá para saber se as fases seguintes ajudam |
| **2. Refazer dados e rating** | Sem filtro de 30 min, só pro+community, Glicko com tier, rating online, walk-forward pro-only | Ataca a causa raiz da compressão e corrige a métrica de seleção |
| **3. Features pro densas** | Comfort jogador×herói, meta pro, série, ordem de draft, heróis simétricos; sem features de pub | Só faz sentido depois que o rating e a avaliação estão corretos |
| **4. Residual de mercado** | Medir o que o modelo acrescenta ao preço; só operar com peso maior se isso for significativo | É o único caminho realista para vantagem, mas depende de dados acumulados |

Princípio do plano: **primeiro parar de perder, depois medir, depois melhorar o modelo, e só então aumentar a confiança nele.**

---

## 5. Restrições do ambiente e decisões tomadas

- **Rede corporativa:** o DNS resolvia OpenDota, STRATZ e Polymarket para o filtro (Umbrella).
  - O bloqueio **não foi contornado**, por ser uma política da empresa.
  - O PyPI estava acessível, então foi criado o `.venv` com as dependências.
- **CLI do Railway sem login:** não foi possível consultar o Postgres de produção.
- **Decisões do usuário:**
  - **Dados:** "Só código + testes". Todas as fases foram implementadas com testes unitários e scripts prontos para rodar numa rede liberada.
  - **Paper trades reais:** "Pular por enquanto". A Fase 4 foi testada com dados sintéticos; a avaliação real fica para depois.
- **Consequência:** era preciso uma forma de avaliar sem dados reais. Daí o cenário sintético (seção 7).
- **LGPD:** o pipeline usa `account_ids` e o histórico jogador×herói (dados pessoais de jogadores). Pela orientação da organização: caso o projeto envolva dados pessoais ou dados pessoais sensíveis, comunique ao time de Segurança da Informação pelo e-mail seginfo@gcb.com.br.

---

## 6. Implementação, fase por fase, com o porquê

### Fase 0: política de trading (`src/betting/policy.py`, `engine.py`, `worker.py`, `matcher.py`)

| Mudança | Porquê |
|---|---|
| `TradingPolicy` imutável, configurável por `TRADING_<CAMPO>` e versionada (`POLICY_VERSION`) | Torna a política auditável e reprodutível em cada trade gravado |
| Blend logit com o mercado (peso do modelo 0,25) | O mercado é muito mais calibrado. O modelo só desloca o preço, não o substitui |
| NN fora do ensemble (`use_nn=False`) | AUC 0,40 em pro e compressão por label smoothing |
| Edge em pp (≥4), EV ≥3%, preço em [0,25; 0,75] | Elimina o "EV de +300%" das odds extremas |
| Spread ≤0,03, liquidez ≥$5k, profundidade mínima | Só opera onde o preço é informativo e executável |
| Kelly 0,12, teto de 2% por mapa, 4% por série e 10% aberta | Limita a correlação entre mapas da mesma série e o risco total |
| Entrada só até a buzina (`max_game_time=0`) | Depois disso o mercado já incorporou o draft |
| Mercado decidido (≤0,03 ou ≥0,97) bloqueado | Evita negociar mapas já resolvidos |
| Tick e mínimo de ordem lidos do livro | O tick fixo de 0,01 gerava preços maker inválidos |
| Matcher: pula mapas decididos, usa `series_game_number` e nunca troca o G1 pelo G2 | Elimina o casamento com o jogo errado |
| Liquidação 50-50 (`split`) e flag de remake | Mapas cancelados não ficam abertos para sempre |
| `require_model_favors_side` (adicionada durante a avaliação) | Ver seção 9 |

### Fase 1: instrumentação (`src/evaluation/paper_metrics.py`, `scripts/eval_paper_trading.py`)

- **Brier e log-loss pareados contra o mercado nos mesmos mapas,** com IC por bootstrap. Comparar modelos em amostras diferentes engana.
- **CLV nos checkpoints horn, 60 s, 180 s e 300 s, e no fechamento.** É a métrica de vantagem que converge muito mais rápido que o PnL.
- **Fill maker simulado:** a ordem só conta como executada se o livro depois cruzar o preço.
- **ROI com IC** e número de apostas necessário.
- **Replay legado × Fase 0** com os trades gravados, agora com modo maker e modo taker com taxa.
- **Storage:**
  - colunas novas (p_model, p_market, p*, edge, delay, tick, motivo de bloqueio, versão da política etc.);
  - tabelas `market_snapshots` e `kv_state`;
  - migração automática no Postgres e no SQLite.

### Fase 2: dados e rating

- **Filtro de duração reduzido para 10 min** (`MIN_MATCH_DURATION_S=600`), só para remover remakes e abandonos.
- **Ingestão via OpenDota Explorer** (`src/opendota/explorer_ingest.py`) com `league_tier`, `series_id`, `series_type` e `hero_id` por jogador.
- **`GlickoTracker`** (`src/features/ratings.py`):
  - RD por time e por jogador;
  - prior por tier (premium 1650, professional 1550, amateur 1400, desconhecido 1450);
  - prior pelo roster para times novos de jogadores conhecidos;
  - RD que cresce com a inatividade;
  - continuidade do roster;
  - peso menor para ligas community.
- **`RatingUpdater`** (`src/polymarket/rating_updater.py`):
  - aplica os resultados liquidados e as partidas novas de `/proMatches`;
  - é idempotente por match_id;
  - persiste em `kv_state` para sobreviver a redeploys.
- **`current_ts` na inferência,** para que o decaimento do rating aconteça também ao vivo.
- **Walk-forward mensal pro-only** (`src/model/walk_forward.py`):
  - cada dobra treina com todo o passado e avalia só os jogos pro do mês seguinte;
  - mede log-loss, Brier, AUC, ECE, curva de confiabilidade e caudas;
  - inclui tuning do Glicko por log-loss prequencial.
- **Peso 0 para pubs** no treino do LR legado.

### Fase 3: modelo pro (`src/features/pro_features.py`, `src/model/pro_model.py`)

- **Features densas antissimétricas** (trocar Radiant e Dire inverte o sinal):
  - Glicko de time e roster, jogos e continuidade;
  - **comfort jogador×herói**, que atribui cada herói ao jogador do time com mais jogos nele, porque o feed ao vivo nem sempre informa o par;
  - win rate com shrinkage;
  - **meta pro do patch** (win rate e contestação);
  - **placar da série e vencedor do jogo anterior**;
  - ordem do draft como opção, porque os feeds ao vivo não a informam.
- **Heróis em codificação simétrica** (+1 Radiant, −1 Dire), com regularização própria (`c_hero`).
- **`ProMatchPredictor`** tem a mesma interface do preditor antigo. O worker o carrega automaticamente quando `models/pro_model.joblib` existe. O placar da série vem do feed da Steam.

### Fase 4: residual de mercado (`src/model/market_residual.py`, `scripts/backtest_polymarket_history.py`)

- **Regressão `y ~ logit p_mkt + logit p_model`** sem regularização. O blend só é aprovado se:
  - o IC de 95% de `b` exclui 0;
  - **e** a melhora de log-loss **fora da amostra**, em dobras cronológicas, tem IC inteiramente abaixo de 0.
- **O resultado vai para `models/market_blend.json`.** A política só usa os coeficientes se `use_for_trading=true`.
- **Backtest histórico:**
  - busca eventos encerrados na Gamma e o preço pré-jogo no CLOB `prices-history`;
  - usa o início do evento para o G1 e o momento em que o mapa anterior foi decidido para os demais;
  - associa cada mapa às partidas do banco por nome do time, janela de tempo e ordem na série;
  - usa previsões estritamente fora da amostra.

---

## 7. Como avaliar sem dados: o cenário sintético

Sem rede não há dados reais novos. Em vez de implementar sem avaliar, foi construído um **gerador sintético com processo conhecido** (`src/evaluation/synthetic.py`). O objetivo não é medir o desempenho real, e sim **verificar que cada componente se comporta como deveria quando o sinal existe, e que as travas funcionam quando não existe**.

O processo gerador codifica as hipóteses do especialista em Dota:

- 70 times em 3 tiers, com força latente que **deriva no tempo**;
- 5 jogadores por time com habilidade própria; **trocas de elenco** e **stand-ins** ocasionais;
- **meta por patch** (força de herói renovada a cada 75 dias) e **4 heróis de assinatura por jogador**;
- draft com bans do meta e picks guiados por meta e assinatura;
- séries BO1/BO3/BO5 com um pequeno **momentum** dentro da série;
- **duração dependente da margem:** favoritos fortes vencem rápido. Isso permite testar diretamente o efeito do filtro de 30 min;
- **preço de mercado** = probabilidade verdadeira + ruído no logit, em dois regimes: ruidoso (sd 0,30) e afiado (sd 0,10, mais próximo do Polymarket real).

O script `scripts/eval_synthetic_phases.py` executa:

1. o experimento do filtro de duração;
2. Glicko contra Elo;
3. o walk-forward com todos os modelos;
4. o residual de mercado nos dois regimes;
5. o Monte Carlo das políticas, com bootstrap por série, execução maker e taker, e as variantes de modelo.

---

## 8. Resultados e interpretação

Os números completos estão em [AVALIACAO_FASES_0_4.md](AVALIACAO_FASES_0_4.md). Aqui fica a leitura.

**O cenário.** O oráculo tem log-loss de 0,644 e a constante, 0,693. O Dota pro é intrinsecamente ruidoso, então **ganhos de modelo reais são da ordem de milésimos de log-loss**. Isso calibra a expectativa: não existe um modelo de "AUC 0,80" para jogos pro.

**O filtro de 30 min é a causa da compressão.** Com o filtro, o desvio das previsões é 0,044 e o log-loss 0,682. Sem ele, 0,124 e 0,663. O filtro remove exatamente as vitórias rápidas dos favoritos. Isso confirma a hipótese do especialista em Dota.

**Glicko é melhor que o Elo antigo.** O log-loss prequencial foi 0,671 contra 0,678. Os melhores parâmetros foram crescimento de RD baixo (5/dia) e prior padrão de 1400, conservador para times desconhecidos.

**Walk-forward (16 dobras, 4.974 jogos pro):**

- O `pro_lr_full` (densas + heróis) foi o melhor, com log-loss 0,6626 contra 0,6705 do Elo legado (−0,008).
- **Heróis só ajudam com regularização muito forte.** Com `c_hero=0,05` eles pioravam o modelo (0,674). A grade levou a `c_hero=0,003`. Com poucos milhares de jogos, 160 colunas de herói são sobretudo ruído.
- **O HGB sobreajusta** (0,677). Árvores não compensam nesse volume, e o LR é o padrão.
- O `glicko_only` cru tem boa AUC, mas ECE alto (0,036). Rating bruto não é probabilidade calibrada, e o LR por cima faz a calibração.

**Residual (Fase 4).** No mercado ruidoso, b = 0,39 com IC [0,25; 0,56], a melhora fora da amostra é significativa, e o blend é **aceito**. No mercado afiado, b = 0,04 com IC [−0,12; 0,22], o blend chega a piorar fora da amostra, e é **recusado**. O teste faz exatamente o que deveria: só dá peso ao modelo quando ele acrescenta informação ao preço.

**Monte Carlo de políticas:**

- **Contra um mercado eficiente, nenhuma política lucra.** Em taker no mercado afiado, todas as variantes ficam com ROI perto de 0, com IC cruzando 0.
- **O ganho da Fase 0 é de risco, não de lucro.** São cerca de 200 apostas contra cerca de 4.000 da política legada, uns 20× menos exposição.
- **Com a trava de lado favorecido, a fatia de long-shots cai para 8–14%** com o modelo pro.
- **No mercado ruidoso, o blend da Fase 4 mais o modelo pro** foi a única variante com bom ROI (+11%, IC [+1%; +19%] em taker) e quase sem long-shots (5%).
- **A política legada parece lucrativa no sintético.** É artefato: o sintético não tem vazamento, pubs no treino, mercados já decididos nem seleção adversa, que foram as causas do −27% real. Ele reproduz só o mecanismo de compressão.

---

## 9. O bug descoberto durante a avaliação

O Monte Carlo revelou um defeito no próprio desenho da Fase 0. Com um **modelo comprimido** (p perto de 0,5), o pooling logit

```
logit p* = 0,75·logit p_mkt + 0,25·logit p_model
```

puxa a probabilidade **do mercado** em direção a 0,5. Em todo mapa com um favorito claro, p* fica abaixo do preço do favorito e acima do preço do azarão, e o sistema "encontra" edge no azarão. A vantagem é fabricada pela compressão, não por informação. Na simulação, **57–68% das apostas da Fase 0 com o modelo comprimido eram long-shots**. É o mesmo mecanismo das perdas reais, que voltava por outro caminho.

**Correção:** a trava `require_model_favors_side` (padrão `True`). Só é permitido apostar num lado se o **próprio modelo** o considera favorito (`p_model_lado ≥ 0,5`).

- Ela elimina o long-shot estrutural: apostar no azarão só porque o modelo é menos confiante que o mercado.
- O custo é bloquear apostas legítimas num azarão subprecificado, por exemplo um modelo que diz 40% num mercado que paga 25%.
- Ela pode ser desligada (`TRADING_REQUIRE_MODEL_FAVORS_SIDE=false`) quando um blend da Fase 4 aprovado mostrar que o modelo tem informação.

Implementada em `TradingPolicy.side_allowed`, `evaluate_clob_opportunity(allowed_sides=...)`, no worker e no replay. Está coberta por testes.

**Lição:** combinar com o mercado não neutraliza a compressão do modelo. Qualquer pooling herda o viés de escala do componente comprimido. Por isso a escala do modelo precisa ser estimada (o coeficiente `b` da Fase 4) e não assumida.

---

## 10. Lições e conhecimento consolidado

1. **Vazamento produz números bons demais.** Um AUC de 0,80 em previsão de draft de Dota é sinal de vazamento, não de modelo bom. O teto realista para jogos pro, antes do jogo, fica em torno de 0,60–0,65 de AUC.
2. **Filtros "de qualidade" podem enviesar o alvo.** Remover jogos curtos parecia limpar ruído, mas removeu justamente os casos que ensinam o modelo a ser confiante.
3. **A população de treino precisa ser a de uso.** Pubs têm outra dinâmica (sem rating de time, outro meta). Treinar com elas e operar em pro degrada o modelo.
4. **Em Dota pro, o sinal está em quem joga, não só no que se escolhe.** Rating de time e roster, continuidade e comfort explicam mais que a composição de heróis isolada.
5. **Rating congelado é rating errado.** Sem atualização online, os resultados do torneio em andamento, que são justamente os mais informativos, ficavam de fora.
6. **A métrica de seleção precisa espelhar o uso:** walk-forward, só pro, sem olhar o teste repetidamente.
7. **O mercado é o benchmark, não um adversário.** A pergunta útil é "o modelo acrescenta algo ao preço?", e isso se mede com o residual e o Brier pareado.
8. **Vantagem se mede em pontos percentuais, não em razão.** EV relativo infla nos extremos, e somado ao Kelly concentra o risco onde o modelo é pior.
9. **Simulação maker sem seleção adversa é otimista por construção.** Fill garantido abaixo do meio do livro é vantagem grátis que não existe.
10. **PnL com poucas apostas é ruído.** Com 17 apostas, o IC do ROI é de ±67 pp. CLV e Brier pareado convergem muito mais rápido.
11. **Travas não criam lucro, reduzem dano.** Contra um mercado eficiente, o melhor resultado possível de uma política é perder pouco e apostar pouco.
12. **Avaliar com um gerador sintético é útil e limitado.** Ele valida mecanismos e encontra bugs (como o da seção 9), mas não substitui dados reais e pode esconder falhas que ele mesmo não modela.

---

## 11. Limitações desta avaliação

- **Nenhum dado real novo foi usado,** por causa da rede bloqueada. Todos os números das seções 8 e 9 são sintéticos.
- **O sintético reflete as hipóteses do gerador.** Se o Dota real tiver outra estrutura (por exemplo, comfort fraco ou meta pouco relevante), os ganhos da Fase 3 podem não se repetir.
- **O regime "afiado" (sd 0,10) é uma aproximação** do Polymarket real, que no paper trading teve Brier de 0,163.
- **A execução maker do replay é otimista.** A execução taker com taxa é a referência conservadora.
- **O backtest histórico da Fase 4 depende da associação por nome de time,** que pode falhar em renomeações e tags. O script descarta os mapas com resultado inconsistente.
- **A Fase 0 em produção ainda não foi observada.** O próximo paper trading é que vai mostrar o CLV real.

---

## 12. Próximos passos e critério de operação

Rodar numa rede liberada, nesta ordem:

```
python -m src.opendota.explorer_ingest --since 2024-01-01
python -m src.model.walk_forward --tune-glicko
python -m src.model.pro_model train
python scripts/backtest_polymarket_history.py --pages 20 --write-blend
python scripts/eval_paper_trading.py --min-settled 100
```

Também:

- configurar a `STEAM_API_KEY` no Railway, para ter bans e placar de série ao vivo;
- fixar a versão do scikit-learn;
- auditar no Postgres os trades antigos com preço de mercado ≤0,02 ou ≥0,98, possivelmente contaminados pelo bug do matcher.

**Critério para operar com peso de modelo acima de 0,25:** as duas condições precisam valer com 95% de confiança.

1. O backtest da Fase 4 aprova o blend: `b > 0` e melhora de log-loss fora da amostra.
2. O paper trading da Fase 0 mostra **CLV médio positivo**.

Se não, a recomendação é **não operar**: o mercado já precifica o que o modelo sabe, e o projeto deve ser tratado como ferramenta de análise, não de aposta.

---

## 13. Mapa de arquivos

| Área | Arquivo |
|---|---|
| Política e travas | `src/betting/policy.py`, `src/betting/engine.py` |
| Worker, matcher, storage | `src/polymarket/worker.py`, `matcher.py`, `storage.py`, `live_watcher.py`, `client.py` |
| Rating online | `src/polymarket/rating_updater.py` |
| Métricas de paper trading | `src/evaluation/paper_metrics.py`, `scripts/eval_paper_trading.py` |
| Ingestão | `src/opendota/explorer_ingest.py`, `src/db/schema.py`, `src/db/repo.py` |
| Rating e features pro | `src/features/ratings.py`, `src/features/pro_dataset.py`, `src/features/pro_features.py` |
| Modelo pro e avaliação | `src/model/pro_model.py`, `src/model/walk_forward.py` |
| Residual de mercado | `src/model/market_residual.py`, `scripts/backtest_polymarket_history.py` |
| Avaliação sintética | `src/evaluation/synthetic.py`, `scripts/eval_synthetic_phases.py`, `reports/synthetic_eval.json` |
| Testes | `tests/test_trading_policy.py`, `tests/test_paper_metrics.py`, `tests/test_pro_pipeline.py`, `tests/test_polymarket.py` |
| Relatórios | `docs/AVALIACAO_FASES_0_4.md`, este documento, `docs/DIAGNOSTICO_PAPER_TRADING_RAILWAY.md` |
