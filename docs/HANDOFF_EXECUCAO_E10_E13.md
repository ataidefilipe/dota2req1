# Handoff para o agente de execução: premissas revisadas e frentes E10–E13

Data: 2026-12-03 · Base: commit `c5154fc` mais a avaliação local
[`AVALIACAO_EXPLORACAO_E1_E9.md`](AVALIACAO_EXPLORACAO_E1_E9.md).

> **Status (2026-12-05): encerrado.** A exploração (`reports/research/RESUMO_e10_e13_exploration.md`)
> reprovou os portões de E10, E12 e E13, e H11c deu ROI de −6%. H11a/H11b são inválidas por um bug de
> orientação: `src/research/maker.py` usa `p_horn`, que é do time A, como se fosse o preço do Radiant.
> Por decisão do dono do projeto, o bug não será corrigido, porque não muda a decisão. A linha de trading
> pré-jogo foi arquivada. O próximo plano é
> [`PLANO_PREDICAO_DRAFT.md`](PLANO_PREDICAO_DRAFT.md).

**Para quem é:** o agente que roda na máquina com rede (OpenDota, Polymarket), com o banco de partidas e
com acesso ao Railway. Este documento é autocontido. Leia as seções 0 a 3 antes de qualquer coisa e
execute as tasks da seção 5 na ordem da seção 6.

**De onde vem:** a análise foi feita numa máquina corporativa sem rede para essas APIs e sem o banco.
Tudo que dependia de dados novos ficou como task.

---

## 0. Regras invioláveis

1. **Nenhuma ordem real.** Só APIs de leitura. `use_for_trading` continua `false`. Paper trading, só
   simulado.
2. **Holdout.** Mapas com `start_time ≥ 2026-12-03` são o conjunto de confirmação.
   * Não calcule as estatísticas de H1b/H4 (nem nenhuma de E1–E9) sobre eles antes da fase de
     confirmação (`run_research.py --phase confirmation`, com ≥ 300 mapas).
   * As hipóteses novas (seção 4) usam a mesma divisão: exploração até 2026-12-02, confirmação depois.
3. **Pré-registro primeiro.** As hipóteses da seção 4 foram escritas **antes** de coletar trades,
   profundidade de livro ou props. Transcreva-as para `src/research/preregistration.py` (task T24)
   **antes** de rodar qualquer análise com os dados novos. Não mude limiares, janelas ou o corte de
   regime (2026-07-01) depois de ver os dados.
4. **LGPD.**
   * `paper_trades` tem `radiant_account_ids_json` e `dire_account_ids_json` (dado pessoal
     pseudonimizado). Nunca exporte essas colunas para arquivos versionados nem as copie para
     relatórios.
   * Os relatórios saem agregados.
   * Caso o seu projeto envolva dados pessoais ou dados pessoais sensíveis, comunique ao time de
     Segurança da Informação através do e-mail seginfo@gcb.com.br.
5. **Segredos.** Credenciais do Railway e chaves de API ficam fora do repositório e fora dos logs.
   Nada de `DATABASE_URL` em commits.
6. **Deploy no Railway** (task T23) só com o OK explícito do dono do projeto.
7. **Limites de taxa.** Respeite os limites documentados das APIs, com backoff. Não use proxies nem
   formas de contornar bloqueio.
8. **Commits.** Só relatórios agregados, código e docs (como no `c5154fc`). Dados brutos (trades, livros,
   exports) ficam em `data/` ou `reports/research/raw/`, que **não** são versionados; confira o
   `.gitignore`.

---

## 1. Onde estamos (resumo)

* **O modelo pré-jogo não tem vantagem sobre a Polymarket no regime atual** (desde 2026-07-01).
  * Na exploração de E1–E9 (1.920 mapas), duas candidatas passaram no Holm: **H1b**, CLV em T−6h, e
    **H4**, informação de draft não precificada no horn.
  * As duas são fortes até jun/2026 e somem depois: γ do H4 = +0,04 [−0,61; +0,64]; CLV líquido em T−6h
    = +1,3 pp.
  * Detalhes: [`AVALIACAO_EXPLORACAO_E1_E9.md`](AVALIACAO_EXPLORACAO_E1_E9.md), seção 3.
* **Emenda ao pré-registro** (AVALIACAO, seção 5): a confirmação de H1b/H4 passa a ser descritiva. Operar
  exige três coisas: efeito no regime atual, holdout na mesma direção e execução comprovada.
* **Decisão vigente:** não operar. Melhorar a acurácia do modelo pré-jogo deixou de ser prioridade. Os
  ganhos de E5, E8 e E9 são de 0,0003 a 0,002 de log-loss, e a distância para o mercado é de 0,011 a
  0,015.

Reproduzir os números locais (lê só a exploração):

```powershell
.venv\Scripts\python.exe scripts\research_robustness.py
```

Saída: `reports/research/robustness_exploration.json`. As premissas da seção 2 estão na chave
`premises`.

---

## 2. Premissas revisadas

Todas as checagens são **pós-hoc**: orientam o que testar, não confirmam nada.

| # | Premissa que estávamos tomando | O que os dados dizem | Consequência |
|---|---|---|---|
| P1 | `volume_usd` mede a liquidez na hora da entrada | **Falso.** É o volume total do mercado, com in-play, e cresce em jogo com virada. Desde jul/2026, LL do mercado no tercil de maior volume = **0,718**; no de menor, 0,521. | Cortes por volume dentro de um período não valem. Só o corte por data vale. |
| P2 | Operamos como tomador (taker) | Taxa de taker = `0,05·p·(1−p)` por share (`src/betting/engine.py`); maker não paga (`takerOnly`). Em T−6h desde jul/2026: CLV bruto 1,31 pp, taxa média 1,18 pp, sobram **0,12 pp**, antes do spread. | **Taker está morto** em T−6h. Como maker não há taxa e há spread a ganhar, mas há seleção adversa: ser executado quando está errado. |
| P3 | Não temos dados de execução | **Parcial.** O worker do Railway grava `market_snapshots`, mas só o **topo do livro** (melhor bid/ask, sem profundidade). Grava apenas para o próximo mapa de eventos **ao vivo** (`pre_outcome0`), na entrada e em horn/g60/g180/g300 dos trades. Os dados vão de 2026-11-29 em diante. | Responde o spread perto do draft e do horn. **Não** cobre o mercado cedo (T−24h, T−6h) nem a profundidade. Para isso: trades históricos (T21) e logger (T23). |
| P4 | O preço histórico (`/prices-history`) é negociável | Na abertura, o preço está a ≤ 0,5 pp de 0,50 em 39–57% dos mapas G1: é placeholder de livro vazio. | CLV do mercado cedo sem prova de execução não vale (E10). |
| P5 | A vantagem tem que aparecer na média | Um subconjunto basta. "Modelo mais extremo que o mercado, do mesmo lado" (diferença > 0,2 em logit): resultado − preço = **+9,6 pp** [4,1; 15,7] antes de jul/2026 e **+2,4 pp** [−5,0; +10,1] depois (n=125). "Modelo na zebra": +1,3 e +2,0 pp, n.s. | Candidata a regra seletiva, mas pós-hoc e sem poder: precisaria de ~1.700 mapas. Fica como **monitor** (H-SEL). |
| P6 | O modelo é a fonte da vantagem | A vantagem pode vir da forma de operar (maker), de velocidade ou de inconsistências entre mercados. | Frentes E11 e E13, que não dependem de modelo melhor. |
| P7 | Só existe mercado de vencedor do mapa | `_PROP_KEYWORDS` em `src/polymarket/client.py` descarta props (Roshan, kills, torres, duração, first blood, barracks, handicap, over/under). Nunca foram olhados. | E12, começando por um inventário. |
| P8 | O regime atual é permanente | Mercados podem afrouxar: fora de temporada, ligas menores, saída de formadores de mercado. | Monitor de regime (T30), mas só depois da confirmação. |
| P9 | As previsões do backtest não vazam | O modelo usa o lineup real e resultados de jogos que terminaram entre a entrada e o T0. O proxy de vazamento é parcial. | Features **as-of** (T22) antes de qualquer conclusão sobre o mercado cedo. |

**Premissas que se mantiveram** (desde jul/2026):

* Sem viés de time popular: −0,8 pp [−4,5; +2,4]. Popularidade = volume mediano do time em outros
  eventos. Antes de jul/2026 era +2,7 pp: o mercado **subprecificava** o time popular.
* Sem viés favorito-zebra em nenhuma faixa.
* O mercado acompanha cada vez mais o draft: β do movimento do mercado sobre o movimento de draft do
  modelo subiu de 0,08 para 0,20.

---

## 3. As frentes, em uma linha cada

| Frente | Pergunta | Precisa de modelo melhor? | Dados |
|---|---|---|---|
| **E10 — Mercado cedo** | Havia contraparte e CLV executável entre a abertura e T−6h? | Não (usa o atual, as-of) | Trades históricos (T21), features as-of (T22) |
| **E11 — Maker** | Prover liquidez pré-jogo em Dota dá lucro depois da seleção adversa? O modelo ajuda a escolher onde cotar? | Não para H11a; sim, como filtro, em H11b/H11c | Trades históricos (T21), Railway (T25), logger (T23) |
| **E12 — Props** | Existe mercado de props com volume suficiente? O draft prevê duração e kills melhor que o preço? | Sim: um modelo novo de duração/kills | Inventário (T27); depois o banco |
| **E13 — Coerência série × mapa entre mapas** | Depois do mapa 1, o preço da série fica fora do implícito pelos mapas por tempo suficiente para operar? | Não | Histórico de preços de 1 min dos mercados de série e de mapa (T28) |
| H-SEL — regra seletiva | "Modelo mais extremo, mesmo lado" continua positiva? | — | Só monitor, sem decisão |

Fora do escopo agora (registrado, sem task):

* **Referência a casas "sharp":** precisa de um feed de odds; ver custo e termos de uso.
* **Velocidade em anúncios de stand-in:** precisa de uma fonte de notícias com termos que permitam
  automação.
* **In-play:** a API da Steam e o stream têm minutos de atraso.

---

## 4. Pré-registro E10–E13 (2026-12-03, antes de coletar os dados novos)

**Convenções comuns:**

* Corte de regime: **2026-07-01** (`event_start`). Escopo principal: desde o corte, até 2026-12-02 na
  exploração.
* Bootstrap por evento (`cluster_bootstrap`), 2.000 reamostragens; IC95 por percentil.
* **Família primária E10–E13 com Holm:** H10b, H11a, H11b, H11c, H13b.
* H10a e H13a são **portões descritivos**, sem p-valor; se falharem, a hipótese seguinte nem roda.
* H10c é diagnóstico.
* E12 tem pré-registro próprio, escrito depois do inventário e antes de olhar resultados (seção 4.3).
* Fase de confirmação: as mesmas estatísticas, sobre dados com `start_time ≥ 2026-12-03`, quando houver
  ≥ 300 mapas G1 com trades.
* Status **candidata** = p Holm ≤ 0,05 e critério de magnitude atendido, na exploração.

### 4.1 E10 — mercado cedo (já registrado na AVALIACAO, seção 6; repetido aqui com a operacionalização)

| ID | Afirmação | Estatística | Critério |
|---|---|---|---|
| H10a (portão) | Houve contraparte real antes de T−6h | Por mapa G1: volume (USD) de trades em que o taker **comprou** o lado favorecido pelo modelo as-of, a preço ≤ `pr_t0` (desse lado) − 3 pp, entre a criação do mercado e T−6h | ≥ 200 USD em ≥ 30% dos mapas |
| H10b | CLV executável > placebo | Entrada = preço do **primeiro trade** de compra do lado do modelo em [t, t+60 min], com t ∈ {abertura, T−24h, T−6h}; sem trade, sem entrada. CLV_exec = `pr_t0` (lado) − entrada − taxa de taker. Placebo = mesma regra com previsões permutadas (200 permutações). Estatística = média(CLV_exec) − média do placebo | IC95 > 0 **e** média ≥ 1 pp |
| H10c (diagnóstico) | O CLV não vem de vazamento | H10b com `p_model_asof` − H10b com `p_model_predraft` atual | Se H10b só passa com o modelo atual → vazamento; E10 falha |

Regras de entrada iguais às do H1b (`clv_entries`): edge do modelo ≥ 3 pp, preço em [0,15; 0,85] e
modelo favorecendo o lado (p ≥ 0,5). Modelo: `p_model_asof_{open,h24,h6}` (T22).

### 4.2 E11 — provisão de liquidez (maker) pré-jogo

**Dados:**

* Trades históricos de mercados de mapa (G1 a G5) com evento desde 2026-07-01, entre a criação do
  mercado e o horn estimado (`horn_est`). Trades após o horn são in-play e ficam fora.
* Cada trade tem: ts, token, preço, tamanho e **lado do taker**. Confirme na documentação oficial que o
  campo de lado é o do taker; se não for possível identificá-lo, E11 é **inconclusiva** e para aqui.
* O maker é a contraparte.

**Definições:**

* Markout do maker no horizonte h, por share:
  * se o taker comprou o token a p, o maker vendeu, e `m_h = p − preço(t+h)`;
  * se o taker vendeu, `m_h = preço(t+h) − p`.
  * `preço(·)` = `/prices-history`, mesmo token, último ponto ≤ t+h.
* Horizontes: 5 min, 60 min e **horn** (principal); liquidação (0/1) como secundário.
* Ponderação: tamanho em USD de cada trade.

| ID | Afirmação | Estatística | Critério |
|---|---|---|---|
| H11a | Prover liquidez pré-jogo em Dota foi lucrativo, sem modelo | Média ponderada de `m_horn` sobre todos os trades pré-jogo desde o corte | IC95 > 0 **e** média ≥ 0,5 pp |
| H11b | O modelo ajuda a escolher o lado | Classifique cada fill do maker como **concorda** (o maker vendeu um token cujo preço justo < p, ou comprou um cujo preço justo > p) ou **discorda**. Preço justo = blend logit de `p_model_asof` com o preço no instante do trade, com coeficientes de `fit_market_blend` ajustados **só antes do corte** e congelados. Estatística = média(`m_horn` \| concorda) − média(`m_horn` \| discorda) | IC95 > 0 |
| H11c | Estratégia maker simulada dá lucro | Cotar os dois lados a preço justo ± δ, com **δ = 2 pp** (principal; 1 e 3 pp secundários), de T−6h até horn − 2 min. Fill **conservador**: só quando um trade histórico negocia **além** do nosso preço (venda nossa a q exige trade de compra a > q), com tamanho = min(trade, 50 USD). Uma posição por mapa e lado; liquida no resultado; taxa 0; rebate só se a documentação confirmar. Estatística = ROI médio por mapa | IC95 > 0 **e** ROI ≥ +2% |

**Critério de parada:**

* H11a e H11b falham → arquivar a linha maker.
* H11a passa e H11b falha → "mercado paga liquidez, mas o modelo não ajuda". Uma estratégia sem modelo
  fica possível; registre e decida com o dono do projeto.
* H11c passa → paper maker ao vivo com o logger (T23) por **≥ 8 semanas**, com fills simulados pelo livro
  real, antes de qualquer dinheiro.

**Limites conhecidos:**

* A posição na fila é desconhecida; o fill conservador subestima a frequência e superestima a seleção
  adversa.
* Sem profundidade histórica, não se mede quanto o mercado aguenta. Isso fica para T23.

### 4.3 E12 — props (em duas etapas)

**Etapa A — inventário, só descritivo (T27).** Nenhum resultado de jogo é olhado. Para cada mercado de
Dota classificado como `other` desde 2026-07-01, registre:

* tipo (palavra-chave), linha (por exemplo, 49,5 kills) e mapa;
* criação, fechamento e fonte de resolução;
* `volume_usd`, `liquidity_usd`, taxa e rebate;
* se há `/prices-history`, e o número de trades antes do horn (via T21).

**Portão para a Etapa B:** algum tipo de prop com **≥ 30 mercados/mês** desde o corte, histórico de preço
em ≥ 80% deles e mediana de **≥ 10 trades antes do horn** por mercado.

**Etapa B — só se o portão passar.** Antes de olhar resultados, escreva e commite um pré-registro com
este formato:

| ID | Afirmação | Estatística | Critério |
|---|---|---|---|
| H12 | O modelo de prop prevê melhor que o preço no horn | ΔLL = LL(modelo) − LL(preço no horn), por mercado do tipo escolhido | IC95 < 0 |
| H12b | O blend modelo + preço melhora fora da amostra | Ganho OOS do blend (como `fit_market_blend`) | IC95 > 0 |

Modelo: walk-forward mensal, como E5, prevendo P(over da linha) a partir do draft, dos times e do patch.

**Dados disponíveis no banco:** o banco tem `duration` em `matches`, mas **não** tem kills, first blood,
Roshan nem torres. Duração dá para fazer já. Kills exigem ingerir `radiant_score` e `dire_score` da
OpenDota (`/matches/{id}`), o que é uma task própria a dimensionar depois do inventário.

### 4.4 E13 — coerência série × mapa entre mapas

**Escopo:**

* BO3 com mercado de série e de mapas, eventos desde o corte.
* Janela: do fim do mapa 1 (`decided_ts` do mapa 1) até o horn estimado do mapa 2.
* Série em 1-0 para o time A.
* Preços de 1 min (`/prices-history`, fidelity 1) da série (S) e do mapa 2 (p2).

**Faixa implícita, sem modelo:**

* `S_impl(p3) = p2 + (1 − p2)·p3`, com p3 ∈ [p2 − 0,10; p2 + 0,10] ∩ [0,02; 0,98].
* Se o mercado do mapa 3 já existir com histórico, use o preço dele ± 0,05.
* Desvio D = distância de S até a faixa (0 dentro dela, com sinal fora).
* Custo de ida = taxa de taker nas duas pernas + 2 pp.

| ID | Afirmação | Estatística | Critério |
|---|---|---|---|
| H13a (portão) | Desvios operáveis acontecem | Fração de BO3 em 1-0 com \|D\| > custo por ≥ 2 minutos seguidos | ≥ 20% |
| H13b | Os desvios convergem | Para cada primeiro episódio de \|D\| > custo, a convergência em 10 min é a fração de D que some: (D_t − D_{t+10}) / D_t, limitada a [−1; 1]. Estatística = média por episódio | IC95 > 0 **e** média ≥ 0,5 |

**Limites:**

* Preço de 1 min não é executável e não diz qual perna se moveu.
* A captura simultânea dos dois livros fica com T23.

### 4.5 H-SEL — regra seletiva (monitor, não decide nada)

* Regra: logit do modelo e do mercado do mesmo lado, e |logit modelo| > |logit mercado| + 0,2.
* Estatística: resultado − preço, do lado do modelo.
* Uso: calcular **só na fase de confirmação**, junto com H1b/H4, e registrar.
* Poder: com o efeito do regime atual (+2,4 pp) seriam precisos ~1.700 mapas para 80% de poder. Um
  resultado positivo isolado não habilita operação.

---

## 5. Tasks

Formato: o quê → onde roda → saídas → pronto quando.

### T29 — Confirmar taxas, rebates e recompensas de liquidez (30 min, primeiro de tudo)

* **O quê:**
  * ler a documentação oficial da Polymarket (docs.polymarket.com) sobre taxas de esportes, rebate de
    maker e programa de recompensas de liquidez;
  * puxar da Gamma, para todos os mercados de Dota desde 2026-07-01, a distribuição de
    `feeSchedule.rate`, `takerOnly`, `rebateRate` e dos campos de recompensa, se existirem (por exemplo,
    `clobRewards`, `rewardsMinSize`, `rewardsMaxSpread`; confirme os nomes reais no payload).
* **Saída:** `reports/research/fees_rewards.json` e um parágrafo na seção 7 deste documento, com URL e
  data de acesso.
* **Pronto quando:** sabemos a taxa real de taker e de maker em Dota, se há rebate, e se mercados de Dota
  entram em recompensas de liquidez.

### T25 — Export do Railway e custo de execução perto do horn

* **O quê:**
  * export **somente leitura** do Postgres do Railway: `paper_trades` **sem** as colunas
    `*_account_ids_json`, `market_snapshots` e `watcher_heartbeats`;
  * calcular, por label (`pre_outcome0`, `entry`, `horn`, `g60`, `g180`, `g300`): spread
    (`ask − bid`) de cada lado, meio spread e soma do livro (`rad_best_ask + dire_best_ask − 1`);
  * comparar com a taxa de taker e com os edges de H1b/H4.
* **Saída:** dados brutos em `data/railway_export/` (não versionado) e
  `reports/research/railway_execution.json` (agregado).
* **Pronto quando:** temos a distribuição de "meio spread + taxa" perto do draft e do horn. A emenda exige
  que esse custo seja < 0,5 pp para reabrir H1b.

### T21 — Coletor de trades históricos (ampliado)

* **O quê:**
  * para **todos** os mercados de Dota desde 2026-07-01 (mapa, série **e** props), coletar os trades
    públicos: ts, token/outcome, preço, tamanho e lado do taker;
  * confirmar o endpoint e os limites na documentação oficial antes de começar;
  * guardar também os metadados do mercado: criação, `acceptingOrders`, fechamento e taxa.
* **Saída:** `data/research/trades/*.parquet` (não versionado) e
  `reports/research/trades_coverage.json`, com nº de mercados, trades por mercado e cobertura por mês.
* **Pronto quando:** ≥ 90% dos mapas de `market_model_pairs.csv` desde o corte têm trades, ou a lacuna está
  explicada.

### T22 — Features as-of a entrada

* **O quê:** `p_model_asof_{open,h24,h6}`.
  * Glicko e features de jogador recalculados **só** com partidas terminadas antes do instante de entrada.
  * Lineup = última escalação conhecida do time antes da entrada.
  * Mesmo walk-forward OOS do backtest.
* **Saída:** colunas novas em `reports/market_model_pairs.csv` e um teste sintético mostrando que um jogo
  terminado depois da entrada não muda a previsão.
* **Pronto quando:** o teste passa e as colunas existem para ≥ 95% dos mapas G1.

### T24 — Registro e orquestração E10–E13 (local, sem rede)

* **O quê:**
  * transcrever a seção 4 para `src/research/preregistration.py`, como família separada de E1–E9 com Holm
    próprio;
  * criar `src/research/early_market.py` (E10), `maker.py` (E11) e `series_between_maps.py` (E13);
  * integrar ao `scripts/run_research.py` com `--family e10_e13`;
  * escrever testes sintéticos em que o efeito existe e em que não existe.
* **Pronto quando:** `pytest` passa (hoje são **131** testes) e o smoke test sintético gera o resumo da
  família nova.

### T26 — Rodar E10 e E11 na exploração

* **Depende de:** T21, T22, T24 e T29 (a taxa real entra no CLV e no ROI).
* **Saída:** `reports/research/research_e10_e13_exploration.json` e `RESUMO_e10_e13_exploration.md`.

### T27 — Inventário de props (E12, etapa A)

* **Depende de:** T21 (contagem de trades).
* **Saída:** `reports/research/props_inventory.json` e uma tabela por tipo × mês.
* **Pronto quando:** o portão da seção 4.3 está avaliado. Se passar, escreva o pré-registro da etapa B e
  commite-o **antes** de qualquer análise de resultado.

### T28 — Histórico entre mapas e E13

* **O quê:** estender `scripts/backtest_polymarket_history.py` para baixar histórico de 1 min da série e
  dos mapas 2/3 na janela entre o fim do mapa 1 e o horn do mapa 2; depois rodar E13 via T24.
* **Saída:** `reports/series_between_maps.csv` e a entrada E13 no resumo de T26.

### T23 — Logger de livro ao vivo (Railway), ampliado

* **Requisito:** OK explícito do dono do projeto para o deploy.
* **O quê:** worker só de leitura que grava, para todos os mercados de Dota abertos (mapa, série e props):
  * best bid/ask e **profundidade até 5 pp** dos dois tokens;
  * a cada 15 min desde a criação do mercado;
  * a cada 30 s com o evento ao vivo, entre o fim de um mapa e o horn do próximo;
  * mais `p_model_asof`, quando T22 existir.
* **Pronto quando:** o volume em disco está dimensionado e há 7 dias de dados sem lacuna nos heartbeats.
* **Uso:** confirmação de E10, E11 e E13, e o paper maker.

### T30 — Monitor de regime (só depois da confirmação)

* **O quê:** γ do H4 e CLV líquido em T−6h em janelas móveis de 90 dias, com alerta se o IC95 de qualquer
  um excluir 0.
* **Quando:** só depois de o `RESUMO_confirmation.md` estar commitado, para não espiar o holdout.

---

## 6. Ordem de execução e decisões

1. **T29** (taxas) e **T25** (Railway). São baratas e calibram o resto. Se meio spread + taxa perto do
   horn ficar ≥ 1,5 pp, registre que H1b/H4 estão mortas também por custo.
2. **T24.** Registre as hipóteses no código antes de coletar.
3. **T21**, depois **T27**, que reaproveita a mesma coleta, e **T22** em paralelo.
4. **T26**, **T28** e o portão de E12.
5. Decisão com o dono do projeto:
   * se nenhuma hipótese da família ficar candidata e os portões falharem, **arquive a linha de trading
     pré-jogo na Polymarket** (consenso 6 da AVALIACAO);
   * se alguma ficar candidata, faça **T23** (deploy com OK) e confirme no holdout.
6. Fase de confirmação de E1–E9 (H1b/H4, descritiva) quando houver ≥ 300 mapas no holdout. Inclua H-SEL.
   Depois, T30.

## 7. O que devolver

* Commit com:
  * `src/research/*` novos e os testes;
  * os relatórios **agregados** de T25, T21 (cobertura), T27, T29 e T26;
  * este documento com a seção 7 preenchida.
* Na mensagem final: a tabela da família E10–E13 (estimativa, IC95, p Holm, status), o resultado dos
  portões (H10a, H13a, E12) e qualquer desvio do pré-registro, com o motivo.
* **Nunca:** dados brutos com `account_id`, credenciais ou ordens reais.

### Resultados de T29 (preenchido em 2026-12-05)

| Item | Valor | Fonte (URL, data) |
|---|---|---|
| Taxa de taker em mercados de Dota | `fee = C × feeRate × p × (1 − p)`, com `feeRate = 0,05` (`sports_fees_v3`, 92,1% dos 30.263 mercados desde 2026-07-01; `0,03` em 7,9% antigos `sports_fees_v2`), `takerOnly = true` em 100% | https://docs.polymarket.com/trading/fees (2026-12-05) e Gamma API (`reports/research/fees_rewards.json`) |
| Taxa de maker / rebate | Taxa de maker = `0%`. Rebate = `0%` para contas com `< $200.000` de volume ponderado de maker em 30 dias (`Tier None`); tiers pagam 3% ($200k–$1M), 7% ($1M–$4M), 10% ($4M–$10M) e 15% (≥ $10M; campo `rebateRate=0.15` na Gamma reflete o teto) | https://docs.polymarket.com/programs/maker-rebates (2026-12-05) e Gamma API |
| Recompensas de liquidez em Dota | Pagamento mínimo de `$1`/dia; na Gamma apenas 717/30.263 mercados (2,4%) e 16/2.650 `map_winner` (0,6%) tiveram `clobRewards` não vazio (`rewardsMinSize=50` e `rewardsMaxSpread=4.5` aparecem como padrão estático) | https://docs.polymarket.com/programs/liquidity-rewards (2026-12-05) e Gamma API |

**Nota T25 (Railway, `reports/research/railway_execution.json`):** em 577 snapshots (`pre_outcome0`, `entry`, `horn`, `g60`, `g180`, `g300`), o custo de entrada como taker (`meio spread + taxa de taker`) perto do draft (`pre_outcome0`) e do `horn` tem mediana de **1,74 pp** e **1,67 pp** (média **3,10 pp** e **2,98 pp**). Como supera **1,5 pp** (e a meta de `< 0,5 pp`), confirma-se que **H1b/H4 também estão mortas por custo de execução como taker**.

**Nota T21/E11 (semântica de lado em `/v2/trades`):** `https://docs.polymarket.com/api-reference/feeds/list-trades` (acesso em 2026-12-05) confirma que com `taker_only=true` (padrão) cada fill é retornado uma única vez do **lado do taker** (`BUY` ou `SELL`).
