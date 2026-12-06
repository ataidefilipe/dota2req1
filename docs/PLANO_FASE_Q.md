# Plano: prever a vitória com o que se sabe antes do horn (fase Q)

Data: 2026-12-05 · Base: commit `97daa81` e a avaliação da fase P ([`AVALIACAO_FASE_P.md`](AVALIACAO_FASE_P.md))

**Para quem é:** o dono do projeto e o agente que roda na máquina com o banco de partidas e com rede.
Este documento é autocontido e **pré-registra** a fase: as variantes, as janelas, a regra de decisão e a
meta estão fixadas antes de qualquer número.

---

## 0. Objetivo e mudança de foco

* **O mercado não é alvo nem referência.** O recorte Polymarket sai e entra o recorte **tier 1 × tier 1**
  (os dois times entre os 30 melhores por rating no momento da partida).
* **Objetivo:** um modelo melhor de P(vitória do Radiant | tudo o que se sabe antes do horn).
* **O que se sabe antes do horn:**
  * o histórico de todas as partidas já terminadas **e disponíveis** (ver a regra de latência, §3);
  * os 10 jogadores do lobby (contas), os times, a liga, a série e o placar dela;
  * os picks e bans. A ordem do draft só existe offline (P1) e não entra.
* **Nunca entra:** nada da própria partida além dos picks e bans. A posição (`lane_role`), o ouro e os kills
  da partida prevista só existem depois dela. A posição antes do horn é **inferida** do histórico.

## 1. Por que esta fase

* Escada atual (desenvolvimento): cara ou coroa 0,693 → força dos times 0,652 → + série 0,648 → + draft 0,643.
  A força dos times vale **0,041**, e o draft 0,005.
* A fase P mostrou que mexer na forma de representar os **heróis** não acrescenta nada. O sinal útil do draft
  é a familiaridade, um dado **sobre os jogadores**.
* De cada partida, o modelo usa **1 bit** (quem venceu). A ingestão (`src/opendota/explorer_ingest.py`) puxa
  dos jogadores só conta, herói, slot e `leaver_status`. As tabelas do Explorer têm, entre outros, ouro e XP
  por minuto, kills/mortes/assistências, GPM, `lane_role`, vantagem de ouro e XP do time e o cluster do
  servidor.
* **Hipótese central:** métricas de desempenho (margem de ouro, rotas, posição, rendimento no herói) medem
  força de time e de jogador com menos ruído que o resultado, como o xG no futebol.

## 2. Discussão entre os especialistas (resumo)

**Dota:**
* Um analista avalia um time por quem ganhou as rotas, se a vitória foi um massacre ou uma virada, e quem rendeu
  com qual herói em qual posição.
* No pro, os elencos mudam o tempo todo (stand-ins, trocas, jogador fora da posição de costume). Cinco
  jogadores que jogam juntos há meses não equivalem aos mesmos cinco nomes em outro elenco.
* Com as posições, o draft vira duelos concretos:
  * na safe lane, o 1 e o 5 contra o 3 e o 4;
  * no mid, um contra o outro;
  * conflitos de função;
  * meta de cada herói por posição.
* Na série, o jogo 2 tem outra dinâmica: os heróis do jogo 1 viram ban (isso explica a inversão do `ban_denial`
  na fase P), e uma derrota esmagadora pesa mais que uma apertada.
* O 7.41 durou 8 meses com patches de letra. A meta de março não vale o mesmo em outubro.

**ML:**
* Rating com margem: atualizar a força com a vantagem de ouro, não só com 0/1.
* Rating por jogador, agregado pelos 10 do lobby.
* Rotas com alvo contínuo (ouro aos 10 min): muito menos ruidoso que a vitória.
* Estrutura em duas etapas: a força como offset e o draft explicando só o resíduo, com peso que varia por tier.
* **Dois riscos:**
  1. **Vazamento:** nada da própria partida pode entrar.
  2. **Latência:** as estatísticas detalhadas dependem do parse do replay. O backtest precisa usar só partidas
     já disponíveis no momento da previsão; senão, o resultado sai otimista.

## 3. Protocolo (fixado antes dos experimentos)

* **Dados:** partidas `pro` + `community` (`load_pro_matches(..., with_details=True)`), walk-forward mensal.
  Só partidas `pro` são avaliadas (como na fase P).
* **Desenvolvimento:** dobras com mês de teste até **2026-12-02**, ou seja, todo o histórico antes de 2026-12-03.
  O teste final da fase P (set–dez/2026) já foi usado e a fase P está encerrada, então ele passa a fazer parte
  do desenvolvimento. Toda escolha de feature, hiperparâmetro e modelo é feita aqui.
* **Teste final congelado:** partidas de **2026-12-03 a 2027-02-28** (o antigo holdout de mercado), avaliadas
  **uma única vez** com a configuração final. O script se recusa a rodar antes de os dados cobrirem a janela.
* **Regra de latência:**
  * Estatísticas que dependem do parse (margem, rotas, posições, domínio do herói, região) de uma partida só
    passam a valer **`detail_lag_hours` depois do fim dela**.
  * Valor pré-registrado: o **p90 da latência de parse medida em Q0**, arredondado para cima em horas.
  * Enquanto Q0 não rodar, vale 6 h. O valor usado vai para o relatório de cada experimento.
  * Resultados e contas continuam valendo imediatamente, como hoje.
* **Métricas:** log-loss (principal); AUC, Brier, ECE (secundárias).
* **Cortes:**
  * global;
  * tier (`premium`, `professional`);
  * **tier 1 × tier 1** (os dois times no top 30 de um Elo de vitórias calculado só com o passado);
  * jogo da série (1, 2, 3+);
  * idade do patch (0–14, 15–45 e > 45 dias);
  * **com stand-in** (algum jogador com menos de 3 partidas pelo time, num time com 10 ou mais partidas);
  * **com parse** (a partida tem estatísticas detalhadas).
* **Comparação:** ΔLL partida a partida contra a referência, bootstrap por série (2.000 reamostragens).
* **Regra de manter** (no desenvolvimento, igual à da fase P):
  1. ΔLL global ≤ −0,001 com IC95 < 0;
  2. ECE não piora mais que 0,002;
  3. o tier premium não piora mais que 0,003.
* **Limite de variantes:** no máximo **6 por experimento**, todas reportadas.
* **Meta da fase:** no teste final, **ΔLL(candidata − linha de base) ≤ −0,005**. É "confirmada" se, além
  disso, o IC95 ficar < 0. Com ~1.500 partidas, é mais ou menos o menor efeito detectável.
* **Para produção:** só retreinar o `pro_model` se a meta for atingida, e com o OK do dono do projeto. As
  features novas também precisam ter o estado serializado e um caminho ao vivo antes do deploy (§7).

## 4. Experimentos

Linha de base em todos: o `pro_lr_full` atual (`baseline`). As features novas entram **somadas** às atuais
(`features: all`), salvo indicação.

| ID | Pergunta | Variantes (≤ 6) |
|---|---|---|
| **Q1 — Referência** | A escada no desenvolvimento estendido (até 2026-12-02) | `glicko_only`, `predraft`, `predraft_heroes`, `dense` |
| **Q2 — Rating de time com margem** | A margem mede a força melhor que a vitória? | Elo de time com placar contínuo: `win` (controle, mesmo mecanismo só com 0/1), `gold10`, `gold20`, `gold_end`, `kills`, `mix20` (meio vitória, meio ouro aos 20) |
| **Q3 — Jogadores e elenco** | O rating por jogador e a continuidade do elenco ajudam? | `player_win`, `player_gold20`, `player_mix20`, `roster` (partidas juntos do grupo de 4 + stand-ins), `player_mix20_roster`, `team_player_mix20_roster` |
| **Q4 — Posições e rotas** | Posição inferida e duelos de rota explicam o draft? | `positions` (meta herói × posição, fora da posição, conflito de função), `lanes` (força de rota dos jogadores e dos heróis + confronto no mid), `lanes_players`, `lanes_heroes`, `positions_lanes` |
| **Q5 — Domínio do herói** | Rendimento no herói vale mais que contagem? | `mastery_k3`, `mastery_k10`, `mastery_k30`, `mastery_no_comfort` (domínio no lugar da familiaridade) |
| **Q6 — Série e contexto** | Margem do mapa anterior, descanso, cansaço e região | `series_ctx`, `rest_fatigue`, `region`, `context_all` |
| **Q7 — Meta dentro do patch** | Meta recente vale mais que a do patch inteiro? | `window30`, `window60`, `hl30`, `hl60`, `letters` (exige `data/constants/patch_letters.json`) |
| **Q8 — Estrutura** | Duas etapas: força como offset, draft no resíduo | `two_stage`, `two_stage_tier` (peso do draft por tier), `two_stage_even` (peso do draft por equilíbrio do confronto), `two_stage_no_crossfit` |

**Definições:**

* **Elo com margem (Q2/Q3):** placar s ∈ (0, 1) do Radiant, de uma destas fontes:
  * `win`: 1/0;
  * `gold10`: σ(vantagem aos 10 min / 2.000);
  * `gold20`: σ(vantagem aos 20 / 4.000);
  * `gold_end`: σ(vantagem no fim / 8.000);
  * `kills`: σ(diferença de kills / 10);
  * `mix20`: 0,5·vitória + 0,5·σ(ouro aos 20 / 4.000).

  Atualização r ← r ± K·(s − σ(r_R − r_D)), com K = 0,08. Sem parse, a partida atualiza com a vitória.
  No rating de jogador, o time vale a média dos 5 jogadores, e todos recebem a mesma atualização.
* **Posição de uma partida passada** (heurística):
  1. Os 3 de maior GPM são núcleos. Entre eles, `lane_role` 2 é o 2, `lane_role` 1 é o 1 e o restante é o 3.
  2. Entre os suportes, o de `lane_role` 1 é o 5 e o outro é o 4.
  3. Empates e faltas se resolvem pelo GPM.
* **Posição antes do horn:** a permutação dos 5 jogadores que maximiza log P(posição | jogador) + log
  P(posição | herói), com contagens do passado e suavização de Laplace.
* **Rotas (Q4):**
  * O resultado de uma rota é a soma do ouro aos 10 min de cada lado, menos a média daquele tipo de rota.
  * Os tipos são safe do Radiant (1+5 contra 3+4), mid (2 contra 2) e off do Radiant (3+4 contra 1+5).
  * Uma regressão online conjunta aprende a força de rota de cada jogador e de cada herói × posição.
  * O confronto no mid é uma tabela de pares com encolhimento sobre o resíduo.
* **Domínio do herói (Q5):** rendimento de uma partida = média do GPM e do KDA padronizados contra a média do
  herói até ali. Domínio = soma / (n + k), por jogador × herói, para o par jogador–herói da própria partida.
* **Contexto (Q6):**
  * margem final do mapa anterior da série (vantagem de ouro no fim; sem ela, diferença de kills). Entra
    **sem** a latência de parse: ao vivo, o placar final da Steam já dá kills e patrimônio de cada jogador
    quando o mapa acaba;
  * vitória esmagadora no mapa anterior (< 28 min);
  * heróis repetidos do mapa anterior;
  * log dos dias desde o último mapa do time;
  * mapas jogados nas últimas 12 h;
  * Elo de região, que só se move em confrontos entre regiões diferentes. A região de um time é a mais
    frequente entre os clusters das partidas dele, e exige `data/constants/cluster.json`.
* **Duas etapas (Q8):**
  * A etapa 1 é uma LR só com as features pré-draft.
  * A etapa 2 é uma LR com offset (o logit da etapa 1, em validação cruzada de 3 dobras no treino) sobre as
    features de draft e os heróis.
  * `tier`/`even`: uma terceira etapa aprende o peso do logit do draft por tier, ou por faixa de |logit da
    força|.

## 5. Tasks para o agente de execução

| Task | O quê | Comando | Saída |
|---|---|---|---|
| **Q0a** | Esquema do Explorer, cobertura do parse no pro, volume por tier e mês, latência de parse, constantes de cluster e região | `python scripts/check_q0_data.py --lag-sample 80` | `reports/q/q0_data.json`, `reports/q/q0_schema.json`, `data/constants/cluster.json`, `data/constants/region.json` |
| **Q0b** | Ingestão detalhada (só depois do alinhamento com a SegInfo, §6) | `python -m src.opendota.detail_ingest --since 2024-01-01 --until 2026-12-03 --window-days 3` | tabelas `match_detail` e `player_match_stats` |
| **Q0c** | Se Q0a mostrar ligas fora de `premium`/`professional`/`amateur`, decidir com o dono do projeto se entram | — | nota neste documento |
| **Q1–Q8** | Experimentos no desenvolvimento | `python scripts/run_q_experiments.py --exp Q1 Q2 ... --detail-lag-hours <p90 de Q0> --cache-dir data/research/q_cache` | `reports/q/<exp>_dev.json`, `reports/q/RESUMO_q.md` |
| **Final** | Configuração escolhida pela regra de manter em `reports/q/final_config.json`; rodar **uma vez**, depois de 2027-02-28 | `python scripts/run_q_experiments.py --final --config reports/q/final_config.json --detail-lag-hours <mesmo valor>` | `reports/q/final_q_final.json`, `reports/q/FINAL_LOCK.json` |

**Ordem:** Q0a → Q0b → Q1 → Q2 e Q3 → Q4 e Q5 → Q6 e Q7 → Q8 → final.

**Teste de fumaça sem banco:** `python scripts/run_q_experiments.py --synthetic --exp all`. Grava em
`reports/q/synthetic/`; esses números não dizem nada sobre o Dota real.

**Formato do `final_config.json`:** igual ao da fase P. Por exemplo:
`{"baseline": "baseline", "candidate": "Q3:player_mix20_roster"}`, ou um dicionário com `builder.horn_options`
e `model` para combinar opções de experimentos diferentes.

### 5.1 Código (pronto em 2026-12-05, testado só com dados sintéticos)

O código foi escrito numa máquina **sem** banco e sem rede. Nada foi rodado contra a OpenDota nem contra o
SQLite real, então o primeiro passo na outra máquina é Q0a.

| Peça | Arquivo |
|---|---|
| Q0a: esquema, cobertura, volume, latência e constantes | `scripts/check_q0_data.py` |
| Q0b: ingestão detalhada pelo Explorer (consulta montada a partir de `q0_schema.json`; sem o arquivo, usa todas as colunas e repete sem arrays se o Explorer recusar) | `src/opendota/detail_ingest.py` |
| Tabelas `match_detail` e `player_match_stats` (criadas por `init_db`) e gravação | `src/db/schema.py`, `src/db/repo.py` |
| Carga com detalhes (`load_pro_matches(..., with_details=True)`) | `src/features/pro_dataset.py` |
| Features Q2–Q7 (`HornOptions`, `HornState`, fila de latência de parse) | `src/features/horn_features.py`, ligado em `src/features/pro_features.py` |
| Q8: LR com offset e modelo em duas etapas | `src/model/offset_lr.py` |
| Registro dos experimentos, cortes, cache, teste final e resumo | `src/model/q_experiments.py` |
| Runner | `scripts/run_q_experiments.py` |
| Testes (sem rede e sem banco) | `tests/test_phase_q.py` |

* **Opções padrão não mudam nada:** sem `horn_options`, as features e o `pro_state.json` de produção ficam
  idênticos aos de antes. Os testes conferem isso.
* **Variantes puladas:** o runner pula, e registra o motivo no resumo, as variantes que precisam de estatísticas
  (cobertura de parse zero) ou de arquivos que faltam. `region` e `context_all` precisam de
  `data/constants/cluster.json`, gravado por Q0a. `letters` precisa de `data/constants/patch_letters.json`
  (`[{"name": "7.40b", "date": "2026-01-15"}, ...]`, datas em UTC), que hoje não existe e tem de ser montado à mão a partir das notas de patch.
* **Cache:** `--cache-dir` guarda as features por variante. A impressão digital inclui o número de partidas
  com detalhe, então rodar Q0b de novo invalida o cache.
* **Antes de rodar:** `python -m pytest tests/test_phase_q.py tests/test_draft.py -q`.

## 6. Regras

1. **Teste final congelado** (2026-12-03 a 2027-02-28): não olhar antes da hora. No desenvolvimento, o runner
   descarta toda partida a partir de 2026-12-03.
2. **No máximo 6 variantes por experimento**, todas reportadas.
3. **Somente o passado**, respeitando a latência de parse (§3).
4. **LGPD:**
   * Q0b grava estatísticas por `account_id` (dado pessoal pseudonimizado) em escala bem maior que hoje.
   * **Alinhar com a Segurança da Informação antes de rodar Q0b.**
   * Os relatórios saem agregados, e nenhuma conta aparece em `reports/`.
   * Caso o seu projeto envolva dados pessoais ou dados pessoais sensíveis, comunique ao time de Segurança da
     Informação através do e-mail seginfo@gcb.com.br.
5. **APIs:** respeitar os limites da OpenDota. As consultas do Explorer vão em janelas pequenas. Chaves ficam
   fora do repositório.
6. **Commits:** código, testes e relatórios agregados. Dados brutos em `data/research/` (não versionado).

## 7. Para produção (só se a meta for atingida)

* Serializar o estado das features novas (`HornState`) em `pro_state.json`.
* Alimentar o worker com o que existe ao vivo:
  * contas e heróis por jogador (a Steam informa);
  * o histórico detalhado (ingestão contínua, com a mesma latência);
  * a margem do mapa anterior, via placar final ao vivo da Steam, se a latência de parse for maior que o
    intervalo entre mapas.

## 8. O que devolver

* `reports/q/q0_data.json` e uma nota com o p90 da latência e a cobertura do parse.
* Para cada experimento: variantes, ΔLL com IC95 por corte e a decisão.
* A configuração final e o resultado único do teste final contra a meta de −0,005.
* Qualquer desvio deste protocolo, com o motivo.
