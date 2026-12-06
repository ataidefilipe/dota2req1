# Plano: prever o resultado da partida a partir do draft (fase P)

Data: 2026-12-05 · Base: commit `632dcf9` (resultados de E10–E13)

**Para quem é:** o dono do projeto e o agente que roda na máquina com o banco de partidas e com rede.
Este documento é autocontido.

> **Resultado (2026-12-05, commit `97daa81`):** a meta não foi atingida. Nenhuma variante passou na regra de
> manter, e o ganho do draft no teste final foi de 0,0072 contra 0,008. O `pro_model` não será retreinado.
> Avaliação e próximos passos: [`AVALIACAO_FASE_P.md`](AVALIACAO_FASE_P.md).

---

## 0. Decisão e mudança de foco

* **A linha "bater a Polymarket" está arquivada.**
  * Na exploração de E10–E13, todos os portões falharam: mercado cedo sem contraparte, props negociadas
    durante o jogo, série × mapa já coerentes.
  * A estratégia maker simulada (H11c) deu ROI de −6%.
  * O custo de taker perto do horn é de 1,7 pp.
  * H11a/H11b têm um bug conhecido: `maker.py` usa `p_horn`, orientado ao time A, como se fosse o preço
    do Radiant. Não será corrigido, por decisão do dono do projeto, porque não muda a decisão.
* **Novo objetivo:** melhorar a **previsão do vencedor da partida**, com foco no que o **draft** acrescenta
  à força dos times.
* **O mercado vira só referência.** O subconjunto de mapas da Polymarket continua como um dos cortes de
  avaliação, mas deixa de ser o alvo.

---

## 1. Ponto de partida (números que já temos)

### 1.1 Escada de modelos no walk-forward global

Fonte: `reports/walk_forward_e8.json`; 55,6 mil partidas, 49.348 avaliadas fora da amostra.

| Modelo | O que usa | Log-loss | AUC |
|---|---|---|---|
| `glicko_only` | força de time e de roster | 0,6507 | 0,656 |
| `pro_lr_predraft` | + contexto de série (o que se sabe antes do draft) | 0,6474 | 0,663 |
| `pro_lr_dense` | + familiaridade jogador × herói e meta dos heróis no patch | 0,6429 | 0,672 |
| `pro_lr_full` | + identidade dos heróis (one-hot ±1) | 0,6424 | 0,672 |

* **O draft vale hoje ~0,005 de log-loss.** É a soma de familiaridade, meta e heróis, contra 0,6474 do
  pré-draft. Cerca de **90% disso vem da familiaridade e da meta**; a identidade dos heróis acrescenta
  0,0005.
* Pares de heróis (E9) não acrescentaram nada: −0,0003.
* No **tier premium** (n=410, ruidoso), o draft **piora**: 0,6564 no pré-draft contra 0,6601 no completo.
* No **subconjunto da Polymarket** (n=4.416), o draft ajuda 0,0022: 0,6611 → 0,6589.

### 1.2 O peso do draft está certo?

Diagnóstico local sobre os 1.920 mapas da Polymarket: `y ~ logit(p_predraft) + Δdraft`, onde
Δdraft = logit `p_model` − logit `p_model_predraft`.

| Recorte | n | LL pré-draft | LL completo | Coeficiente de Δdraft |
|---|---|---|---|---|
| Todos | 1.920 | 0,6512 | 0,6468 | **0,85** [0,42; 1,24] |
| Times parelhos (\|p − 0,5\| < 0,1) | 916 | 0,6892 | 0,6863 | 0,72 |
| Favorito claro | 1.004 | 0,6165 | 0,6108 | 0,98 |

* Um coeficiente perto de 1 indica que o modelo **não está subestimando nem exagerando** o draft. Para
  ganhar mais, é preciso **representar melhor** o draft, não mudar o peso.
* O efeito mediano do draft na previsão é de 3,5 pp.

### 1.3 O modelo legado de pubs

`draft_win_lr` + rede neural foram treinados em ~9 mil partidas: 64% ranked All Pick, MMR médio ~4.165,
10 dias de um patch (`reports/metrics.json`, `reports/dataset_stats.json`).

* No teste, AUC de **0,52** e log-loss de 0,6945, praticamente cara ou coroa.
* No teste fora do tempo em partidas pro, o draft piorou o Elo puro.
* A conclusão "pubs não ajudam" está **confundida pelo tamanho da amostra e pelo nível de MMR**. 9 mil
  partidas para ~125 heróis e suas interações é pouco, e 4 mil MMR é outro jogo.

### 1.4 O que o modelo pro usa e o que não usa

| Usa | Não usa |
|---|---|
| Glicko de time e de roster, com prior por tier | Posição/função de cada jogador (pos 1–5) |
| Familiaridade jogador × herói (contagem de todos os tempos, sem decaimento e sem patch) | Duelos de rota; sinergia e counter com força compartilhada |
| Meta pro do patch (win rate e contestação do herói, recomeçando em 50% a cada patch) | Composição: iniciação, saves, dispel, BKB-pierce, push, curva de força |
| Placar e vencedor anterior da série | Bans como informação direta (só entram na taxa de contestação) |
| One-hot de heróis com regularização forte (`c_hero = 0,003`) | Ordem do draft (desligada: os provedores ao vivo não informavam); lado por patch; facetas |

---

## 2. Discussão entre os especialistas

**Dados:** Antes de propor qualquer coisa, deixo registrado o tamanho do jogo.
* Força dos times leva o log-loss de 0,693 (cara ou coroa) a 0,647. O draft inteiro leva de 0,647 a
  0,642.
* Dentro do draft, quase tudo é **familiaridade**: um dado sobre os jogadores, não sobre os heróis em si.
  A identidade dos heróis, com tudo que a gente imagina de sinergia e counter, vale 0,0005.
* Ou o draft importa pouco no pro, ou a nossa representação é fraca. O coeficiente de 0,85 diz que o que
  temos está bem calibrado. Então a pergunta certa é: **que informação de draft ainda não está no modelo?**

**Dota:** As duas coisas são verdade, e a segunda é a mais importante.
* No pro, os dois times draftam bem. O draft raramente decide sozinho, e é por isso que o efeito médio é
  pequeno.
* Mas o nosso modelo enxerga o draft como "10 heróis soltos, mais o win rate deles". Um jogador de Dota
  enxerga outra coisa:
  1. **Posição.** O mesmo herói é outro herói em outra posição. Pugna de suporte e Pugna de mid não têm
     nada a ver. Hoje o modelo nem sabe quem é o carry.
  2. **Rotas.** O que decide o early são os duelos de rota: o carry e o suporte 5 contra o offlaner e o
     suporte 4, e o mid contra o mid. Dos 25 pares inimigos possíveis, só uns 5 se enfrentam de verdade na
     rota.
  3. **Tempo.** Um draft de early contra um de late. Isso interage com o time: um time que joga rápido
     com um draft de late está fora do próprio estilo.
  4. **Funções da composição.** Iniciação, save, dispel, BKB-pierce, push, controle de Roshan. Um time sem
     iniciação ou sem dispel contra um herói específico tem um buraco que os win rates individuais não
     mostram.
  5. **Bans.** Quem bane o herói-assinatura do mid adversário tira a familiaridade dele. Hoje o ban só
     entra como "esse herói é contestado".

**Dados:** Concordo com a lista. Do lado estatístico, ela vira três frentes, em ordem de custo/benefício:
1. **Melhorar o que já funciona.** A familiaridade é o sinal mais forte e está tosca: conta jogos de 2023
   igual aos do mês passado, ignora o patch e ignora os bans. Barato e com boa chance de ganho.
2. **Começar o patch com uma estimativa melhor.**
   * Hoje a meta recomeça em 50% a cada patch e leva semanas para aprender. O modelo joga fora o patch
     anterior, mesmo para heróis que não mudaram.
   * Uma estimativa hierárquica resolve: win rate do patch anterior, mais o win rate de **pubs de rank
     alto** no patch atual, que têm milhares de jogos no primeiro dia.
   * As pubs entram como **estatística agregada por herói**, não como linhas de treino. Isso evita o erro
     do modelo legado.
3. **Representação estruturada:** posição, rota, composição e interações com força compartilhada, como
   *factorization machines* e embeddings de herói. Tem mais potencial, mas depende de dado que ainda não
   verificamos, como a posição de cada jogador.

**Dota:** Sobre pubs: só Immortal, rank tier ≥ 80, e de preferência Captains Mode ou ranked do mesmo patch.
* Pub de rank alto é bom para dizer se um herói está forte no patch.
* É ruim para dizer se um combo funciona no pro, porque a coordenação muda tudo: Io + carry é muito mais
  forte com comunicação.
* Uso pubs como estimativa inicial de força do herói e para curvas de tempo, não para sinergia.

**Dados:** Sobre o tier premium piorar com o draft: n=410 é ruído, mas o sinal combina com o que você
disse sobre os dois lados draftarem bem. Vou exigir que toda melhoria seja reportada **por tier** e que
não piore o premium além de uma margem.

**Dota:** E o patch. Hoje o `patch_id` provavelmente junta os patches de letra (7.xxb, c). É neles que vêm
os nerfs dos heróis dominantes.
* Desde 7.36 existem **facetas**: o herói escolhe uma variante no draft, e algumas mudam totalmente o
  herói.
* Se a OpenDota tiver isso (`hero_variant`), vale como token herói × faceta.

**Dados:** Tudo isso precisa ser **calculável ao vivo**: na hora do draft, o worker só tem o que o provedor
entrega. Vou marcar cada feature como disponível ao vivo ou só offline.
* A posição pode ser inferida pelo histórico do jogador; pros quase não trocam de posição.
* Ordem do draft e facetas dependem do que a API da Steam entrega. Precisa verificar.

**Dados:** Último ponto, e é o que mais me preocupa: o risco de testar dezenas de variantes até achar uma
que melhore por acaso. Duas defesas:
1. um **período de teste final congelado**, usado uma única vez;
2. um **limite de variantes** por experimento, com todas registradas.

A boa notícia é o poder estatístico. Com ~49 mil partidas avaliadas, uma melhoria de 0,001 de log-loss já
é detectável. Isso é muito diferente da pesquisa de mercado, que tinha centenas de mapas.

**Dota:** E sejamos realistas sobre o teto. O draft ainda não representado talvez valha mais 0,003 a 0,010
de log-loss. Isso já seria dobrar ou triplicar o que o draft vale hoje.

---

## 3. Consenso

| # | Decisão | Motivo |
|---|---|---|
| 1 | Medir o draft como **ganho incremental sobre o modelo pré-draft**, por tier, por idade do patch e no subconjunto da Polymarket | O draft é um acréscimo sobre a força dos times; a média global esconde onde ele importa |
| 2 | Prioridade 1: **familiaridade v2** (decaimento no tempo, patch, bans como negação) e **estimativa inicial hierárquica da meta** | Mexe no sinal que já funciona; barato |
| 3 | Pubs só de **rank alto**, como **estatística agregada por herói e patch**, nunca como linhas de treino nem com `account_id` | Evita o erro do legado e a LGPD |
| 4 | Prioridade 2: **posição/função**, **composição e tempo**, **interações com força compartilhada** | Maior potencial, mas depende de dados a verificar |
| 5 | Toda feature marcada como **disponível ao vivo ou só offline** | O modelo de produção roda no draft ao vivo |
| 6 | **Aposentar o modelo legado de pubs** (`draft_win_lr`/NN) como preditor | AUC 0,52; o worker já prefere o `pro_model` quando os artefatos existem |
| 7 | Protocolo com **teste final congelado** e **limite de variantes** (seção 4) | Evitar achar melhoria por acaso |

---

## 4. Protocolo de avaliação (fixado antes dos experimentos)

* **Dados:** partidas `pro` + `community` do banco (`load_pro_matches`), walk-forward mensal existente
  (`src/model/walk_forward.py`).
* **Desenvolvimento:** folds com mês de teste **até 2026-08**. Toda escolha de feature, hiperparâmetro e
  modelo é feita aqui.
* **Teste final congelado:** partidas de **2026-09-01 a 2026-12-02**, avaliadas **uma única vez**, com a
  configuração final.
* **Holdout da pesquisa de mercado:** partidas desde 2026-12-03 continuam intocadas.
* **Métricas:**
  * principal: log-loss;
  * secundárias: AUC, Brier, ECE e curva de confiabilidade;
  * **ganho do draft** = LL(pré-draft) − LL(modelo).
* **Cortes obrigatórios no relatório:**
  * global;
  * por tier (`premium`, `professional`, `community`);
  * subconjunto da Polymarket (`--eval-teams-from reports/market_model_pairs.csv`);
  * idade do patch: 0–14, 15–45 e > 45 dias;
  * número do mapa na série.
* **Comparação:** diferença de log-loss partida a partida contra a referência, com bootstrap por série
  (`series_id`, 2.000 reamostragens).
* **Regra para manter uma melhoria** (no desenvolvimento):
  1. ΔLL global ≤ −0,001 com IC95 < 0;
  2. ECE não piora mais que 0,002;
  3. o tier premium não piora mais que 0,003.
* **Limite de variantes:** no máximo **6 configurações por experimento**. Todas vão para o relatório,
  inclusive as que falharam.
* **Meta da fase:** no teste final, ganho do draft **≥ 0,008**. Hoje é ~0,005; a meta equivale a um LL
  global ≲ 0,639.
* **Poder no teste final:** com ~1.500 partidas por mês, são ~4.500 partidas. Dá para detectar um ganho
  total de ~0,003, mas não melhorias individuais de 0,001. Por isso as melhorias individuais são decididas
  no desenvolvimento.

---

## 5. Experimentos

| ID | Hipótese | O que fazer | Ao vivo? |
|---|---|---|---|
| **D1 — Decomposição** (referência) | — | Ablação do ganho atual de ~0,005: pré-draft; + familiaridade; + meta; + one-hot; + bans. Por tier, idade do patch e número do mapa. Sem mudar o modelo | — |
| **D2 — Familiaridade v2** | A familiaridade melhora com recência, patch e bans | Contagens com meia-vida (90, 180 ou 365 dias); peso maior para jogos no patch atual; **negação por ban**: a familiaridade dos heróis-assinatura de cada jogador que o adversário baniu, e a familiaridade que sobra | Sim |
| **D3 — Meta com estimativa hierárquica** | O início do patch melhora | Win rate pro do herói no patch, puxado para (a) o win rate do patch anterior, com decaimento, e (b) o win rate de pubs de rank ≥ 80 no patch atual, só antes da partida. Avaliar sobretudo os primeiros 30 dias | Sim |
| **D4 — Posição/função** | Herói × posição é melhor que herói | Inferir a posição (1–5) de cada jogador. Usar `lane_role` das partidas analisadas, se existir no banco ou na API; senão, o histórico de heróis do jogador. Features: meta por (herói, posição), conflito de funções (dois carries, nenhum suporte duro) e **duelos de rota** (carry+5 contra offlane+4, mid contra mid) | Provável: a posição vem do histórico do jogador |
| **D5 — Interações com força compartilhada** | Sinergia e counter aparecem com parâmetros compartilhados | *Factorization machine* ou modelo bilinear de baixo posto para aliados e inimigos. (a) só pro; (b) pré-treino com pubs de rank alto e ajuste no pro. Comparar com o one-hot atual | Sim |
| **D6 — Composição e tempo** | Funções da composição e curva de força explicam parte do resultado | Portar `composition_features.py` com estatísticas por patch e de pro/pubs de rank alto: iniciação, saves, dispel, BKB-pierce, push, força cedo/tarde. Interações: **tempo do draft × diferença de rating** e **tempo do draft × estilo do time** (duração média histórica) | Sim |
| **D7 — Ordem do draft e lado** | Os últimos picks (counters) e o lado no patch carregam informação | `first_pick_side`/`last_pick_side` (já existem, desligados); força de counter dos 2 últimos picks; intercepto de lado **por patch** | Depende da API da Steam (P1) |
| **D8 — Facetas** | Herói × faceta é melhor que herói | Se `hero_variant` existir nos dados, tokens herói × faceta na meta e no one-hot | A verificar (P1) |
| **D9 — Pesos, regularização e modelo** (por último) | Ajuste fino na configuração escolhida | Peso do `community` (0,25 / 0,5 / 1,0), peso por recência, `c_hero`, interação com tier; LR contra HGB/LightGBM sobre as features escolhidas | — |

---

## 6. Tasks para o agente de execução

| Task | O quê | Saída | Depende de |
|---|---|---|---|
| **P1 — Disponibilidade de dados** | Verificar no banco e nas APIs: ordem do draft (`draft_events.order`); `lane_role`/`is_roaming`; `hero_variant` (faceta); bans. Verificar na API da Steam ao vivo (`GetLiveLeagueGames` ou equivalente): picks e bans em ordem, facetas, contas dos jogadores. Verificar a granularidade de `patch_id` em `patch_ref` (os patches de letra são separados?) | Tabela "campo × offline × ao vivo" nesta seção | — |
| **P2 — D1 (referência)** | `scripts/draft_ablation.py` sobre o walk-forward, com todos os cortes da seção 4 | `reports/draft/d1_ablation.json` + resumo `.md` | — |
| **P3 — D2** | Opções novas no `ProFeatureBuilder`, desligadas por padrão, com testes | `reports/draft/d2_*.json` | P2 |
| **P4 — Pubs de rank alto** | Coletor só de agregados por herói: OpenDota `publicMatches` com `min_rank=80` ou o Explorer, respeitando o limite de taxa. Saída por patch: win rate do herói, curva por duração e matriz de pares e counters com encolhimento, sempre com carimbo de tempo para uso só do passado. **Sem `account_id`** | `data/research/pubs/` (não versionado) + `reports/draft/pubs_coverage.json` | — |
| **P5 — D3** | Estimativa hierárquica da meta | `reports/draft/d3_*.json` | P2, P4 |
| **P6 — D6** | Composição e tempo por patch | `reports/draft/d6_*.json` | P2, P4 |
| **P7 — D4** | Posição/função e duelos de rota | `reports/draft/d4_*.json` | P1, P2 |
| **P8 — D5** | Interações com força compartilhada | `reports/draft/d5_*.json` | P2, P4 |
| **P9 — D7/D8** | Ordem, lado por patch e facetas, conforme P1 | `reports/draft/d7_d8_*.json` | P1, P2 |
| **P10 — D9 + teste final** | Ajuste fino; **uma** avaliação no teste congelado; relatório final | `reports/draft/final_test.json` + `RESUMO_draft.md` | todas as anteriores |

**Ordem:** P1 e P2 → P3 → P4 → P5 e P6 → P7, P8 e P9 → P10.

**Para produção:** retreinar o `pro_model` com a configuração final só se a meta da seção 4 for atingida no
teste final, e com o OK do dono do projeto. O deploy no Railway também exige OK explícito.

### 6.1 Código pronto (2026-12-05): o ambiente com banco e rede só precisa rodar

Tudo abaixo foi implementado e testado com dados sintéticos (`tests/test_draft.py`, 24 testes; a suíte toda
passa). Com as opções padrão, o `ProFeatureBuilder` gera exatamente as mesmas features de antes, ou seja, o
`pro_model` de produção não muda.

| Task | Status | Comando |
|---|---|---|
| P1 | Pronto | `python scripts/check_draft_data.py --opendota --sample 30 --steam` → `reports/draft/p1_data_availability.json` e a tabela no terminal. A parte da Steam precisa de `STEAM_API_KEY` no ambiente e de jogos ao vivo (rodar durante um torneio) |
| P2 (D1) | Pronto | `python scripts/run_draft_experiments.py --exp D1 --cache-dir data/research/draft_cache` |
| P3 (D2) | Pronto | `... --exp D2` (meia-vida 90/180/365, peso 2 no patch atual, `ban_denial_diff` e a combinação) |
| P4 | Pronto | `python scripts/collect_pubs_high_rank.py --source explorer --since 2025-06-01 --until 2026-12-03`. Se o Explorer recusar, usar `--source public_api` (só partidas recentes). Saída em `data/research/pubs/` e `reports/draft/pubs_coverage.json` |
| P5 (D3) | Pronto | `... --exp D3`. As variantes com pubs são puladas, com aviso, enquanto `data/research/pubs/` estiver vazio |
| P6 (D6) | Pronto | `... --exp D6` (composição, tempo, tempo × rating, estilo do time e HGB) |
| P7 (D4) | **Não implementado** | Depende de P1: o banco não tem `lane_role`. Se a OpenDota tiver o campo, é preciso mudar a ingestão antes |
| P8 (D5) | Pronto | `... --exp D5` (FM em PyTorch com posto 4, 8 e 16; pré-treino em pubs; contagem de pares como referência) |
| P9 (D7) | Pronto | `... --exp D7` (ordem do draft, lado por patch e counter do último pick) |
| P9 (D8) | **Não implementado** | Depende de P1: o banco não tem `hero_variant` |
| P10 | Pronto | `... --exp D9`. Depois, gravar `reports/draft/final_config.json` com a escolha e rodar `... --final --config reports/draft/final_config.json` **uma vez**. A trava `FINAL_LOCK.json` impede uma segunda execução |

**Ordem sugerida no outro ambiente:**

1. `python -m pytest tests/test_draft.py -q`
2. P1.
3. `--exp D1 D2 D6 D7 D9` (não precisam de pubs).
4. P4.
5. `--exp D3 D5`.
6. Escolher a configuração com a regra de manter da seção 4, que pode combinar variantes de experimentos diferentes no `final_config.json`.
7. `--final`.

O `reports/draft/RESUMO_draft.md` é regenerado a cada execução.

**Formato do `final_config.json`:**

* `{"baseline": "baseline", "candidate": "D2:hl180"}`;
* para combinar opções: `{"candidate": {"name": "combo", "builder": {"draft_options": {"comfort_half_life_days": 180, "ban_denial": true}}, "model": {"features": "all"}}}`.

**Teste de fumaça sem banco:** `python scripts/run_draft_experiments.py --synthetic --exp all` grava em `reports/draft/synthetic/`. Esses números não significam nada sobre o Dota real.

**Desvios em relação ao texto acima, decididos na implementação:**

* P2 usa o runner único `scripts/run_draft_experiments.py --exp D1` em vez de um `draft_ablation.py` separado.
* O bootstrap é de Poisson por série, sobre somas por série: é a aproximação usual do bootstrap por cluster e roda rápido com 50 mil partidas.
* As pubs entram:
  * como win rate por herói e patch, no prior do D3;
  * como pré-treino do FM, no D5b.
  
  Não há matriz de pares separada: o FM já compartilha força entre pares.
* O D6 usa as flags de função estáticas de `data/constants`, as mesmas do modelo legado. A curva cedo × tarde vem das partidas pro e community do patch.
* O D7 usa o counter do último pick de cada lado contra os heróis inimigos, que no Captains Mode equivale aos 2 últimos picks.
* O "ganho do draft" no teste final é LL(predraft) − LL(modelo), comparado com a meta de 0,008.
* O recorte Polymarket usa os times de `reports/market_model_pairs.csv`, com os dois times presentes.

### 6.2 Resultado de P1: disponibilidade de dados (2026-12-05)

Fonte: `reports/draft/p1_data_availability.json`. Avaliação completa da fase:
[`AVALIACAO_FASE_P.md`](AVALIACAO_FASE_P.md).

| Campo | Banco | OpenDota (amostra de 30) | Steam ao vivo |
|---|---|---|---|
| Ordem do draft | sim (`draft_events.order`, 100%) | 100% | **não** |
| Bans | sim | 100% | sim |
| Posição (`lane_role`, `lane`, `is_roaming`) | **não** | 100% | não informado |
| Faceta (`hero_variant`) | **não** | 100% | **não** |
| Contas dos jogadores | sim (99,6%) | — | sim |
| Patches de letra separados em `patch_ref` | **não** (só patches principais) | — | — |

---

## 7. Regras

1. **Teste final congelado** (2026-09-01 a 2026-12-02): não olhar antes de P10. O holdout de mercado
   (≥ 2026-12-03) continua intocado.
2. **No máximo 6 variantes por experimento**, todas reportadas.
3. **Somente o passado:** toda estatística (familiaridade, meta, pubs, composição) usa só partidas
   terminadas antes do início da partida prevista.
4. **LGPD:**
   * a familiaridade usa `account_id` de jogadores (dado pessoal pseudonimizado) só em memória;
   * relatórios saem agregados;
   * pubs entram só como agregados por herói, sem contas.
   * Caso o seu projeto envolva dados pessoais ou dados pessoais sensíveis, comunique ao time de
     Segurança da Informação através do e-mail seginfo@gcb.com.br.
5. **APIs:** respeitar os limites da OpenDota e da Steam; não contornar bloqueios; chaves fora do
   repositório.
6. **Commits:** código, testes e relatórios agregados. Dados brutos em `data/research/` (não versionado).

## 8. O que devolver

* Tabela de P1 (disponibilidade) preenchida na seção 6.
* Para cada experimento: as variantes testadas, ΔLL com IC95 por corte, e a decisão (manter ou descartar).
* Ganho do draft no teste final, contra a meta de 0,008, e a configuração escolhida.
* Qualquer desvio deste protocolo, com o motivo.
