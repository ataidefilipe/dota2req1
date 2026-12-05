# Tasks de Desenvolvimento — Pesquisa E1–E9 (T10–T20)

Plano e hipóteses: [`PLANO_PESQUISA_E1_E9.md`](PLANO_PESQUISA_E1_E9.md) ·
Validação: [`RUNBOOK_VALIDACAO_PESQUISA.md`](RUNBOOK_VALIDACAO_PESQUISA.md)

**Legenda de status**
* `pendente` — não iniciada
* `implementada` — código + testes unitários (sintéticos/mocks) passando nesta máquina
* `validada` — executada com dados reais conforme o runbook
* `concluída` — resultado registrado na seção 6 do plano

Toda task é implementada sem rede e sem o banco real; a validação com dados reais fica no runbook.

**Situação em 2026-12-03:** T10–T20 implementadas e validadas na fase de exploração com dados reais (`1.920` mapas / `807` séries até `2026-12-02`, `130` testes passando). Aguardando acúmulo do holdout (`≥ 2026-12-03`, meta ≥ 300 mapas) para confirmação de `H1b` e `H4`.

**Avaliação pós-exploração (2026-12-03):** H1b e H4 não têm efeito no regime atual (desde 2026-07-01); a confirmação virou descritiva e as próximas tasks propostas (T21–T24, frente E10 — mercado cedo) estão em [`AVALIACAO_EXPLORACAO_E1_E9.md`](AVALIACAO_EXPLORACAO_E1_E9.md), seção 7. Depois da revisão de premissas, as frentes viraram E10–E13 e as tasks, T21–T30: ver [`HANDOFF_EXECUCAO_E10_E13.md`](HANDOFF_EXECUCAO_E10_E13.md).

**Ajustes de método feitos durante a implementação** (antes de qualquer dado real; ver seção 3.3 do
plano): H1b passou a comparar com placebo (o CLV bruto é positivo até para modelo aleatório quando o
preço cedo reverte à média); H6 usa confiança padronizada; E4 usa preço do horn com margem de 5 min.
`fit_from_dataframe` passou a usar bootstrap por evento quando há `event_id` (mais conservador).

---

## T10 — Infra de pesquisa: holdout, pré-registro, estatística (E2)

**Status:** validada (fase exploração em 2026-12-03) — aguardando confirmação (`≥ 2026-12-03`) para `H1b` e `H4`

**Arquivos:** `src/research/__init__.py`, `src/research/stats.py`, `src/research/preregistration.py`

* `stats.py`: bootstrap agrupado por evento (`cluster_bootstrap`), p-valor bootstrap uni/bilateral,
  correção de Holm, `required_sample_size`, log-loss por linha, `logit`/`sigmoid`.
* `preregistration.py`: constante `HOLDOUT_START_TS` (2026-12-03T00:00Z), `split_exploration_holdout`,
  registro das 7 hipóteses primárias (H1, H1b, H3, H4, H6, H7, H8) e `apply_holm` sobre os resultados.

**Aceite:** testes de Holm (caso de livro), bootstrap com grupos, split respeita o corte, tamanho
amostral bate com a fórmula fechada.

---

## T11 — Coleta ampliada no backtest (E1, E2, E4, E7)

**Status:** validada (fase exploração em 2026-12-03) — aguardando confirmação (`≥ 2026-12-03`) para `H1b` e `H4`

**Arquivo:** `scripts/backtest_polymarket_history.py`

* Histórico de preço em duas resoluções: grosso (`fidelity=10`) de T−48h a T−1h e fino (`fidelity=1`)
  de T−1h a T+10h; mesclados por tempo.
* Novas colunas por mapa: `p_open`, `p_h24`, `p_h6`, `p_h1`, `p_m10`, `p_t0` (relativos ao início do
  evento, outcome `team_a`), `decided_ts`, `volume_usd`, `liquidity_usd`, `best_of`.
* Após associar à partida do banco: `duration`, `horn_est = decided_ts − duration` (o mercado resolve
  quando o Ancient cai), `draft_window_s = horn_est − start_time`, `p_pre_draft` (preço em
  `start_time − 60s`) e `p_horn` (preço em `horn_est`) — todos convertidos para a ótica do Radiant
  (`pr_*`).
* Mercado de série (`series_winner`): `series_pairs.csv` com preço da série e do mapa 1 em T0 e T−6h,
  `best_of` e vencedor.
* Previsões OOS de vários modelos numa passada: `p_model` (`pro_lr_full`), `p_model_predraft` e,
  opcionalmente, `p_model_pairs` (`--with-hero-pairs`).
* `--pages` default 30; `--since YYYY-MM-DD` para limitar.

**Aceite:** testes com histórico falso cobrindo horizontes, mescla de resoluções, horn estimado,
orientação Radiant e linhas de série.

---

## T12 — Modelo pré-draft, OOS multi-modelo e máscara de avaliação (E1, E4, E5)

**Status:** validada (fase exploração em 2026-12-03) — aguardando confirmação (`≥ 2026-12-03`) para `H1b` e `H4`

**Arquivos:** `src/features/pro_features.py`, `src/model/walk_forward.py`

* `PREDRAFT_FEATURES`: só Glicko (time/roster/continuidade) + contexto de série — nada que dependa de herói.
* Suite ganha `pro_lr_predraft` e (opcional) `pro_lr_pairs`.
* `oos_predictions_multi(matches, models=[...])` calcula as features uma vez para vários modelos.
* `monthly_folds`/`run_walk_forward` aceitam `eval_mask` (E5) e `premium_weight`.

**Aceite:** pré-draft não muda quando só os heróis mudam; máscara restringe a avaliação; previsões
multi-modelo idênticas às individuais.

---

## T13 — E1: trajetória de preço e CLV

**Status:** validada (fase exploração em 2026-12-03) — aguardando confirmação (`≥ 2026-12-03`) para `H1b` e `H4`

**Arquivo:** `src/research/clv.py`

* `horizon_table`: log-loss do preço em cada horizonte vs modelo pré-draft (G1), com IC por evento.
* `clv_entries`: entra no lado em que `p_model_predraft − preço_entrada ≥ edge` (e o modelo favorece
  o lado); CLV = preço do lado no fechamento − preço de entrada; também ROI realizado no preço de entrada.
* `placebo_clv`: CLV de 500 modelos placebo (previsões embaralhadas) — controla a reversão à média
  do preço cedo.
* Estatísticas H1 e H1b (H1b = CLV do modelo − CLV médio do placebo, p de permutação).

**Aceite:** cenário sintético em que o preço de abertura é ruidoso e o modelo sabe mais → H1 e H1b
significativos; modelo = ruído → CLV bruto positivo (reversão à média), mas H1b não significativo.

---

## T14 — E3 + E8: contexto de partida (roster, patch, cobertura) e Glicko com salto de patch

**Status:** validada (fase exploração em 2026-12-03) — aguardando confirmação (`≥ 2026-12-03`) para `H1b` e `H4`

**Arquivos:** `src/research/match_context.py`, `src/features/ratings.py`

* `build_match_context(matches)`: uma passada cronológica past-only produzindo, por `match_id`:
  `rad/dire_non_core` (jogadores fora do núcleo recente), `rad/dire_days_since_roster_change`,
  `rad/dire_games_with_core`, `rad/dire_rd`, `max_rd`, `min_team_games`, `days_since_patch_start`.
  **Sem `account_id` na saída** (LGPD).
* `src/research/roster_patch.py`: H3 (resíduo orientado ao lado com stand-in) e H8 (interação
  ΔLL × janela de patch).
* `GlickoTracker(patch_rd_bump=0.0)`: quando o time joga num patch novo, `RD² += bump²`. Default 0 =
  comportamento atual; grade do tuning inclui `[0, 50, 100]`. Serialização retrocompatível.

**Aceite:** stand-in sintético detectado; dias desde a troca de roster; dias de patch; salto de RD só
com `bump > 0`; `pro_state.json` antigo continua carregando.

---

## T15 — E5: walk-forward no subconjunto Polymarket

**Status:** validada (fase exploração em 2026-12-03) — aguardando confirmação (`≥ 2026-12-03`) para `H1b` e `H4`

**Arquivo:** `src/model/walk_forward.py` (CLI)

* `--eval-teams-from reports/market_model_pairs.csv`: avalia só partidas entre times que aparecem
  em mercados.
* `--eval-tier premium`: avalia só ligas premium.
* `--premium-weight 2.0`: peso de treino maior para partidas premium.
* `--glicko-grid extended`: inclui `patch_rd_bump`.

**Aceite:** máscara reduz `n_eval`; relatório indica o filtro usado.

---

## T16 — E6: blend estendido com termos de incerteza

**Status:** validada (fase exploração em 2026-12-03) — aguardando confirmação (`≥ 2026-12-03`) para `H1b` e `H4`

**Arquivo:** `src/model/market_residual.py`

* `fit_market_blend(..., extra=None, groups=None)`: termos adicionais (`model_x_conf`, `standin`) e
  bootstrap agrupado por evento. Assinatura antiga preservada.
* Confiança = `1 − max_rd/350` (0 = time desconhecido, ~0,87 = muito conhecido).
* Resultado gravado em `reports/research/`, nunca em `models/market_blend.json`.

**Aceite:** termo informativo sintético tem IC > 0; termo ruído tem IC cruzando 0; chamadas antigas
continuam idênticas.

---

## T17 — E4: velocidade de reação ao draft

**Status:** validada (fase exploração em 2026-12-03) — aguardando confirmação (`≥ 2026-12-03`) para `H1b` e `H4`

**Arquivo:** `src/research/draft_reaction.py`

* `Δdraft = logit p_model − logit p_model_predraft`; `Δmercado = logit p_horn − logit p_pre_draft`.
* Regressão 1 (descritiva): `Δmercado ~ β·Δdraft`.
* Regressão 2 (H4): `y ~ logit p_horn + γ·Δdraft`, IC por evento.
* Sanidade: mediana de `draft_window_s` (esperado 5–20 min); linhas fora de [2, 40] min descartadas.

**Aceite:** sintético em que o mercado ignora o draft → γ > 0; mercado que precifica → γ ≈ 0.

---

## T18 — E7: coerência série × mapa

**Status:** validada (fase exploração em 2026-12-03) — aguardando confirmação (`≥ 2026-12-03`) para `H1b` e `H4`

**Arquivo:** `src/research/series_coherence.py`

* `implied_series_prob(p_map, best_of)` (mapas independentes; BO2 excluído por empate).
* H7: `y_série ~ logit p_série + δ·logit p_implícito`; também log-loss de cada um.

**Aceite:** fórmula fechada (BO3 p=0,6 → 0,648; BO5), simetria `f(1−p) = 1−f(p)`.

---

## T19 — E9: sinergias e counters de heróis past-only (condicionado ao E4)

**Status:** validada (fase exploração em 2026-12-03) — aguardando confirmação (`≥ 2026-12-03`) para `H1b` e `H4`

**Arquivos:** `src/features/hero_pairs.py`, `src/features/pro_features.py`

* `HeroPairStats`: contagens com decaimento exponencial (meia-vida 120 dias) para pares do mesmo time
  (sinergia) e pares cruzados (counter), com shrinkage para 0,5.
* `ProFeatureBuilder(use_hero_pairs=False)`: quando ligado, adiciona `hero_synergy_diff` e
  `hero_counter_diff`. Default desligado → modelo de produção inalterado.

**Aceite:** antissimetria (trocar lados inverte o sinal), past-only, sinergia aprendida num cenário
sintético com par forte.

---

## T20 — Orquestrador, diagnósticos e runbook

**Status:** validada (fase exploração em 2026-12-03) — aguardando confirmação (`≥ 2026-12-03`) para `H1b` e `H4`

**Arquivos:** `src/research/diagnostics.py`, `scripts/run_research.py`,
`docs/RUNBOOK_VALIDACAO_PESQUISA.md`

* `diagnostics.py`: os diagnósticos da seção 1.3 do plano, reproduzíveis.
* `run_research.py`: lê os pares + banco, constrói o contexto, roda E1/E3/E4/E6/E7/E8 + diagnósticos,
  aplica Holm, grava `reports/research/research_<fase>.json` e `RESUMO_<fase>.md`. Por padrão usa só a
  exploração; `--confirm` usa só o holdout e só as hipóteses candidatas.
* `--synthetic`: roda o pipeline inteiro sobre o cenário sintético (smoke test sem rede).

**Aceite:** smoke test sintético ponta a ponta nos testes unitários.
