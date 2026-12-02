# Avaliação das Fases 0–4 (código + testes, cenário sintético)

> Rede corporativa bloqueia OpenDota, STRATZ e Polymarket. Por isso esta avaliação usa **testes unitários** e um
> **cenário pro sintético** (`src/evaluation/synthetic.py`) com processo gerador conhecido. Os números abaixo
> verificam se cada mudança faz o que deveria; **não** medem o desempenho real. A validação real exige rodar os
> scripts da seção "Próximos passos" numa rede liberada.

Reprodução: `python scripts/eval_synthetic_phases.py` gera `reports/synthetic_eval.json` em ~5 min.
Testes: `pytest -q` dá **101 passed** (74 anteriores + 27 novos em `tests/test_pro_pipeline.py`).

## Cenário sintético

- 7.906 partidas em 540 dias, das quais 5.879 são pro.
- Times em 3 tiers, com deriva de força, stand-ins, meta por patch, comfort picks, séries BO1/3/5 e duração dependente da margem.

| Referência (pro) | Log-loss |
|---|---|
| Oráculo (prob. verdadeira) | 0,6442 |
| Mercado ruidoso (sd 0,30) | 0,6584 |
| Mercado afiado (sd 0,10, mais próximo do real) | 0,6467 |
| Constante | 0,6929 |

O Dota pro é muito ruidoso: até o oráculo fica perto de 0,64. Ganhos reais de modelo são da ordem de milésimos de log-loss.

## Fase 2: dados e ratings

**Filtro de 30 min.** O LR do Elo foi treinado com o rating atualizado só por jogos que passam no filtro e avaliado em todos os jogos pro, já que ao vivo não se sabe a duração.

| Treino | Log-loss | Desvio das previsões |
|---|---|---|
| Filtro ≥ 30 min (antigo) | 0,6824 | **0,044** |
| Filtro ≥ 10 min (novo) | **0,6629** | 0,124 |

O filtro remove justamente as vitórias rápidas dos favoritos. O modelo fica comprimido em ~0,36× perto de 0,5. É o mecanismo que, combinado com Kelly, empurra as apostas para azarões (long-shot).

**Glicko vs Elo antigo (prequencial, pro):** Glicko 0,6710 vs Elo 0,6784. Melhores parâmetros na grade: `rd_growth_per_day=5`, `default_prior=1400`.

## Fases 2 e 3: walk-forward pro-only (16 dobras mensais, 4.974 jogos avaliados)

| Modelo | Log-loss | Brier | AUC | ECE | Δ log-loss vs Elo |
|---|---|---|---|---|---|
| glicko_only | 0,6698 | 0,2384 | 0,625 | 0,036 | −0,0007 |
| elo_legacy_lr | 0,6705 | 0,2389 | 0,619 | 0,008 | 0 |
| pro_lr_dense | 0,6628 | 0,2353 | 0,638 | 0,011 | −0,0077 |
| **pro_lr_full** (densas + heróis) | **0,6626** | **0,2352** | 0,638 | 0,013 | **−0,0079** |
| pro_hgb | 0,6769 | 0,2417 | 0,607 | 0,023 | +0,0064 |

- As features densas pro (Glicko de time e roster, comfort, meta do patch, série) trazem o ganho.
- Os heróis só ajudam com regularização forte (`c_hero=0.003`, escolhido por grade). Com 0,05 eles pioravam.
- O HGB sobreajusta nesse volume. O LR continua como padrão.

## Fase 4: residual sobre o mercado

Modelo ajustado: `logit p = a·logit(p_mkt) + b·logit(p_model) + c`. O blend só é usado se o IC de b excluir 0 **e** o log-loss fora da amostra melhorar com 95% de confiança.

| Regime | Modelo | a | b (IC 95%) | ΔLL OOS (IC 95%) | Usar? |
|---|---|---|---|---|---|
| Ruidoso | pro_lr_full | 0,62 | 0,39 [0,25; 0,56] | −0,0036 [−0,0061; −0,0012] | **sim** |
| Afiado | pro_lr_full | 0,92 | 0,04 [−0,12; 0,22] | +0,0015 [+0,0001; +0,0027] | **não** |

O teste se comporta como deveria. Quando o modelo tem informação que o preço não tem, o blend é aceito. Quando o mercado é eficiente, ele é recusado e a política mantém o peso conservador de 0,25.

## Fases 0 e 4: Monte Carlo de política (bootstrap por série, 300 reamostragens)

"Comprimido" é o modelo legado como ele de fato operava: logit × 0,36, como no experimento do filtro.

**Mercado afiado, execução taker (pior caso e o mais realista):**

| Variante | Apostas | ROI | IC 95% | % preço < 0,30 |
|---|---|---|---|---|
| Política legada + comprimido | 3.986 | −2,0% | [−7,8%; +2,8%] | 28% |
| Fase 0 + comprimido | 207 | −2,8% | [−23%; +15%] | 23% |
| Fase 0 + modelo legado | 410 | −2,3% | [−15%; +10%] | 12% |
| Fase 0 + modelo pro | 201 | −0,4% | [−18%; +15%] | **8%** |

**Mercado ruidoso, execução taker:**

| Variante | Apostas | ROI | IC 95% | % preço < 0,30 |
|---|---|---|---|---|
| Política legada + comprimido | 4.085 | +9,5% | [+4,5%; +15%] | 30% |
| Fase 0 + modelo pro | 305 | +9,6% | [−7%; +23%] | 11% |
| **Fase 4 (blend) + modelo pro** | 685 | **+11,0%** | [+1%; +19%] | **5%** |

Leitura honesta:

1. **Com mercado eficiente, nada bate o mercado.** O ROI esperado fica perto de 0 menos custos, qualquer que seja a política. A Fase 0 não cria lucro. Ela reduz a exposição em ~20× (≈200 apostas contra ≈4.000) e o volume de long-shots.
2. A política legada parece lucrativa no sintético porque aposta em quase todo mapa num mundo sem os problemas reais: vazamento, treino contaminado por pubs, mercados já decididos e seleção adversa. No paper trading real ela deu **−27%**. O sintético não reproduz essas falhas, só o mecanismo de compressão.
3. **Bug encontrado e corrigido durante a avaliação.** O pooling logit da Fase 0 com um modelo comprimido puxa o mercado para 0,5 e fabrica "edge" sistemático no azarão: 57–68% das apostas eram long-shot. Foi criada a trava `require_model_favors_side` (padrão ligada), que só deixa apostar no lado que o próprio modelo considera favorito. A fatia de long-shots caiu para 8–14% com o modelo pro. A trava está em `TradingPolicy`, `evaluate_clob_opportunity(allowed_sides=...)`, no worker e no replay.
4. **Execução maker otimista.** O replay supõe que toda ordem passiva executa a bid+tick, o que ignora a seleção adversa. Os números maker são um teto, e o CLV e o fill simulado da Fase 1 devem medir isso no real.

## O que foi implementado (resumo por fase)

- **Fase 0 (`src/betting/policy.py`, engine, worker, matcher):**
  - blend logit com o mercado (peso do modelo 0,25) e NN fora do ensemble;
  - travas de edge, EV, faixa de preço [0,25; 0,75], spread, liquidez, profundidade, timing, mercado decidido, exposição por mapa, série e aberta;
  - nova trava de lado favorecido;
  - tick real do livro;
  - matcher sem o salto G1→G2;
  - liquidação 50-50 e flag de remake.
- **Fase 1 (`src/evaluation/paper_metrics.py`, `scripts/eval_paper_trading.py`):**
  - Brier e log-loss pareados contra o mercado, com IC;
  - CLV por checkpoints (horn/60s/180s/300s);
  - fill maker simulado e ROI com IC;
  - replay legado × Fase 0, agora com modo taker e taxa.
- **Fase 2:**
  - filtro de duração 10 min;
  - ingestão Explorer com tier, série e hero_id;
  - Glicko com prior por tier e roster e RD por inatividade;
  - updater online (resultados liquidados + `/proMatches`) persistido em `kv_state`;
  - `current_ts` na inferência;
  - walk-forward mensal pro-only com tuning do Glicko;
  - pubs com peso 0 no treino legado.
- **Fase 3 (`src/features/pro_features.py`, `src/model/pro_model.py`):**
  - features densas antissimétricas: Glicko, comfort jogador×herói, meta do patch, contexto de série e ordem de draft opcional;
  - heróis simétricos;
  - `ProMatchPredictor`, que o worker carrega automaticamente quando `models/pro_model.joblib` existe;
  - placar da série ao vivo passado ao modelo.
- **Fase 4 (`src/model/market_residual.py`, `scripts/backtest_polymarket_history.py`):**
  - ajuste do residual com teste de significância;
  - grava `models/market_blend.json`, que a política lê só se `use_for_trading=true`;
  - backtest histórico Gamma + CLOB `prices-history`, com associação às partidas do banco.

## Próximos passos (exigem rede liberada)

```
python -m src.opendota.explorer_ingest --since 2024-01-01
python -m src.model.walk_forward --tune-glicko
python -m src.model.pro_model train
python scripts/backtest_polymarket_history.py --pages 20 --write-blend
python scripts/eval_paper_trading.py --min-settled 100
```

Critério de produção: o modelo pro só deve operar com peso acima de 0,25 se o backtest da Fase 4 aceitar o blend (b > 0 e ΔLL OOS < 0 com 95%). Também é preciso que o CLV médio das apostas da Fase 0 no paper trading seja positivo com IC. Caso contrário, a recomendação é **não operar**: o mercado já precifica o que o modelo sabe.
