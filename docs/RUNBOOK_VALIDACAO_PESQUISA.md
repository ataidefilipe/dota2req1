# Runbook — Validação da Pesquisa E1–E9 com dados reais

Plano e hipóteses: [`PLANO_PESQUISA_E1_E9.md`](PLANO_PESQUISA_E1_E9.md) ·
Tasks: [`TASKS_PESQUISA_T10_T20.md`](TASKS_PESQUISA_T10_T20.md)

O código foi desenvolvido numa máquina **sem acesso** a OpenDota/Polymarket e **sem** o banco de
partidas. Tudo foi testado só com dados sintéticos e mocks (130 testes). Este runbook é o passo a passo
para rodar na máquina que tem rede e o banco (a mesma usada no commit `34b9e81`).

> **Regra de ouro:** não abra nem analise dados com `start_time ≥ 2026-12-03` até a fase de
> exploração terminar e o JSON dela estar commitado. Esse período é o conjunto de confirmação.

> **LGPD:** o E3 usa `account_id` de jogadores (dado pessoal pseudonimizado) só em memória. Os
> relatórios em `reports/research/` saem agregados. Caso o seu projeto envolva dados pessoais ou dados
> pessoais sensíveis, comunique ao time de Segurança da Informação através do e-mail
> seginfo@gcb.com.br.

---

## 0. Pré-requisitos

| Item | Como verificar |
|---|---|
| Código atualizado | `git pull` no `master` |
| Ambiente Python | `.venv` ativo; `pip install -r requirements.txt` |
| scikit-learn igual ao do modelo | `python -c "import sklearn; print(sklearn.__version__)"` → `1.8.0` (o `models/pro_model.joblib` foi salvo nessa versão) |
| Banco de partidas | arquivo em `SQLITE_PATH` (default `./data/opendota.sqlite`) com ~55 mil partidas |
| Rede | acesso a `api.opendota.com`, `gamma-api.polymarket.com`, `clob.polymarket.com` |

```powershell
git pull
```

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

---

## 1. Testes offline (5 min)

```powershell
.venv\Scripts\python.exe -m pytest -q
```

**Esperado:** `130 passed`. Se algo falhar aqui, pare: o problema é de ambiente ou código, não de dados.

Smoke test do orquestrador com dados sintéticos (≈20 s):

```powershell
.venv\Scripts\python.exe scripts\run_research.py --synthetic --out-dir reports\research_smoke --n-boot 300
```

**Esperado:** `reports\research_smoke\RESUMO_synthetic.md` com as 7 hipóteses. No sintético, o preço
cedo é ruidoso por construção, então H1 tende a ter estimativa negativa. O resultado sintético **não**
diz nada sobre o mercado real.

---

## 2. Atualizar o banco (opcional, ~1 h)

Só se o banco estiver desatualizado em relação aos mercados da Polymarket:

```powershell
.venv\Scripts\python.exe -m src.opendota.explorer_ingest --since 2024-01-01
```

---

## 3. Walk-forward — E5, E8 e E9 (≈30–60 min cada)

### 3.1 E8: tuning do Glicko com salto de patch

```powershell
.venv\Scripts\python.exe -m src.model.walk_forward --tune-glicko --glicko-grid extended --no-hgb --out reports\walk_forward_e8.json
```

**O que olhar:** `glicko_tuning.best.params`. Se `patch_rd_bump > 0` vencer por ≥ 0,001 de log-loss,
registre e considere usar no próximo treino (ver seção 7). Compare também `rd_growth_per_day` com o
5,0 do commit `34b9e81`.

### 3.2 E5: avaliação no subconjunto Polymarket

Use o `reports\market_model_pairs.csv` que já existe (gerado no commit `34b9e81`):

```powershell
.venv\Scripts\python.exe -m src.model.walk_forward --eval-teams-from reports\market_model_pairs.csv --no-hgb --out reports\walk_forward_e5_polymarket.json
```

```powershell
.venv\Scripts\python.exe -m src.model.walk_forward --eval-tier premium --no-hgb --out reports\walk_forward_e5_premium.json
```

```powershell
.venv\Scripts\python.exe -m src.model.walk_forward --eval-teams-from reports\market_model_pairs.csv --premium-weight 2 --no-hgb --out reports\walk_forward_e5_weighted.json
```

**O que olhar:** `walk_forward.summary.pro_lr_full.auc` e `log_loss` em cada arquivo, contra o
0,674 / 0,6413 globais. Uma queda grande no subconjunto confirma que o AUC global estava inflado. Se o
peso premium melhorar o subconjunto em ≥ 0,002 de log-loss, considere usá-lo no treino.

### 3.3 E9: pares de heróis (só para registro; a decisão depende do H4)

```powershell
.venv\Scripts\python.exe -m src.model.walk_forward --with-hero-pairs --models pro_lr_full,pro_lr_pairs --no-hgb --out reports\walk_forward_e9.json
```

**O que olhar:** log-loss de `pro_lr_pairs` contra `pro_lr_full`. Ganho global pequeno é esperado; o que
importa é o blend com o mercado (seção 5).

---

## 4. Backtest ampliado contra a Polymarket — E1, E2, E4, E7 (≈1–3 h)

```powershell
.venv\Scripts\python.exe scripts\backtest_polymarket_history.py --pages 60
```

Para também gerar `p_model_pairs` (E9), acrescente `--with-hero-pairs`. **Não** use `--write-blend`
nesta etapa.

**Saídas:** `reports\market_model_pairs.csv` (uma linha por mapa) e `reports\series_pairs.csv`.

### 4.1 Checagens de sanidade (obrigatórias antes da seção 5)

```powershell
.venv\Scripts\python.exe -c "import pandas as pd; d=pd.read_csv('reports/market_model_pairs.csv'); print(len(d), d.event_id.nunique()); print(d[['pr_open','pr_h24','pr_h6','pr_h1','pr_m10','pr_t0','pr_pre_draft','pr_horn','p_model_predraft']].notna().mean().round(3)); print('janela draft (min):', (d.draft_window_s/60).describe().round(1).to_dict()); print('datas:', pd.to_datetime(d.start_time,unit='s').min(), pd.to_datetime(d.start_time,unit='s').max())"
```

| Checagem | Esperado | Se não bater |
|---|---|---|
| Nº de mapas | ≥ 1.096 (meta E2: ≥ 2.000) | Aumentar `--pages`; conferir se a Gamma API pagina além de 1.000 eventos |
| `pr_h6` não nulo | ≥ 70% | Mercados de mapa podem ser criados < 6 h antes. Registrar a fração; H1 usa só onde existe |
| `pr_open` | ~100% | Histórico vazio: a API pode ter recusado `fidelity=10` em 47 h; reduzir `HISTORY_BEFORE_S` |
| Mediana de `draft_window_s` | 5–20 min | **Negativa ou > 40 min:** o `start_time` do OpenDota não é o início do draft, ou o `decided_ts` está errado. O E4 descarta linhas fora de 2–40 min, mas se a maioria cair fora, registre que o E4 é inconclusivo |
| `pr_pre_draft` / `pr_horn` | ≥ 60% | Sem histórico fino perto do jogo; conferir a janela de 1 min |
| `p_model_predraft` | igual a `p_model` | Bug no OOS multi-modelo |

Conferência manual recomendada: escolha 3 partidas conhecidas, abra o VOD/Liquipedia e confira se
`start_time` ≈ início do draft e `horn_est` ≈ horário do horn (±3 min).

---

## 5. Fase de exploração (≈5–10 min)

```powershell
.venv\Scripts\python.exe scripts\run_research.py --phase exploration
```

**Saídas:** `reports\research\research_exploration.json` e `reports\research\RESUMO_exploration.md`.

**Como ler:**
* Tabela de hipóteses: `p Holm ≤ 0,05` → status **candidata**; o resto é "não significativa" ou
  "sem dados" (com o motivo).
* `secondary.e1_horizons`: se o ΔLL do modelo pré-draft piora à medida que o horizonte se aproxima de
  T0, o preço cedo é menos eficiente, mesmo que H1 não passe.
* `primary.H1b.raw_clv` e `placebo_mean_clv`: placebo com CLV positivo = **o preço cedo reverte à
  média** (achado por si só); só o excesso do modelo sobre o placebo é informação do modelo.
* `secondary.e4_sensitivity`: se γ só aparece com `pr_horn_m0` e some com `m120`/`m600`, o efeito é
  artefato de timing.
* `extras.blend_extended`: coeficientes do H6 (`model_x_conf`) e do termo de stand-in.

**Depois:**
1. Preencha a seção 6 do [plano](PLANO_PESQUISA_E1_E9.md) (coluna Exploração).
2. Faça commit de `reports/research/research_exploration.json` + `RESUMO_exploration.md` + plano
   atualizado. O commit registra as candidatas **antes** da confirmação.
3. Atualize o status das tasks para `validada`.

---

## 6. Fase de confirmação (≥ 2 meses depois)

Espere o conjunto de confirmação (mapas com `start_time ≥ 2026-12-03`) ter **≥ 300 mapas** (~2 meses a
~140 mapas/mês). Depois:

```powershell
.venv\Scripts\python.exe scripts\backtest_polymarket_history.py --pages 60
```

```powershell
.venv\Scripts\python.exe scripts\run_research.py --phase confirmation
```

**Saída:** `RESUMO_confirmation.md` com o veredito de cada candidata: **confirmada** só se tiver a mesma
direção e p < 0,05 no holdout. Preencha a coluna Confirmação do plano e faça commit.

Se não houver candidatas na exploração, a confirmação é vazia. O resultado negativo também é
resultado: registre-o e não reabra a hipótese com outro recorte.

---

## 7. O que fazer com cada resultado confirmado

Tudo vai primeiro para **paper trading**, nunca direto para dinheiro real.

| Hipótese confirmada | Ação |
|---|---|
| H1 / H1b | Estratégia de entrada cedo (T−6h) com o modelo pré-draft, em paper trading, medindo CLV ao vivo |
| Placebo com CLV > 0 (sem H1b) | O preço cedo reverte à média; investigar estratégia de reversão *sem* o modelo |
| H3 | Flag de stand-in no worker: penalizar o lado com jogador fora do núcleo, ou só operar nesses mapas |
| H4 | Investir no E9 (pares de heróis) e numa janela de operação pós-draft |
| H6 | Operar só quando os dois times têm RD baixo (cobertura alta) |
| H7 | Monitor de incoerência série × mapa em paper trading |
| H8 | `patch_rd_bump` em produção e atenção extra às duas primeiras semanas de patch |
| Nenhuma | Manter o paper trading atual sem dinheiro; priorizar coleta de dados (escalações ao vivo, notícias de roster) |

Para mudar o Glicko de produção (ex.: `patch_rd_bump`, `rd_growth_per_day`), retreine com os
parâmetros escolhidos. Hoje o `pro_model train` usa os defaults do `GlickoTracker`; passar parâmetros
exige um pequeno ajuste no `train_production_model`, a ser feito numa task própria se algum resultado
justificar.

---

## 8. Problemas conhecidos

| Sintoma | Causa provável | Ação |
|---|---|---|
| `InconsistentVersionWarning` ao carregar o modelo | sklearn ≠ 1.8.0 | Instalar 1.8.0 ou retreinar com `python -m src.model.pro_model train` |
| Backtest lento ou com muitos históricos vazios | Limite de taxa do CLOB | Rodar com menos `--pages` em lotes, usando `--since` |
| `research_exploration.json` faltando na confirmação | Exploração não rodou | Rodar a seção 5 primeiro |
| H4 "menos de 50 mapas com preços de draft" | `draft_window_s` fora de 2–40 min | Ver checagem 4.1; registrar E4 como inconclusivo |
| H7 "menos de 40 séries" | Poucos mercados `series_winner` com histórico | Registrar; repetir quando houver mais séries |
