# Plano de Pesquisa E1–E9 — onde está (ou não) a vantagem contra a Polymarket

**Data:** 2026-12-03 · **Base:** commit `34b9e81` (modelo pro treinado em 55,6 mil partidas + backtest
real de 1.096 mapas da Polymarket) · **Tarefas:** [`TASKS_PESQUISA_T10_T20.md`](TASKS_PESQUISA_T10_T20.md) ·
**Como validar:** [`RUNBOOK_VALIDACAO_PESQUISA.md`](RUNBOOK_VALIDACAO_PESQUISA.md)

Este documento registra (1) o diagnóstico com dados reais, (2) a discussão entre as três perspectivas
(Dota, ML, mercados preditivos), (3) os experimentos escolhidos e (4) o **pré-registro** das hipóteses,
feito *antes* de olhar os dados que vão confirmá-las.

---

## 1. Ponto de partida (dados reais, fora da amostra)

### 1.1 Walk-forward (55.602 partidas, 35 dobras mensais, 49.348 avaliadas)

| Modelo | Log-loss | AUC | ECE |
|---|---|---|---|
| `pro_lr_full` | **0,6413** | **0,674** | 0,012 |
| `pro_lr_dense` | 0,6419 | 0,674 | 0,012 |
| `pro_hgb` | 0,6442 | 0,670 | 0,013 |
| `glicko_only` | 0,6507 | 0,657 | 0,016 |
| `elo_legacy_lr` | 0,6586 | 0,644 | 0,013 |

Tuning do Glicko: `rd_growth_per_day=5` (0,6527) melhor que o default 15 (0,6540).

### 1.2 Backtest contra a Polymarket (1.096 mapas, 538 eventos, abr–dez/2026)

| | Log-loss | Brier | AUC | Desvio das previsões |
|---|---|---|---|---|
| Mercado | **0,6373** | **0,2235** | **0,687** | 0,168 |
| Modelo (`pro_lr_full`, OOS) | 0,6455 | 0,2273 | 0,670 | 0,154 |

* ΔLL modelo − mercado = +0,0082, IC95 (bootstrap por evento) [−0,0033; +0,019].
* Blend `logit p = a·logit p_mkt + b·logit p_model + c`: b = 0,27, IC95 [−0,12; 0,66] → **inclui 0**;
  ganho fora da amostra +0,0046 (pior). `use_for_trading=false`.
* Correlação entre os logits de modelo e mercado: 0,86.

### 1.3 Diagnósticos adicionais (rodados em 2026-12-03, todos não significativos)

| Diagnóstico | Resultado | Leitura |
|---|---|---|
| Reação ao G1 | `logit P(G2) = 1,05·logit p_G2 + 0,02·(venceu G1)` | O mercado precifica o resultado do G1 corretamente; não há momentum explorável |
| Faixas de preço | ROI de comprar sempre cada faixa ∈ [−3,3%; +9,7%], todos com IC cruzando 0 | Sem viés favorito/azarão |
| Lado Radiant | mercado 48,7%, observado 49,9%, base histórica 51,8%; resíduo +1,2 pp, IC [−1,5; +4,0] | Talvez o preço ignore o lado; efeito < custo |
| Torneio | Δ(modelo−mercado) +0,0035 em torneios menores vs +0,0101 nos grandes | Direção esperada (menos liquidez), não significativo |
| Discordâncias ≥10 pp | 82% são o modelo apoiando o **azarão** do mercado; nelas o modelo perde (0,678 vs 0,655) | A discordância é falta de informação (compressão), não informação |
| Timing do preço | 51% dos preços de G1 são de depois do `start_time` (durante o draft) | Restringindo a preços anteriores ao início, o mercado segue melhor (0,6356 vs 0,6413) |
| Política simplificada | Fase 0 maker +3,7% [−6; +13]; taker −1,1% [−12; +10] | Nada significativo; a trava de lado reduziu azarões de 39% para 11% |

---

## 2. A discussão entre as três perspectivas

### 2.1 Diagnóstico de cada um

**ML.** O modelo perde do mercado por pouco, mas perde. O sinal mais revelador é que as grandes
discordâncias são o modelo "achatado" apostando no azarão: ele não sabe algo a mais, sabe a menos e
regride para 50%. Além disso, a avaliação global é estatisticamente fraca: com desvio ~0,19 por mapa na
diferença de log-loss, detectar um ganho de 0,005 exige ~5–6 mil mapas; chegam ~140 por mês.

**Mercados preditivos.** O mercado passou em todos os testes clássicos (reação a G1, viés de faixa,
torneio). O backtest, porém, mede um único instante — o preço na hora do jogo, quando o mercado está
mais eficiente. Em apostas esportivas, a vantagem costuma estar na linha de abertura, horas antes,
quando a liquidez é pequena. A métrica certa para vantagem é o *closing line value* (CLV): se o preço
andou a nosso favor até o fechamento. O CLV tem muito menos ruído que o resultado do jogo.

**Dota.** Heróis acrescentam 0,0006 de log-loss, o que mostra que uma regressão sobre presença de herói
não captura draft (lanes, sinergias, counters, banimento de heróis de assinatura). E a informação que a
cena tem e o modelo não tem está fora das partidas: stand-ins e trocas de roster anunciadas tarde, início
de patch, força relativa entre regiões, LAN vs online.

### 2.2 Onde discordaram e como resolveram

* **Draft (Dota) vs eficiência (Polymarket).** Draft é a informação mais observada (casters, analistas),
  e o intervalo entre último pick e horn é curto. *Decisão:* antes de investir em features de draft (E9),
  medir se o mercado reage devagar ao draft (E4). E9 fica condicionado ao E4.
* **Mais features vs mais dados (ML).** Sem amostra e sem métrica sensível, nenhuma feature nova pode ser
  provada. *Decisão:* E2 (amostra + holdout congelado) e E1 (CLV) vêm antes de tudo.
* **Avaliação inflada (ML).** O walk-forward mede em todas as partidas pro, mas a Polymarket opera
  tier 1; o AUC 0,674 pode estar inflado por confrontos fáceis. *Decisão:* E5 mede no subconjunto
  "tipo Polymarket" e testa peso maior para premium.
* **Mercados menores (Polymarket).** São menos eficientes, mas o spread come a vantagem e há risco de
  seleção adversa contra ordens maker. *Decisão:* entra como recorte descritivo, não como hipótese.

### 2.3 Consenso

1. Melhorar o log-loss global **não é ganho** se a melhora não for ortogonal ao preço. O critério é
   coeficiente do modelo no blend > 0 e CLV > 0 **num período que ninguém analisou** (holdout).
2. A partir de 2026-12-03 os dados novos são o conjunto de confirmação; cada hipótese é registrada
   antes (seção 4) e corrigida por comparações múltiplas (Holm).
3. A aposta mais promissora é **timing** (linha de abertura; informação de escalação/patch que chega
   atrasada ao preço), não sofisticação do modelo.
4. **Fora de cogitação:** trading ao vivo durante o jogo (quem vê a transmissão é mais rápido),
   modelos mais complexos para log-loss global, tuning de Kelly, dinheiro real.

---

## 3. Experimentos

| # | Experimento | Hipótese | Medida | Depende de | Task |
|---|---|---|---|---|---|
| **E2** | Amostra maior + holdout congelado | Pré-requisito estatístico | ≥2.000 mapas; dados ≥ 2026-12-03 intocados | — | T10, T11 |
| **E1** | Trajetória de preço e CLV | O preço horas antes é menos eficiente; o modelo pré-draft bate o preço de abertura | ΔLL vs preço em T−24h/−6h/−1h/−10min/T0; CLV das entradas | T11, T12 | T13 |
| **E3** | Stand-ins e mudança de roster | O mercado desconta pouco a escalação alterada | Resíduo (resultado − preço) do lado com jogador fora do núcleo | T14 | T14 |
| **E8** | Janela de patch novo | Nos primeiros 14 dias de patch o mercado erra mais e o modelo erra relativamente menos | Interação ΔLL × janela; Glicko com `patch_rd_bump` | T14 | T14 |
| **E5** | Avaliação no subconjunto Polymarket | O AUC global está inflado | Walk-forward restrito a times/tier da Polymarket; peso premium | T12 | T15 |
| **E6** | Blend com termos de incerteza | O modelo só informa quando conhece os dois times | Coeficiente de `logit p_model × confiança`, stand-in e lado no blend | T14 | T16 |
| **E4** | Velocidade de reação ao draft | O preço no horn não incorpora todo o efeito de draft do modelo | γ em `y ~ logit p_horn + γ·Δdraft` | T11, T12 | T17 |
| **E7** | Coerência série × mapa | O preço da série não bate com o implícito pelos mapas | Coeficiente do implícito no resultado da série | T11 | T18 |
| **E9** | Sinergias/counters past-only | Só se E4 der positivo | Ganho no blend (não no log-loss global) | E4 | T19 |

Detalhes de implementação de cada um estão nas tasks. Todos os experimentos são **offline**: leem
`reports/market_model_pairs.csv` (gerado pelo backtest) e o banco SQLite de partidas.

### 3.1 Por que essa ordem

1. **E2/E1** mudam a régua (mais amostra, CLV) e são baratos.
2. **E3/E8/E5** usam dados que já existem no banco.
3. **E6** combina os sinais de E3/E8 com a confiança do modelo num único teste.
4. **E4** decide se vale gastar com **E9**.
5. **E7** é independente e pode rodar a qualquer momento.

### 3.2 Poder estatístico (para não se enganar)

* Diferença de log-loss por mapa: desvio ≈ 0,19 → para detectar 0,005: ~5.800 mapas (2 erros padrão)
  ou ~8.900 (teste unilateral α=5% com poder 80%).
* Resíduo de preço (resultado − preço): desvio ≈ 0,47 → detectar −5 pp exige ~350 mapas *no subgrupo*.
  Stand-ins devem ser 5–10% dos mapas, então E3 só fica conclusivo com ≥3.500 mapas totais **ou** via CLV.
* CLV: movimento de preço T−6h→T0 tem desvio estimado ~0,05 → CLV médio de 1 pp fica detectável com
  ~100–200 entradas. É a métrica mais sensível do plano.

`src/research/stats.py::required_sample_size` calcula isso para qualquer efeito.

### 3.3 Armadilha descoberta ao testar o CLV: reversão à média

Nos testes sintéticos, um modelo **aleatório** teve CLV positivo e significativo. O motivo: se o preço
cedo tem ruído que some até o fechamento, qualquer regra que entra quando "o preço parece baixo em
relação ao modelo" seleciona preços que caíram por ruído e que depois voltam. Isso é uma ineficiência
do preço cedo, não informação do modelo. Por isso o H1b compara o CLV do modelo com o de **placebos**
(as previsões do modelo embaralhadas entre os mapas): só o excesso sobre o placebo conta como
informação do modelo. O CLV bruto e o do placebo continuam no relatório. Se o placebo tiver CLV
positivo com dados reais, isso já é um achado: o preço cedo reverte à média.

Ajustes de método feitos durante a implementação, antes de qualquer dado real ser analisado:
* H1b com placebo (acima);
* H6 com confiança padronizada (com a confiança crua, a interação fica quase colinear com
  `logit p_model` e o IC do coeficiente explode);
* E4 com preço "no horn" tomado 5 min após o horn estimado (conservador) e sensibilidade para 0, 2 e
  10 min, porque o mercado pode cruzar 0,99 antes do Ancient cair e o horn estimado sair cedo demais.

---

## 4. Pré-registro das hipóteses primárias

Registrado em 2026-12-03, antes de qualquer análise dos dados novos. **Família de 7 hipóteses
primárias, α = 0,05 família-wise com correção de Holm.** p-valores por bootstrap agrupado por evento
(unilateral quando a hipótese tem direção). Implementação: `src/research/preregistration.py`.

| ID | Experimento | Hipótese (H1) | Estatística | Direção |
|---|---|---|---|---|
| H1 | E1 | Em G1, o modelo pré-draft tem log-loss menor que o preço em T−6h | média de `LL_modelo − LL_preço_h6` | < 0 |
| H1b | E1 | Entradas em T−6h (edge ≥ 3 pp, modelo favorece o lado) têm CLV até T0 **maior que o de modelos placebo** (previsões do modelo embaralhadas entre mapas) | CLV médio do modelo − CLV médio do placebo; p de permutação (500 placebos) | > 0 |
| H3 | E3 | Para o lado com ≥1 jogador fora do núcleo, resultado − preço em T0 é negativo | média do resíduo orientado | < 0 |
| H4 | E4 | O efeito de draft do modelo prevê o resultado além do preço no horn | γ em `y ~ logit p_horn + γ·Δdraft` | > 0 |
| H6 | E6 | O coeficiente de `logit p_model × confiança` no blend é positivo (confiança = `1 − max_rd/350`, padronizada na amostra; blend também com termo de stand-in) | coeficiente | > 0 |
| H7 | E7 | O implícito pelo mapa 1 adiciona informação ao preço da série | coeficiente do implícito | ≠ 0 |
| H8 | E8 | ΔLL (modelo − mercado) é menor nos 14 primeiros dias de patch | diferença das médias (cedo − tarde) | < 0 |

**Regras de decisão**

1. *Exploração* (dados até 2026-12-02): rodar tudo, aplicar Holm. O que sobreviver vira candidato.
2. *Confirmação* (dados ≥ 2026-12-03, `--confirm`): só os candidatos; exige mesma direção e p < 0,05
   unilateral. Nada é ajustado olhando o holdout.
3. Confirmado → vira regra de **paper trading** (nunca dinheiro real direto), com o critério de go-live
   do [`PROCESSO_DE_AVALIACAO_E_RACIOCINIO.md`](PROCESSO_DE_AVALIACAO_E_RACIOCINIO.md).
4. Não confirmado → registrar o resultado negativo neste documento (seção 6) e não reabrir a hipótese
   com outro recorte.

**Análises secundárias (descritivas, sem correção, não decidem nada):** E5, viés de lado, recortes por
torneio/volume, ROI por faixa, E9 no log-loss global.

---

## 5. Restrições do ambiente

* A máquina de desenvolvimento não acessa OpenDota/Polymarket (filtro corporativo) nem tem o banco de
  partidas. Todo o código foi escrito e testado com dados sintéticos e mocks; a execução real segue o
  [runbook](RUNBOOK_VALIDACAO_PESQUISA.md) em outra máquina.
* Nada aqui altera o comportamento do worker em produção: novos parâmetros têm default neutro
  (`patch_rd_bump=0`, `use_hero_pairs=False`) e o blend estendido é gravado em `reports/research/`, não
  em `models/market_blend.json`.
* LGPD: E3 usa `account_id` de jogadores (dado pessoal pseudonimizado) para detectar stand-ins. Os
  relatórios gerados só trazem agregados, sem `account_id`.

---

## 6. Resultados

*(Exploração executada em 2026-12-03 sobre `1.920` mapas / `942` eventos / `807` séries de out/2025 a 2026-12-02, antes do holdout `≥ 2026-12-03`; ver [`reports/research/RESUMO_exploration.md`](../reports/research/RESUMO_exploration.md) e [`reports/research/research_exploration.json`](../reports/research/research_exploration.json).)*

| ID | Exploração (estatística, IC, p, p Holm) | Confirmação | Decisão |
|---|---|---|---|
| H1 | `−0.0013`, IC95 `[−0.0129; +0.0100]`, p `0.4013`, p Holm `1.0000` (`n=829`) *(em `open`: −0.0301; `h24`: −0.0374)* | — | não significativa |
| H1b | **`+0.0219`** (`raw +2.54 pp`, placebo `+0.35 pp`), IC95 `[+0.0102; +0.0336]`, p `0.0020`, **p Holm `0.0140`** (`n=316`) | *(pendente holdout ≥ 300 mapas)* | **candidata** |
| H3 | `−0.0473`, IC95 `[−0.1228; +0.0237]`, p `0.1024`, p Holm `0.5122` (`n=141`) | — | não significativa |
| H4 | **`+0.6434`**, IC95 `[+0.2366; +1.0535]`, p `0.0030`, **p Holm `0.0180`** (`n=1838`; estável em `m0/m120/m600`) | *(pendente holdout ≥ 300 mapas)* | **candidata** |
| H6 | `−0.0850`, IC95 `[−0.2300; +0.0533]`, p `0.8811`, p Holm `1.0000` (`n=1920`) | — | não significativa |
| H7 | `−0.0544`, IC95 `[−0.2384; +0.2495]`, p `0.5914`, p Holm `1.0000` (`n=807`) | — | não significativa |
| H8 | `+0.0019`, IC95 `[−0.0272; +0.0318]`, p `0.5422`, p Holm `1.0000` (`n=1920`) | — | não significativa |

**Notas da exploração (análises secundárias):**
* **E1 (horizontes G1):** o modelo pré-draft superou o preço de abertura (`open`, `n=928`, `ΔLL = −0.0301`, IC95 `[−0.0469; −0.0107]`) e `h24` (`n=260`, `ΔLL = −0.0374`, IC95 `[−0.0659; −0.0090]`); em `h6` empata e em `m10`/`t0` o preço supera o modelo.
* **E4 (sensibilidade do horn):** `γ` manteve-se positivo e significativo em `m0` (`0.6109`), `m120` (`0.5799`) e `m600` (`0.7017`), indicando que não é artefato de timing.
* **E5 (subconjunto Polymarket, `4.416` jogos):** `pro_lr_full` caiu de `0.674 / 0.6413` globais para `0.6455` AUC / `0.6589` log-loss (`--premium-weight 2`: `0.6588`), confirmando inflação do AUC global por ligas menores.
* **E8 (Glicko estendido):** melhor combinação `rd_growth_per_day=8.0`, `init_rd=250.0`, `patch_rd_bump=0.0` (`0.65236`).
* **E9 (pares de heróis):** `pro_lr_pairs` deu `0.6423` vs `0.6426` no walk-forward global (`49.348` jogos) e `oos_delta = −0.00186` vs `−0.00139` no blend, ainda sem significância OOS (`IC95 [−0.00671; +0.00303]`).

**Avaliação pós-exploração e emenda (2026-12-03, holdout ainda vazio):** ver
[`AVALIACAO_EXPLORACAO_E1_E9.md`](AVALIACAO_EXPLORACAO_E1_E9.md). Resumo: H1b e H4 existem só no regime
ilíquido (até jun/2026); desde 2026-07-01 (mercado ~75× maior em volume total, que inclui o in-play) o γ do H4 é `+0,04` e o
CLV líquido em T−6h é `+1,3 pp` com ROI ≈ 0. A confirmação de H1b/H4 passa a ser descritiva (seção 5 da
avaliação), e a única frente nova é o E10 (mercado cedo, com execução real e modelo as-of).
