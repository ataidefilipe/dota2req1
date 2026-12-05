# Avaliação da exploração E1–E9 — segunda rodada dos especialistas

Data: 2026-12-03 · Commit avaliado: `c5154fc` (resultados da fase de exploração com dados reais)

Plano e pré-registro: [`PLANO_PESQUISA_E1_E9.md`](PLANO_PESQUISA_E1_E9.md) · Tasks:
[`TASKS_PESQUISA_T10_T20.md`](TASKS_PESQUISA_T10_T20.md) · Resultado bruto:
[`reports/research/RESUMO_exploration.md`](../reports/research/RESUMO_exploration.md)

Checagens de robustez (pós-hoc, **não pré-registradas**):
[`scripts/research_robustness.py`](../scripts/research_robustness.py) →
[`reports/research/robustness_exploration.json`](../reports/research/robustness_exploration.json).
Para reproduzir: `python scripts/research_robustness.py`. O script lê só a fase de exploração
(`start_time` < 2026-12-03). O holdout nunca é lido.

---

## 1. Resumo em uma frase

As duas candidatas (H1b e H4) são reais **no período em que o mercado era ilíquido** (out/2025–jun/2026)
e **desaparecem no regime atual** (desde jul/2026; o volume total por mapa, que inclui o in-play, ficou
~75× maior). Hoje o modelo
não tem vantagem detectável sobre a Polymarket nos momentos testados (T−6h, horn). Sobra uma frente
ainda não testada de verdade: o **mercado cedo** (abertura e T−24h). Lá o sinal histórico é grande, mas
provavelmente vem de preços que não podiam ser executados.

## 2. O que o commit trouxe

Exploração sobre **1.920 mapas / 942 eventos / 807 séries**, de out/2025 a 2026-12-02:

| ID | Estatística | IC95 | p Holm | Status |
|---|---|---|---|---|
| H1 | ΔLL modelo − preço em T−6h = −0,0013 | [−0,013; +0,010] | 1,00 | nula |
| **H1b** | CLV − placebo = **+2,19 pp** (n=316 entradas) | [+1,0; +3,4] pp | **0,014** | candidata |
| H3 | resíduo do lado com stand-in = −4,7 pp (n=141) | [−12,3; +2,4] pp | 0,51 | nula |
| **H4** | γ (draft além do preço no horn) = **+0,64** | [+0,24; +1,05] | **0,018** | candidata |
| H6 | coeficiente modelo × confiança = −0,085 | [−0,23; +0,05] | 1,00 | nula |
| H7 | implícito do mapa 1 na série = −0,05 | [−0,24; +0,25] | 1,00 | nula |
| H8 | ΔLL cedo − tarde no patch = +0,002 | [−0,027; +0,032] | 1,00 | nula |

Outros números:
* Mercado vs. modelo em T0: LL **0,6360 vs. 0,6468**, ΔLL +0,0108 [+0,0019; +0,0200]. O mercado continua
  melhor. Desde jul/2026: 0,6242 vs. 0,6387.
* Blend: o coeficiente do modelo agora é positivo com IC que exclui 0 (0,40 [0,15; 0,61]). O ganho fora
  da amostra, porém, é −0,0014 [−0,0062; +0,0036], ou seja, não significativo. O modelo tem um pouco de
  informação que o preço não tem, mas pouca demais para medir fora da amostra.
* E5: no subconjunto de times da Polymarket, `pro_lr_full` tem AUC 0,645 e LL 0,659 (no global: 0,674 e
  0,641). Os heróis acrescentam só ~0,002 de LL sobre o pré-draft.
* E8: o Glicko ajustado usa `patch_rd_bump = 0`, então o patch não ajuda. E9: pares de heróis mudam o LL
  em −0,0003, irrelevante.

## 3. Checagens de robustez (pós-hoc)

### 3.1 H4 — informação de draft não precificada

| Checagem | γ | IC95 |
|---|---|---|
| Base (reproduz o pré-registro) | 0,64 | [0,25; 1,10] |
| + logit do modelo pré-draft como controle | 0,68 | [0,25; 1,15] |
| + logit do preço pré-draft como controle | 0,65 | [0,23; 1,09] |
| Só mapas em que o preço se moveu no draft (96%) | 0,68 | — |
| Margem do horn 0 / 120 / 600 s | 0,61 / 0,58 / 0,70 | todos > 0 |

Até aqui o sinal é robusto. Não é a força geral do modelo, não é preço parado e não é erro de timing.

**Mas o sinal depende do regime:**

| Trimestre | Mapas | Volume mediano (USD) | γ | IC95 |
|---|---|---|---|---|
| 2025Q4 | 191 | 49 mil | +0,54 | [−0,97; +2,20] |
| 2026Q1 | 478 | 7 mil | **+1,17** | [+0,40; +1,98] |
| 2026Q2 | 461 | 157 mil | **+1,19** | [+0,31; +1,99] |
| 2026Q3 | 358 | 561 mil | +0,14 | [−0,92; +1,09] |
| 2026Q4 | 350 | 553 mil | −0,04 | [−0,88; +0,85] |

| Regime | γ | Metade de menor volume | Metade de maior volume |
|---|---|---|---|
| Antes de jul/2026 (mediana 58 mil) | **+1,06** [0,51; 1,65] | +1,15 | +1,03 |
| Desde jul/2026 (mediana 555 mil) | **+0,04** [−0,61; +0,64] | +0,34 | −0,30 |

> **Atenção, correção feita no mesmo dia:** `volume_usd` é o volume **total** do mercado, inclusive
> durante o jogo. Não é a liquidez disponível na hora da entrada, e depende de como o jogo se desenrolou:
> desde jul/2026, o log-loss do mercado no tercil de maior volume é **0,718**, pior que cara ou coroa,
> contra 0,521 no de menor volume. Jogos com virada atraem volume. Por isso, **os cortes por volume dentro
> de um período estão contaminados pelo resultado e não sustentam conclusão nenhuma.** Vale só o corte
> por data. O crescimento do volume entre trimestres indica que o mercado cresceu, mas não prova que a
> liquidez pré-jogo cresceu na mesma proporção.

Simulação honesta de trade: γ ajustado na primeira metade do tempo e aplicado na segunda, com entrada no
preço histórico do horn. Com edge ≥ 5 pp foram 317 apostas e ROI de +10% ± 12% sem custos, +5,6% com
2 pp de custo por lado. Não é significativo, e a segunda metade ainda mistura os dois regimes.

### 3.2 H1b / E1 — CLV por horizonte de entrada (já descontado o placebo)

| Entrada | Antes de jul/2026: CLV líquido (n) | Desde jul/2026: CLV líquido (n) | ROI no preço de entrada, desde jul/2026 |
|---|---|---|---|
| abertura | +9,8 pp (407) | +13,3 pp (231) | +23,5% |
| T−24h | +8,6 pp (64) | +12,1 pp (72) | +17,0% |
| **T−6h** (H1b) | **+2,5 pp** (210) | **+1,3 pp** [0,3; 2,4] (106) | **−1,2%** |
| T−1h | +1,0 pp (201) | +0,45 pp [−0,3; +1,4] (100) | −4,3% |

O preço de abertura é um placeholder. Fração de mapas G1 com preço a ≤ 0,5 pp de 0,50:

| Horizonte | Antes de jul/2026 | Desde jul/2026 |
|---|---|---|
| abertura | **57%** | **39%** |
| T−24h | 10% | 6% |
| T−6h | 4% | 0% |

Proxy de vazamento: um dos times jogou outro mapa listado na Polymarket que terminou entre a entrada e T0.
O modelo conhece esse resultado; o preço de entrada, não. Esse proxy **não explica** o CLV cedo: as
entradas sem a flag têm CLV igual ou maior. É, porém, um limite inferior, porque só enxerga mapas da
Polymarket; o banco tem todos os jogos, e o modelo também sabe o lineup real.

### 3.3 Poder estatístico da confirmação pré-registrada (holdout ≥ 300 mapas, ~138 mapas/mês)

| Hipótese / efeito suposto | Poder com 300 mapas | Mapas para 80% de poder |
|---|---|---|
| H4, γ = 0,64 (exploração) | 35% | ~1.200 (~9 meses) |
| H4, γ = 0,35 | 17% | ~4.000 (~29 meses) |
| H4, γ = 0,04 (regime atual) | 6% | inviável |
| H1b, +2,2 pp (exploração) | 42% | ~880 (~6 meses) |
| H1b, +1,3 pp (regime atual) | 21% | ~2.500 (~18 meses) |

---

## 4. Discussão entre os especialistas

**ML:** Começo pelo processo, porque ele funcionou. Pré-registramos 7 hipóteses, aplicamos Holm e duas
sobreviveram. Depois as checagens de robustez mostraram que o efeito médio da exploração mistura dois
regimes. Faço uma ressalva: o corte em jul/2026 eu escolhi olhando os dados, ao ver o volume saltar entre
Q2 e Q3. Então "o efeito sumiu no regime atual" também é pós-hoc. Mesmo assim, o padrão trimestral é
monótono e coerente nas duas candidatas: γ vai de 1,2 para 0,1 e depois −0,04, e o CLV em T−6h cai de
2,5 para 1,3 pp. Para decidir, a estimativa que importa é a do regime atual, e ela é praticamente zero
para H4.

**Polymarket:** Para mim, isso é a assinatura clássica de market makers profissionais chegando. O volume
mediano por mapa foi de 7 mil dólares no Q1 para 555 mil no Q3–Q4. É volume total, com in-play, mas
indica que o mercado cresceu muito. Num mercado desse tamanho, alguém olha o draft e reprecifica em
segundos. O γ de 1,2 no Q1 existia porque quase ninguém estava
olhando, e também ninguém conseguia operar volume. Outro ponto: o preço histórico da API de preços não é
um preço executável. Num livro vazio ele mostra 0,50. A abertura ser 0,50 em 39–57% dos mapas é a prova
disso.

**Dota:** Faz sentido do lado do jogo também. Draft é a parte mais "legível" do Dota pré-jogo: qualquer
apostador sério tem ferramenta de winrate de heróis. No walk-forward, o draft acrescenta só ~0,002 de LL
sobre o modelo pré-draft no subconjunto da Polymarket. Ou seja, o draft importa pouco em média, e o mercado
aprendeu a precificar esse pouco. O que sobrou de "conhecimento de Dota" que o mercado talvez não tenha
são coisas antes do mercado ficar líquido: troca de roster, forma recente, stand-in. O H3 apontou na
direção certa (−4,7 pp para o lado com stand-in), mas com n=141 não passa de ruído.

**ML:** Ninguém viu ainda o mercado cedo. O CLV líquido na abertura e em T−24h é de 12–13 pp, ainda maior
no regime recente, e o placebo dá ~0. Mas eu não acredito nesse número, por três razões:
1. o preço de abertura é placeholder, então "CLV" ali só quer dizer que o modelo sabe quem é o favorito;
   qualquer ranking público faria o mesmo;
2. o modelo sabe coisas que não sabia em T−24h: lineup real e resultados de jogos que terminaram entre a
   entrada e o T0. O proxy de vazamento não explicou o efeito, mas é parcial;
3. ROI de +17% a +23% com esse n seria um achado extraordinário, e achado extraordinário costuma ser
   artefato.

**Polymarket:** Concordo com o ceticismo, mas é a única frente que vale testar, e dá para testar barato e
direito. Há duas perguntas. Primeira: alguém **negociou** de fato a esses preços? Os trades históricos
públicos por mercado respondem isso; é preciso confirmar o endpoint e os limites na documentação oficial.
Se houve volume negociado antes de T−6h a preços bem piores que o fechamento, havia contraparte real.
Segunda: qual era o spread e a profundidade? Isso só um logger de order book ao vivo responde. Mesmo que
exista vantagem, a capacidade é pequena, porque o mercado cedo tem pouca liquidez, e a estratégia natural
vira **market making**: colocar ordens limitadas em torno do preço justo do modelo. Aí entra a seleção
adversa: suas ordens são executadas mais quando você está errado. Só dá para medir isso com fills reais ou
simulados a partir do livro.

**Dota:** Sobre o vazamento: em fase de grupos, um time joga 2–3 séries por dia e às vezes torneios
seguidos. Em T−24h o modelo "já viu" os jogos de ontem e de hoje cedo, e o mercado na hora da entrada não
tinha visto. Antes de falar em vantagem no mercado cedo, as features precisam ser recalculadas **na data
da entrada**: ratings só com jogos terminados antes dela, e o lineup como o último conhecido.

**ML:** Sobre a confirmação: o pré-registro pede ≥ 300 mapas no holdout. Com o efeito do regime atual, isso
tem 6–21% de poder; um "não confirmou" não diria nada e um "confirmou" seria sorte. Proponho uma emenda,
**feita hoje, antes de qualquer dado do holdout existir** (o holdout começa em 2026-12-03, ou seja, tem
zero mapas). A confirmação de H1b e H4 continua rodando, mas passa a ser descritiva. A decisão de operar
exige efeito no regime atual **e** evidência de execução. Também recomendo parar de investir em acurácia
do modelo pré-jogo para trading. E5, E8 e E9 mostram ganhos de 0,0003–0,002 de LL, e a distância para o
mercado em T0 é de 0,011–0,015.

**Polymarket:** Mais um ponto antes de qualquer centavo: confirmar a tabela de taxas atual da Polymarket
para mercados de esportes. Com um edge de 1,3 pp em T−6h, a soma de taxa e meio spread decide tudo.

**Dota:** Fica registrado que in-play não é caminho para nós. O conhecimento de Dota renderia mais
durante o jogo, mas a API da Steam e o stream têm minutos de atraso, e quem opera in-play vê antes.

### Consenso

| # | Decisão | Motivo |
|---|---|---|
| 1 | **Não operar com dinheiro real.** `use_for_trading` continua `false`. | Nenhuma vantagem no regime atual; ganho fora da amostra do blend é n.s. |
| 2 | H4 = **ineficiência histórica, extinta no regime atual**. Fica no holdout de forma passiva, sem desenvolvimento novo. | γ ≈ 0 desde jul/2026 (+0,04; IC95 [−0,61; +0,64]) |
| 3 | H1b em T−6h = **marginal**: +1,3 pp líquido, ROI ≈ 0, vazamento possível. Só reabrir se a execução medida mostrar meio spread mais taxa < 0,5 pp. | Custos provavelmente > edge |
| 4 | Nova frente única: **E10, mercado cedo (abertura → T−6h)**, com hipóteses e critério de parada pré-registrados **antes** de coletar dados de execução. | Único lugar com sinal grande; precisa provar execução e afastar vazamento |
| 5 | **Emenda ao pré-registro** (seção 5). | Confirmação de H1b/H4 com 300 mapas sem poder |
| 6 | **Regra de parada do projeto:** se E10 falhar no critério da seção 6, a linha "trading pré-jogo na Polymarket" é arquivada. O modelo continua útil como previsor, não como estratégia. | Evitar procurar padrões até achar um por acaso |

## 5. Emenda ao pré-registro (2026-12-03, holdout ainda vazio)

* A confirmação de **H1b** e **H4** roda como previsto (`run_research.py --phase confirmation`), mas o
  resultado passa a ser **descritivo**. Um p < 0,05 isolado não habilita operação.
* Para operar com qualquer uma delas é preciso, ao mesmo tempo:
  1. efeito na mesma direção no holdout;
  2. efeito medido só no regime atual (desde 2026-07-01) com IC95 que exclui 0;
  3. evidência de execução (E10a/E10b) com custo total (meio spread + taxa) menor que o edge médio.
* O corte de regime em **2026-07-01** fica registrado agora. Análises futuras não podem trocar o corte.

## 6. E10 — mercado cedo: hipóteses pré-registradas (antes de coletar trades e order book)

Escopo: mapas G1 com evento desde 2026-07-01. Entradas na abertura, em T−24h e em T−6h. Previsões do
modelo **as-of** a entrada (T22): ratings só com jogos terminados antes da entrada, lineup = último
conhecido.

| ID | Afirmação | Estatística | Critério |
|---|---|---|---|
| H10a | Houve contraparte real: antes de T−6h, foram negociados trades no lado que o modelo favorece a preço ≤ p_T0 − 3 pp | volume mediano por mapa (USD) desses trades | ≥ 200 USD/mapa em ≥ 30% dos mapas |
| H10b | CLV executável (preço de trade real ou best ask, em vez do preço histórico), com modelo as-of, maior que o placebo | média do CLV executável − placebo | IC95 por bootstrap por evento > 0 e média ≥ 1 pp |
| H10c | O CLV executável não vem de vazamento | CLV com modelo as-of − CLV com modelo atual | Se H10b só passa com o modelo atual, é vazamento |

**Critério de parada:** se H10a ou H10b falharem → arquivar a linha de trading pré-jogo (consenso 6).
Se passarem → paper trading ao vivo com o logger de order book (T23) por ≥ 8 semanas antes de qualquer
dinheiro real.

## 7. Tasks propostas (não implementadas)

| Task | O que | Onde roda | Depende de |
|---|---|---|---|
| **T21 — E10a: coletor de trades históricos** | Para cada mercado de mapa Dota: trades públicos (ts, lado, preço, tamanho) → `reports/research/trades/*.parquet`; análise de volume e VWAP antes de T−6h no lado do modelo; "CLV executável". Respeitar o rate limit; confirmar antes o endpoint na doc oficial. | Máquina com rede | — |
| **T22 — Features as-of a entrada** | `p_model_asof_{open,h24,h6}`: Glicko e jogador recalculados só com partidas terminadas antes do instante de entrada; lineup = última escalação conhecida do time. Mesmo walk-forward OOS. | Máquina com banco | — |
| **T23 — Logger de order book ao vivo (E10b)** | Worker (Railway) que, a cada 15 min, grava best bid/ask e profundidade até 5 pp de todos os mercados de mapa Dota abertos, mais a previsão as-of do modelo. Só leitura, sem ordens. | Railway | T22 para a previsão as-of |
| **T24 — Orquestração E10** | Hipóteses H10a–c em `preregistration.py`, análise em `src/research/early_market.py`, integração ao `run_research.py`, testes sintéticos e runbook. | Local (sem rede) | T21/T22 para rodar com dados reais |

Ordem sugerida: T24 e T22 primeiro (sem rede, testáveis com dados sintéticos), depois T21 na máquina com
rede. T23 só vale se T21 mostrar contraparte real (H10a).

> **Atualização (mesmo dia):** a revisão de premissas ampliou esta seção. A rota taker morre na taxa, então
> entram as frentes maker (E11), props (E12) e coerência série × mapa entre mapas (E13). As tasks passam a
> ser T21–T30, com pré-registro e ordem de execução em
> [`HANDOFF_EXECUCAO_E10_E13.md`](HANDOFF_EXECUCAO_E10_E13.md). O que vale é o que está lá.

## 8. Limites desta avaliação

* Todas as checagens da seção 3 são **pós-hoc**: orientam o próximo passo, não confirmam nada.
* O proxy de vazamento só enxerga mapas listados na Polymarket. O vazamento real (lineup e jogos fora da
  Polymarket) só será medido com T22.
* A simulação de trade usa o preço histórico, não o preço executável. Spread, profundidade e taxas não
  foram medidos. O ambiente corporativo bloqueia a Polymarket e a OpenDota, então nada disso pode ser
  coletado nesta máquina.
* Dados pessoais: o pipeline usa `account_id` de jogadores e histórico jogador × herói (LGPD). As saídas
  de pesquisa não gravam `account_id`. Caso o projeto envolva dados pessoais ou dados pessoais sensíveis,
  comunique ao time de Segurança da Informação através do e-mail seginfo@gcb.com.br.
