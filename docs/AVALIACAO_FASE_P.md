# Avaliação da fase P: previsão do vencedor a partir do draft

Data: 2026-12-05 · Commit avaliado: `97daa81` (execução de P1, P4, D1–D3, D5–D7, D9 e do teste final)

Plano e pré-registro: [`PLANO_PREDICAO_DRAFT.md`](PLANO_PREDICAO_DRAFT.md) · Resultado bruto:
[`reports/draft/RESUMO_draft.md`](../reports/draft/RESUMO_draft.md) e `reports/draft/*.json`.

Os números por corte (tier, mapa da série, idade do patch, Polymarket) vêm dos JSONs `d*_dev.json` e
`final_final.json`. A checagem do piso de ruído do ECE (seção 5) é pós-hoc e não estava pré-registrada.

---

## 1. Resumo em uma frase

**A fase P não atingiu a meta.** Nenhuma das 37 variantes passou na regra de manter, e o ganho do draft no
teste final foi de 0,0072 contra a meta de 0,008. Esse ganho vem da configuração atual: a candidata acrescentou
0,00006. **O `pro_model` de produção não será retreinado**, como manda a seção 6 do plano.

## 2. Teste final congelado (set–dez/2026, rodado uma vez)

`FINAL_LOCK.json`: hash `4be2aca3…`, sem `--force`.

| Modelo | n | LL | AUC | ECE |
|---|---|---|---|---|
| Linha de base (configuração atual) | 1.512 | 0,63047 | 0,698 | 0,0247 |
| Candidata `D9:recency_365` | 1.512 | 0,63041 | 0,698 | 0,0254 |
| Pré-draft (`D1:predraft`) | 1.512 | 0,63771 | 0,685 | 0,0295 |

* **Ganho do draft** = LL(pré-draft) − LL(modelo): **0,0072**, IC95 [0,0017; 0,0125], na linha de base, e
  0,0073 na candidata. **A meta de 0,008 não foi atingida.**
* A candidata contra a linha de base: ΔLL −0,00006, IC95 [−0,0015; +0,0014]. Não é possível distinguir uma
  da outra.
* **Poder do teste:** o plano previa ~4.500 partidas, mas vieram **1.512**. O volume de partidas pro no banco
  caiu: o patch 7.41 teve ~900 partidas por mês, contra ~2.300 nos patches anteriores. O teste final ficou com
  cerca de 1/3 do poder planejado.
* O teste final não teve partidas `premium`. Teve 30 em `tier=other` e só 150 na faixa de 0–14 dias de patch.
* O ganho do draft no teste final (0,0072) é coerente com o do desenvolvimento (0,0054): o IC cobre os dois
  valores.

## 3. Resultados por experimento (desenvolvimento, 47.836 partidas, 31 dobras até 2026-08)

Linha de base: LL 0,64295, AUC 0,670, ECE 0,0081. ΔLL = variante − linha de base; negativo é melhor.

### 3.1 D1: decomposição (referência)

| Ablação | ΔLL | IC95 |
|---|---|---|
| Só Glicko | +0,0095 | [+0,0080; +0,0110] |
| Pré-draft (sem nada do draft) | **+0,0054** | [+0,0045; +0,0064] |
| Pré-draft + one-hot de heróis | +0,0035 | [+0,0029; +0,0042] |
| Sem familiaridade | **+0,0025** | [+0,0020; +0,0030] |
| Sem meta | +0,0011 | [+0,0006; +0,0015] |
| Sem one-hot (`dense`) | +0,0005 | [+0,0001; +0,0010] |

* **O draft vale 0,0054** no desenvolvimento. A familiaridade é o bloco mais forte, a meta vem em segundo e
  a identidade dos heróis acrescenta pouco. Os blocos se sobrepõem, então não somam.
* **O draft vale mais no início do patch.** Sem o draft, o modelo perde 0,0088 nos primeiros 14 dias e 0,0049
  depois de 45 dias.
* **Premium:** quase toda ablação que tira parte do draft *melhora* o premium, de −0,0023 a −0,0048 (n=410, IC
  cobre o 0). A exceção é tirar a meta (+0,0014).
  Isso confirma o sinal visto antes: no topo, o draft como representado hoje não ajuda.

### 3.2 D2: familiaridade v2. Hipótese refutada

| Variante | ΔLL | IC95 |
|---|---|---|
| Meia-vida de 90 dias | +0,0016 | [+0,0013; +0,0018] |
| Meia-vida de 180 dias | +0,0009 | [+0,0008; +0,0011] |
| Meia-vida de 365 dias | +0,0006 | [+0,0005; +0,0007] |
| Peso 2 no patch atual | +0,0005 | [+0,0004; +0,0007] |
| Negação por ban | −0,0001 | [−0,0005; +0,0003] |
| Combinação | +0,0012 | [+0,0008; +0,0017] |

* **Dar decaimento à familiaridade piora o modelo, e piora mais quanto mais curta a meia-vida.** Dar mais peso
  ao patch atual também piora. A familiaridade funciona como um traço de longo prazo: a profundidade do pool de
  heróis do jogador, não a forma recente dele. A contagem de todos os tempos, sem decaimento, continua sendo a
  melhor opção.
* **A negação por ban inverte de sinal com o mapa:** −0,0012 no jogo 1 e +0,0015 no jogo 2, os dois com IC que
  exclui o 0. Uma explicação possível é que, no jogo 2, os bans reagem ao que aconteceu no jogo 1 e carregam
  outra informação. A leitura é post hoc e não foi testada.

### 3.3 D3: meta com estimativa hierárquica. Efeito nulo

As 6 variantes (patch anterior com c = 0,5 e 0,8; pubs com k = 500 e 2.000; meta plana com k = 10 e 40)
ficaram entre +0,00001 e +0,0001, inclusive nos primeiros 14 dias do patch. O bloco de meta inteiro vale só
0,0011 (D1), então havia pouca margem para ganho.

* **Desvio:** o plano pedia pubs com rank tier ≥ 80 (Immortal). Todas as partidas coletadas têm
  `avg_rank_tier` = 75 (Divine 5): 1,1 milhão de partidas, patches 58–61 (`pubs_coverage.json`). O teto de 75
  parece vir da própria OpenDota.

### 3.4 D5: interações com força compartilhada. Inconclusivo por desenho

| Variante | ΔLL | IC95 |
|---|---|---|
| FM posto 4 / 8 / 16 | +0,0034 / +0,0040 / +0,0032 | todos com IC > 0 |
| FM posto 8 com regularização | +0,0040 | [+0,0031; +0,0048] |
| FM posto 8 com pré-treino em pubs | +0,0041 | [+0,0032; +0,0049] |
| LR + contagem de pares | **−0,00026** | [−0,0005; −0,00003] |

* **O FM perde mais do que o one-hot inteiro vale** (+0,004 contra +0,0005 de tirar o one-hot). Então o problema
  não está nos termos de herói. O FM estima pior o **bloco denso** (Glicko, familiaridade, meta), que nele é
  treinado com Adam, L2 de 1e-4 e parada antecipada nos últimos 10% do treino, contra a LR com C = 1.
* **Isso não mostra que sinergias e counters não ajudam.** O teste justo é o FM aprender só os termos de herói,
  com o logit da LR como offset fixo.
* A contagem de pares melhora o modelo de forma significativa, mas o ganho fica 4× abaixo do limiar da regra.

### 3.5 D6 e D7: nulos

* **D6:** composição, tempo e estilo ficaram entre −0,00001 e +0,0002, todos com IC cobrindo o 0. O HGB com
  essas features piora 0,0025.
* **D7:** ordem do draft, lado por patch e counter do último pick ficaram entre −0,00002 e +0,0002. No premium,
  o counter do último pick piora 0,0012 (IC > 0).

### 3.6 D9: pesos, regularização e classe de modelo

| Variante | ΔLL | IC95 | Polymarket |
|---|---|---|---|
| Peso do `community` 0,25 | −0,00001 | [−0,00004; +0,00002] | −0,00002 |
| Peso do `community` 1,0 | +0,00004 | [+0,00002; +0,00006] | +0,00015 |
| **Peso por recência (meia-vida de 365 dias)** | **−0,00027** | [−0,00043; −0,00012] | **+0,00075** (IC > 0) |
| `c_hero` 0,001 | +0,00003 | [−0,00018; +0,00025] | +0,00035 |
| `c_hero` 0,010 | +0,00064 | [+0,00035; +0,00093] | +0,00032 |
| HGB nas features densas | +0,0026 | [+0,0017; +0,0035] | +0,0053 |

* A regularização atual (`c_hero` = 0,003; `community` = 0,5) já é a melhor. **A LR continua sendo a classe
  de modelo certa:** o HGB piora em todos os experimentos.
* O peso por recência foi a melhor variante significativa, mas piorou o recorte Polymarket e não se confirmou
  no teste final.

## 4. Disponibilidade de dados (P1)

| Campo | Banco | OpenDota (amostra de 30) | Steam ao vivo | Consequência |
|---|---|---|---|---|
| Ordem do draft | sim (`draft_events.order`, 100%) | 100% | **não** | D7 não seria usável em produção, e de qualquer forma deu nulo |
| Bans | sim (média de 13,8 por partida) | 100% | sim | Usável ao vivo |
| Posição (`lane_role`, `lane`, `is_roaming`) | **não** | 100% | não informado | D4 exige mudar a ingestão; ao vivo, a posição viria do histórico do jogador |
| Faceta (`hero_variant`) | **não** | 100% | **não** | D8 funcionaria só fora do ao vivo e não serve para produção |
| Contas dos jogadores | sim (99,6%) | — | sim | Base da familiaridade |
| Patches de letra | **não**: `patch_ref` só tem os patches principais (7.41 durou 8 meses) | — | — | Ficou sem tratar |

A mesma tabela foi registrada na seção 6.2 do plano.

## 5. Desvios do protocolo e problemas encontrados

1. **A candidata do teste final não passava na regra de manter.** `final_config.json` registra o motivo: ela
   foi a melhor variante significativa. Isso não muda a decisão, porque a meta é medida pelo ganho do draft e
   a linha de base foi avaliada junto.
2. **O teste final teve 1/3 do tamanho previsto** (seção 2).
3. **O ECE do teste final (0,0247) é ruído, não deriva.** Uma simulação pós-hoc de um modelo perfeitamente
   calibrado, com a mesma dispersão de previsões e 10 faixas de largura igual, dá ECE médio de **0,026** (p95
   0,040) com n = 1.512 e de 0,0044 (p95 0,0067) com n = 47.836. O ECE do desenvolvimento (0,0081) está um pouco
   acima desse piso.
4. **Corte por tier incompleto:** nenhuma partida `community` entrou na avaliação (`tier=other` n = 0 no
   desenvolvimento). As partidas `community` só entram no treino, então o corte `community` do protocolo não
   foi reportado.
5. **Pubs com rank 75, não ≥ 80** (seção 3.3).
6. **D4 e D8 não foram rodados**, por falta dos campos no banco (seção 4).
7. **Acentos quebrados:** os campos `title` e `note` dos JSONs saíram com dupla codificação (por exemplo
   `AblaÃ§Ã£o`), provavelmente por gravação em cp1252 no Windows. O `RESUMO_draft.md` está correto.

## 6. Leitura

* **Com as ideias baratas, o draft parece ter chegado ao limite.** Familiaridade v2, meta hierárquica,
  composição, tempo, ordem e lado não acrescentaram nada mensurável. Com ~48 mil partidas, um efeito de 0,001
  seria detectado.
* **O que o draft vale está na familiaridade, um dado sobre os jogadores.** O que se sabe dos heróis em si
  (meta e identidade) vale ~0,001–0,002, e nenhuma das representações testadas aumentou isso.
* **Restam duas frentes com chance real**, ambas testáveis só no desenvolvimento, porque o teste final está
  travado:
  1. **D4, posição e duelos de rota.** Exige ingerir `lane_role` da OpenDota. É a única ideia de alto potencial
     da seção 2 do plano que ainda não foi testada.
  2. **D5 refeito como residual:** o logit da LR como offset fixo, e o FM aprendendo só os termos de herói.
* **A frente da negação por ban por mapa** (só no jogo 1, ou com interação com o número do mapa) é post hoc.
  Se for testada, precisa ser tratada como hipótese nova e entrar no limite de variantes.
* **Um próximo teste final** precisa de um período novo, que ainda não exista. O holdout de mercado
  (≥ 2026-12-03) já está reservado, e com ~500 partidas pro por mês o poder será baixo.

## 7. Decisões

| # | Decisão |
|---|---|
| 1 | Não retreinar o `pro_model` com nenhuma variante: a meta da seção 4 não foi atingida |
| 2 | Manter a familiaridade com contagem de todos os tempos, sem decaimento e sem peso de patch |
| 3 | Descartar D3, D6, D7 e as variantes de D9 testadas. A LR continua sendo a classe de modelo |
| 4 | Tratar D5 como inconclusivo, não como negativo |
| 5 | Seguir com D4 e com D5 residual depende do OK do dono do projeto (D4 exige mudar a ingestão) |

LGPD: a familiaridade usa `account_id` de jogadores (dado pessoal pseudonimizado) só em memória, e os relatórios
saem agregados. Caso o seu projeto envolva dados pessoais ou dados pessoais sensíveis, comunique ao time de
Segurança da Informação através do e-mail seginfo@gcb.com.br.
