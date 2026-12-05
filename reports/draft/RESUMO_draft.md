# Resumo dos experimentos de draft (fase P)

Gerado por `scripts/run_draft_experiments.py`. ΔLL = variante − linha de base (negativo = melhor), IC95 por bootstrap pareado por série. Regra de manter: ΔLL ≤ −0,001 com IC95 < 0, ΔECE ≤ 0,002 e premium não piora mais que 0,003.

## D1 (dev): Ablação: quanto do sinal vem de cada bloco

47836 partidas avaliadas em 31 dobras. Linha de base: LL 0.64295, AUC 0.67031, ECE 0.00808.

| Variante | LL | ΔLL | IC95 | ΔECE | Premium ΔLL | Polymarket ΔLL | Manter |
|---|---|---|---|---|---|---|---|
| glicko_only | 0.6524 | 0.009452 | [0.008039; 0.010994] | 0.01712 | -0.003501 | 0.007805 | não |
| predraft | 0.64835 | 0.005401 | [0.004466; 0.006351] | 0.00158 | -0.00376 | 0.002968 | não |
| predraft_heroes | 0.6465 | 0.003548 | [0.002893; 0.004233] | 0.00169 | -0.003799 | -3.1e-05 | não |
| no_comfort | 0.64544 | 0.00249 | [0.002024; 0.002955] | -0.00085 | -0.004827 | 0.000293 | não |
| no_meta | 0.64401 | 0.001055 | [0.000618; 0.001513] | 0.00181 | 0.001428 | -0.000102 | não |
| dense | 0.64345 | 0.000501 | [7.3e-05; 0.000953] | 0.00085 | -0.002327 | 0.001391 | não |

## D2 (dev): Familiaridade v2: meia-vida, peso do patch atual e bans que tiram conforto

47836 partidas avaliadas em 31 dobras. Linha de base: LL 0.64295, AUC 0.67031, ECE 0.00808.

| Variante | LL | ΔLL | IC95 | ΔECE | Premium ΔLL | Polymarket ΔLL | Manter |
|---|---|---|---|---|---|---|---|
| hl90 | 0.6445 | 0.001552 | [0.001291; 0.00182] | -0.0009 | -0.002664 | 0.00139 | não |
| hl180 | 0.64389 | 0.000943 | [0.00077; 0.001135] | -0.00028 | -0.000946 | 0.001073 | não |
| hl365 | 0.64355 | 0.000596 | [0.000478; 0.000727] | 0.00037 | 3e-06 | 0.000719 | não |
| patch_w2 | 0.64346 | 0.000504 | [0.000361; 0.000659] | 1e-05 | -0.001974 | 0.000339 | não |
| ban_denial | 0.64283 | -0.00012 | [-0.000521; 0.000298] | -0.0007 | -0.001382 | -0.000639 | não |
| combo | 0.64418 | 0.001227 | [0.000806; 0.001685] | -0.00036 | -0.003106 | 0.000744 | não |

## D3 (dev): Meta hierárquica: patch anterior e pubs de rank alto como ponto de partida

47836 partidas avaliadas em 31 dobras. Linha de base: LL 0.64295, AUC 0.67031, ECE 0.00808.

| Variante | LL | ΔLL | IC95 | ΔECE | Premium ΔLL | Polymarket ΔLL | Manter |
|---|---|---|---|---|---|---|---|
| hier_c05 | 0.64297 | 1.4e-05 | [-6.5e-05; 9.5e-05] | 0.00038 | -0.000104 | 4.9e-05 | não |
| hier_c08 | 0.64299 | 3.8e-05 | [-4.4e-05; 0.000126] | 0.00029 | 0.000309 | 0.000256 | não |
| hier_pubs_k2000 | 0.64296 | 1.2e-05 | [-6.5e-05; 9.3e-05] | 0.00039 | -0.00016 | -0.000103 | não |
| hier_pubs_k500 | 0.64298 | 2.7e-05 | [-5.2e-05; 0.000104] | 0.00028 | 0.00039 | 6.4e-05 | não |
| flat_k10 | 0.64306 | 0.000107 | [2.4e-05; 0.000188] | 0.00053 | -1.5e-05 | -6.3e-05 | não |
| flat_k40 | 0.64299 | 4.1e-05 | [-4.2e-05; 0.000124] | -0.00014 | 0.000156 | 0.000262 | não |

## D5 (dev): Interações com força compartilhada (factorization machine)

47836 partidas avaliadas em 31 dobras. Linha de base: LL 0.64295, AUC 0.67031, ECE 0.00808.

| Variante | LL | ΔLL | IC95 | ΔECE | Premium ΔLL | Polymarket ΔLL | Manter |
|---|---|---|---|---|---|---|---|
| fm_r4 | 0.6464 | 0.003449 | [0.002673; 0.004207] | -0.0009 | 0.005107 | 0.003292 | não |
| fm_r8 | 0.64698 | 0.004026 | [0.00316; 0.004831] | 0.00231 | 0.005105 | 0.004338 | não |
| fm_r16 | 0.64614 | 0.003187 | [0.002368; 0.003949] | 0.00069 | 0.005169 | 0.003252 | não |
| fm_r8_reg | 0.64694 | 0.003986 | [0.003137; 0.004772] | 0.00181 | 0.004832 | 0.003635 | não |
| fm_r8_pubs | 0.64702 | 0.00407 | [0.0032; 0.004886] | 0.00229 | 0.004928 | 0.004172 | não |
| lr_pair_counts | 0.64269 | -0.000261 | [-0.000506; -2.6e-05] | -5e-05 | -0.000945 | 0.0001 | não |

## D6 (dev): Composição, curva de tempo e encaixe com o estilo do time

47836 partidas avaliadas em 31 dobras. Linha de base: LL 0.64295, AUC 0.67031, ECE 0.00808.

| Variante | LL | ΔLL | IC95 | ΔECE | Premium ΔLL | Polymarket ΔLL | Manter |
|---|---|---|---|---|---|---|---|
| composition | 0.64317 | 0.000216 | [-3.1e-05; 0.000457] | -0.00057 | 0.000773 | 0.000203 | não |
| tempo | 0.64296 | 9e-06 | [-0.000271; 0.000292] | 0.00046 | -0.001003 | 0.000345 | não |
| tempo_style | 0.64294 | -1.4e-05 | [-0.0003; 0.000288] | -0.00066 | -0.000571 | 0.000167 | não |
| comp_tempo_style | 0.6431 | 0.000153 | [-0.000176; 0.000509] | 0.00035 | 4.4e-05 | 0.000162 | não |
| hgb_comp_tempo | 0.64544 | 0.002492 | [0.001562; 0.003421] | 0.00236 | 0.00105 | 0.004688 | não |

## D7 (dev): Ordem do draft, lado por patch e counter do último pick

47836 partidas avaliadas em 31 dobras. Linha de base: LL 0.64295, AUC 0.67031, ECE 0.00808.

| Variante | LL | ΔLL | IC95 | ΔECE | Premium ΔLL | Polymarket ΔLL | Manter |
|---|---|---|---|---|---|---|---|
| draft_order | 0.64302 | 6.7e-05 | [-7.9e-05; 0.000212] | 0.00107 | -0.000251 | 1.9e-05 | não |
| patch_side | 0.64294 | -1.5e-05 | [-0.00012; 9.1e-05] | -0.00022 | -7.7e-05 | -0.000154 | não |
| lastpick_counter | 0.64307 | 0.000117 | [-4e-06; 0.000234] | -0.00037 | 0.001205 | 0.000166 | não |
| order_lastpick | 0.64311 | 0.000159 | [-2e-05; 0.000327] | 0.00072 | 0.000255 | -9.9e-05 | não |

## D9 (dev): Pesos de treino, regularização e classe de modelo

47836 partidas avaliadas em 31 dobras. Linha de base: LL 0.64295, AUC 0.67031, ECE 0.00808.

| Variante | LL | ΔLL | IC95 | ΔECE | Premium ΔLL | Polymarket ΔLL | Manter |
|---|---|---|---|---|---|---|---|
| community_025 | 0.64294 | -9e-06 | [-3.5e-05; 1.8e-05] | 3e-05 | 8.9e-05 | -1.8e-05 | não |
| community_100 | 0.64299 | 3.9e-05 | [1.6e-05; 6.2e-05] | 0.0002 | 0.000415 | 0.000153 | não |
| recency_365 | 0.64268 | -0.00027 | [-0.000434; -0.000116] | -0.00096 | 0.000384 | 0.000748 | não |
| c_hero_001 | 0.64299 | 3.4e-05 | [-0.000176; 0.000246] | 0.00094 | -0.001031 | 0.000352 | não |
| c_hero_010 | 0.64359 | 0.000638 | [0.000349; 0.000926] | -0.00036 | 0.00103 | 0.000324 | não |
| hgb_dense | 0.64552 | 0.00257 | [0.001671; 0.00347] | 0.00054 | 0.003678 | 0.00534 | não |

## FINAL (final): Teste final congelado (set–nov/2026)

1512 partidas avaliadas em 4 dobras. Linha de base: LL 0.63047, AUC 0.69784, ECE 0.02468.

| Variante | LL | ΔLL | IC95 | ΔECE | Premium ΔLL | Polymarket ΔLL | Manter |
|---|---|---|---|---|---|---|---|
| D9:recency_365 | 0.63041 | -6.4e-05 | [-0.001466; 0.001418] | 0.00069 | — | -0.000749 | não |
| D1:predraft | 0.63771 | 0.00724 | [0.00171; 0.012463] | 0.00479 | — | 0.000826 | não |

Ganho do draft (LL predraft − LL modelo): linha de base 0.00724, candidata 0.0073; meta 0.008 não atingida.
