# Diagnóstico Parcial de Produção — Paper Trading Polymarket no Railway (T09)

**Data da auditoria:** `2026-12-02 20:43:34 UTC` (`17:43 BRT`)  
**Ambiente:** Railway (`aegis-draft-dota2` · `production`)  
**Deploy ativo (`paper-worker`):** `9ab58b17` (`2026-12-02T01:19:10Z`, commit `cd93c81` — *2-level OOF Elo+Draft stacking and NN Elo residual skip*)  
**Amostra acumulada:** `30` mapas monitorados (`22` liquidados, `8` em aberto) ao longo de `15.739` heartbeats (~88,4h de operação contínua desde `2026-11-29T02:18:05Z`).

---

## 1. Resumo Executivo

A infraestrutura 24/7 no Railway (`paper-worker` + `Postgres 18`) operou com **100% de disponibilidade**, baixo consumo de recursos (`~272 MB` RAM média, `0.0038 vCPU`) e funcionamento correto do filtro de neutralidade pré-jogo (`23` entradas neutras e `7` partidas tardias bloqueadas com `stake = $0`).

Contudo, a auditoria parcial dos **22 primeiros mapas liquidados** revelou uma **anomalia quantitativa severa de calibração em confrontos assimétricos (Tier-1 vs Tier-2/3 ou stacks abertas)**:

* **Resultado consolidado (22 mapas liquidados, banca ref. $1.000):**
  * **Maker (`0%` taxa):** `17` entradas acionáveis (`5W - 12L`, `29.4%` win rate), volume apostado `$723.60`, **PnL `-$196.54` (`-27.16%` ROI)**.
  * **Taker (VWAP + taxa):** `16` entradas acionáveis (`5W - 11L`, `31.2%` win rate), volume apostado `$666.40`, **PnL `-$220.45` (`-33.08%` ROI)**.
* **Calibração (Brier Score — menor é melhor):**
  * **Mercado Polymarket:** `0.1634`
  * **Logistic Regression (`p_lr`, Stacking Elo+Draft):** `0.2181`
  * **Ensemble (`0.5 * LR + 0.5 * NN`):** `0.2224`
  * **Rede Neural (`p_nn`):** `0.2398`

---

## 2. Problema Principal: Viés Pró-Zebra em Confrontos Assimétricos (Mismatches)

### 2.1 Evidência Empírica por Regime de Torneio e Faixa de Preço

Ao segmentar os mapas liquidados por torneio e pela cotação de entrada (`maker_price`), observa-se que as perdas estão concentradas em apostas contra grandes favoritos de mercado:

| Recorte | Entradas Maker | Placar | Preço Médio | Volume Apostado | PnL Maker | ROI Maker | PnL Taker |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BLAST Slam Playoffs (29–30/11)** *(Tier-1 vs Tier-1 equilibrado)* | 4 | `3W - 1L` | `0.5100` | `$159.62` | **`+$147.77`** | **`+92.58%`** | `+$135.31` |
| **DreamLeague Group Stage (02/12)** *(Tier-1 vs Tier-2/3 / Stacks)* | 13 | `2W - 11L` | `0.2969` | `$563.98` | **`-$344.31`** | **`-61.05%`** | `-$355.76` |
| **Por preço: Equilibrado/Favorito (`maker_price >= 0.45`)** | 4 | `2W - 2L` | `0.5325` | `$159.62` | **`+$25.82`** | **`+16.18%`** | `+$28.48` |
| **Por preço: Zebra (`maker_price < 0.45`)** | 13 | `3W - 10L` | `0.2815` | `$563.98` | **`-$222.36`** | **`-39.43%`** | `-$248.93` |

Exemplos emblemáticos capturados em produção (`02/12/2026`):
* **Team Yandex vs HULIGANI (G1 e G2):** mercado precificava Radiant (`Team Yandex`) em `88.5%` (`Dire @ 0.11`). O modelo estimou `p_lr = 83.7%`, mas `p_nn = 69.4%` puxou `p_ensemble = 76.6%` (`P(Dire) = 23.4%`), gerando entradas na zebra `HULIGANI` a `0.11` (`-$34.85` e `-$39.95`).
* **Team Spirit vs Inner Circle (G2):** mercado precificava `Team Spirit` em `87.5%` (`Dire @ 0.12`). O modelo estimou `p_lr = 76.1%` e `p_nn = 61.5%` (`p_ensemble = 68.8%` -> `P(Dire) = 31.2%`), alocando o teto de `$50.00` em `Inner Circle` a `0.12` (`-$50.00`).
* **PARIVISION vs Team Lynx (G2, em aberto):** mercado precificava `PARIVISION` em `93.5%` (`Dire @ 0.06`). O modelo estimou `p_lr = 84.9%` e `p_nn = 66.2%` (`p_ensemble = 75.6%` -> `P(Dire) = 24.4%`), reportando um falso `EV_maker = +306.9%` e alocando `$48.98` em `Team Lynx` a `0.06`.
* **CyberHero vs Team Liquid (G2, em aberto):** mercado precificava `CyberHero` em `9.5%` (`Radiant @ 0.09`). O modelo estimou `p_lr = 30.3%` e `p_nn = 38.0%` (`p_ensemble = 34.2%`), reportando `EV_maker = +279.5%` e alocando `$50.00` em `CyberHero` a `0.09`.

### 2.2 Causas-Raiz Identificadas

Três mecanismos combinados produzem esse comportamento:

1. **Prior de Elo (`1500.0`) otimista demais para equipes/stacks desconhecidas (`models/draft_win_elo.json`):**
   * O estado congelado do `EloTracker` contém `778` times (ratings entre `1381.4` e `1771.2`) e `4.134` jogadores.
   * Equipes Tier-3 recorrentes que acumularam derrotas caíram para a faixa `1381–1450`, enquanto *stacks* recém-criadas ou ausentes da base histórica recebem o rating inicial padrão `1500.0` (tratadas pelo modelo como um time profissional mediano).
   * Contra equipes Tier-1 (`1650–1771`), esse prior `1500.0` subestima a real disparidade técnica entre os elencos.

2. **Compressão de probabilidades extremas pela Rede Neural (`p_nn`) no Ensemble `50/50` (`src/polymarket/worker.py`):**
   * Em confrontos muito desbalanceados, `p_nn` (`Brier = 0.2398`) regride fortemente em direção a `50%` (tipicamente estacionando entre `32%` e `68%`), enquanto `p_lr` (`Brier = 0.2181`) acompanha melhor o favoritismo de Elo (`84%–85%`).
   * A média simples `p_ens = 0.5 * (p_lr + p_nn)` desloca a probabilidade final em `8` a `15` pontos percentuais contra o favorito, criando uma probabilidade residual fictícia de `25%–35%` para zebras que no mercado valem `6%–15%`.

3. **Amplificação pelo Critério de Kelly em cotações baixas sem travas de sanidade (`src/betting/engine.py`):**
   * Como $+EV = \frac{P_{\text{modelo}}}{\text{preço}} - 1$, qualquer erro aditivo de calibração na cauda inferior (ex.: estimar `24%` onde a chance real é `6%`) multiplica a razão $\frac{P}{\text{preço}}$ por `3x–4x` (`+200%` a `+300%` de EV aparente).
   * Sem um piso mínimo de preço (`min_price`), teto máximo de divergência contra o mercado (`|p_model - p_market|`) ou exigência de cobertura mínima de partidas no `EloTracker`, o dimensionamento Quarter Kelly satura sistematicamente no teto máximo (`5%` da banca = `$50`) em quase toda zebra extrema.

---

## 3. Problemas Operacionais e de Ferramental Secundários

Além do problema central de modelagem/execução acima, a inspeção dos logs e do container em produção identificou três pontos técnicos secundários:

### 3.1 Dependência integral do fallback `OpenDota /live` (ausência de bans em tempo real)
* **Sintoma:** `30/30` registros em `paper_trades` vieram de `source = 'opendota'`.
* **Causa:** O `StratzLiveProvider` (`src/polymarket/live_watcher.py`) enfrentou timeouts recorrentes no servidor GraphQL da STRATZ (`NPGSQL TIMEOUT` ao resolver `live.matches` e `Read timed out`), e a variável `STEAM_API_KEY` não está definida no serviço `paper-worker`.
* **Impacto:** Como o endpoint público `/live` da OpenDota não retorna os bans da partida (`radiant_bans=[]`, `dire_bans=[]`), todas as inferências em produção operaram apenas com os 10 picks, composição e Elo, sem sinal de bans.

### 3.2 Divergência de versão do `scikit-learn` no container (`InconsistentVersionWarning`)
* **Sintoma:** No boot do `paper-worker`, o `joblib.load` emite `InconsistentVersionWarning: Trying to unpickle estimator LogisticRegression from version 1.8.0 when using version 1.9.1`.
* **Causa:** `requirements.txt` especifica `scikit-learn` sem pino exato de versão, fazendo o build Docker instalar `1.9.1` enquanto os modelos em `models/` foram gerados localmente em `1.8.0`.

### 3.3 Falhas no script de auditoria `scripts/eval_paper_trading.py`
1. **Exclusão silenciosa de partidas pré-buzina na quebra por delay (`linha 89`):**
   * O `pd.cut(settled["game_time"], bins=[-1, 120, 240, 100000])` transforma valores `game_time < -1` em `NaN`.
   * Como partidas no fim do draft / fase de estratégia têm `game_time` negativo (ex.: `-80s` a `-23s`), **14 dos 22 mapas liquidados** (`<= 0s`, `PnL Maker = -$46.54`) ficavam de fora da tabela `QUEBRA POR DELAY E NEUTRALIDADE`.
2. **Erro ao salvar JSON dentro do container (`linha 129`):**
   * `open("reports/paper_trading_audit.json", "w")` lança `FileNotFoundError` quando executado via `railway ssh`, pois o `Dockerfile.worker` não copia nem cria o diretório `reports/`.

---

## 4. Hipóteses de Mitigação Futura (Para Avaliação)

*(Apenas registradas para priorização futura — nenhuma alteração aplicada ao código nesta etapa)*

1. **Guarda-chuvas de execução no motor CLOB / Worker:**
   * Bloquear entradas em zebras extremas (ex.: exigir `entry_price >= 0.30` ou `market_prob >= 0.25` no lado apostado).
   * Exigir cobertura mínima de histórico de Elo (ex.: ambos os times/elencos com pelo menos `N` partidas registradas no `EloTracker`) antes de autorizar aposta contra favoritos de mercado.
   * Limitar divergência máxima entre modelo e mercado (`|p_model - p_market| <= delta_max`) ou aplicar *shrinkage* Bayesiano da probabilidade do modelo em direção ao midpoint líquido do CLOB.
2. **Revisão da combinação `LR + NN` e do Prior de Elo:**
   * Avaliar meta-learner (Platt/Logit stacking entre `p_lr` e `p_nn`) ou maior peso para `p_lr` dado o Brier Score superior (`0.2181` vs `0.2398`), além de calibrar um rating inicial inferior (`< 1500`) para equipes sem histórico em ligas Tier-1/2.
3. **Infraestrutura e Auditoria:**
   * Adicionar `STEAM_API_KEY` no Railway (`SteamLiveProvider` captura picks + bans do `scoreboard` sem sofrer com os timeouts de banco da STRATZ).
   * Fixar versão do `scikit-learn` no `requirements.txt` e corrigir os bins negativos + `os.makedirs("reports", exist_ok=True)` em `scripts/eval_paper_trading.py`.
