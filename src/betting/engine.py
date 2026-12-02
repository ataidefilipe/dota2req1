"""Módulo matemático para precificação de apostas, análise de valor esperado (+EV)
e gestão quantitativa de banca com Critério de Kelly Fracionário.
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple
import numpy as np


@dataclass
class BetOpportunity:
    """Representação estruturada de uma oportunidade de aposta."""
    side: Optional[str]  # 'radiant', 'dire' ou None
    side_name: Optional[str]
    odd: float
    model_prob: float
    market_prob_fair: float
    ev: float  # Expected Value relativo (ex: 0.08 = +8% EV)
    edge: float  # p_model - p_market_fair (ex: 0.05 = +5% de vantagem líquida)
    full_kelly: float  # Fração ótima teórica pura (0 a 1)
    fractional_kelly: float  # Fração ajustada pelo perfil de risco
    recommended_stake: float  # Valor em moeda (R$)
    stake_percentage: float  # Porcentagem da banca (0 a 100%)
    is_actionable: bool  # True se cumprir todos os critérios de risco (+EV >= min_ev)
    reason: str  # Explicação humana do veredito


@dataclass
class MonteCarloSimulation:
    """Resultado estatístico de simulações de trajetória de banca."""
    initial_bankroll: float
    median_final_bankroll: float
    percentile_10: float
    percentile_90: float
    max_drawdown_median: float
    risk_of_ruin: float  # Probabilidade da banca cair mais de 50%
    trajectories_sample: list  # Amostra de 5 caminhos para plotagem


def remove_vigorish(odd_rad: float, odd_dire: float) -> Tuple[float, float]:
    """Remove a margem da casa (vigorish / overround) para obter as probabilidades
    justas implícitas do mercado.

    Args:
        odd_rad: Odd decimal do Radiant (ex: 1.85)
        odd_dire: Odd decimal do Dire (ex: 2.05)

    Returns:
        Tuple[float, float]: (p_fair_radiant, p_fair_dire)
    """
    if odd_rad <= 1.0 or odd_dire <= 1.0:
        raise ValueError("As odds devem ser estritamente maiores que 1.00.")

    imp_rad = 1.0 / odd_rad
    imp_dire = 1.0 / odd_dire
    overround_sum = imp_rad + imp_dire

    p_fair_rad = imp_rad / overround_sum
    p_fair_dire = imp_dire / overround_sum
    return p_fair_rad, p_fair_dire


def calculate_ev(p_model: float, odd: float) -> float:
    """Calcula o Valor Esperado (Expected Value) por unidade monetária apostada.

    Fórmula: EV = (P_model * O) - 1

    Args:
        p_model: Probabilidade estimada pelo modelo calibrado (0.0 a 1.0)
        odd: Odd decimal oferecida pela casa (> 1.0)

    Returns:
        float: Retorno esperado relativo (-1.0 a +inf). Ex: 0.05 significa +5% de EV.
    """
    if odd <= 1.0:
        return -1.0
    p_clamped = max(0.0, min(1.0, p_model))
    return (p_clamped * odd) - 1.0


def calculate_kelly_fraction(p_model: float, odd: float) -> float:
    """Calcula a fração ótima teórica da banca segundo o Critério de Kelly puro.

    Fórmula: f* = (P * O - 1) / (O - 1) = EV / (O - 1)

    Args:
        p_model: Probabilidade de vitória do modelo (0.0 a 1.0)
        odd: Odd decimal (> 1.0)

    Returns:
        float: Fração recomendada da banca (0.0 se EV <= 0).
    """
    if odd <= 1.0:
        return 0.0
    ev = calculate_ev(p_model, odd)
    if ev <= 0.0:
        return 0.0
    b = odd - 1.0
    f_star = ev / b
    return max(0.0, min(1.0, f_star))


def evaluate_betting_opportunity(
    p_model_radiant: float,
    odd_radiant: float,
    odd_dire: float,
    bankroll: float = 1000.0,
    kelly_multiplier: float = 0.25,
    max_stake_pct: float = 0.05,
    min_ev: float = 0.03,
) -> BetOpportunity:
    """Avalia o confronto entre Radiant e Dire comparando o modelo calibrado com as odds.

    Aplica remoção de vig, cálculo de +EV, critério de Kelly fracionário e travas de segurança.

    Args:
        p_model_radiant: Probabilidade estimada de vitória do Radiant (0 a 1)
        odd_radiant: Odd da casa para vitória do Radiant
        odd_dire: Odd da casa para vitória do Dire
        bankroll: Valor total da banca disponível (em R$)
        kelly_multiplier: Fração de Kelly (0.25 = Quarter Kelly - padrão do mercado)
        max_stake_pct: Teto máximo por aposta em relação à banca (0.05 = max 5%)
        min_ev: Limiar mínimo de +EV para acionar recomendação (0.03 = +3% EV)

    Returns:
        BetOpportunity com o veredito completo.
    """
    if odd_radiant <= 1.0 or odd_dire <= 1.0:
        return BetOpportunity(
            side=None,
            side_name=None,
            odd=0.0,
            model_prob=0.0,
            market_prob_fair=0.0,
            ev=0.0,
            edge=0.0,
            full_kelly=0.0,
            fractional_kelly=0.0,
            recommended_stake=0.0,
            stake_percentage=0.0,
            is_actionable=False,
            reason="Odds inválidas (devem ser maiores que 1.00).",
        )

    p_fair_rad, p_fair_dire = remove_vigorish(odd_radiant, odd_dire)
    p_model_dire = 1.0 - p_model_radiant

    ev_rad = calculate_ev(p_model_radiant, odd_radiant)
    ev_dire = calculate_ev(p_model_dire, odd_dire)

    edge_rad = p_model_radiant - p_fair_rad
    edge_dire = p_model_dire - p_fair_dire

    # Escolher o lado com maior Valor Esperado
    if ev_rad >= ev_dire:
        best_side = "radiant"
        best_name = "Radiant"
        best_ev = ev_rad
        best_odd = odd_radiant
        best_p_model = p_model_radiant
        best_p_fair = p_fair_rad
        best_edge = edge_rad
    else:
        best_side = "dire"
        best_name = "Dire"
        best_ev = ev_dire
        best_odd = odd_dire
        best_p_model = p_model_dire
        best_p_fair = p_fair_dire
        best_edge = edge_dire

    full_k = calculate_kelly_fraction(best_p_model, best_odd)

    if best_ev < min_ev or full_k <= 0.0:
        overround = (1.0 / odd_radiant + 1.0 / odd_dire - 1.0) * 100.0
        reason = (
            f"Sem valor matemático suficiente. O melhor lado ({best_name}) possui EV de {best_ev*100:.1f}%, "
            f"abaixo da margem mínima de segurança (+{min_ev*100:.1f}%). "
            f"A margem da casa (vig) é de {overround:.1f}%."
        )
        return BetOpportunity(
            side=None,
            side_name=None,
            odd=best_odd,
            model_prob=best_p_model,
            market_prob_fair=best_p_fair,
            ev=best_ev,
            edge=best_edge,
            full_kelly=full_k,
            fractional_kelly=0.0,
            recommended_stake=0.0,
            stake_percentage=0.0,
            is_actionable=False,
            reason=reason,
        )

    # Aplicação do Kelly Fracionário com teto máximo (Cap)
    f_k = full_k * kelly_multiplier
    f_capped = min(f_k, max_stake_pct)
    stake_value = round(bankroll * f_capped, 2)
    stake_pct = round(f_capped * 100.0, 2)

    reason = (
        f"Oportunidade +EV identificada no {best_name}! "
        f"O modelo estima {best_p_model*100:.1f}% de vitória contra {best_p_fair*100:.1f}% implícito na casa "
        f"(Edge: +{best_edge*100:.1f}%, EV: +{best_ev*100:.1f}%). "
        f"Gestão Kelly Fracionário ({kelly_multiplier*100:.0f}%) recomenda alocar {stake_pct:.2f}% da banca."
    )

    return BetOpportunity(
        side=best_side,
        side_name=best_name,
        odd=best_odd,
        model_prob=best_p_model,
        market_prob_fair=best_p_fair,
        ev=best_ev,
        edge=best_edge,
        full_kelly=full_k,
        fractional_kelly=f_capped,
        recommended_stake=stake_value,
        stake_percentage=stake_pct,
        is_actionable=True,
        reason=reason,
    )


def simulate_bankroll_growth(
    p_win: float,
    odd: float,
    initial_bankroll: float = 1000.0,
    kelly_multiplier: float = 0.25,
    max_stake_pct: float = 0.05,
    n_bets: int = 250,
    n_simulations: int = 200,
    seed: int = 42,
) -> MonteCarloSimulation:
    """Simula a evolução da banca através do método de Monte Carlo ao longo de N apostas,
    permitindo avaliar a variância, pior drawdown e risco de quebra sob o Critério de Kelly.

    Args:
        p_win: Probabilidade real de acerto (ex: 0.65)
        odd: Odd média recebida (ex: 1.80)
        initial_bankroll: Valor inicial da banca
        kelly_multiplier: Fração de Kelly aplicada
        max_stake_pct: Teto máximo por aposta
        n_bets: Quantidade de apostas sequenciais simuladas
        n_simulations: Quantidade de universos paralelos simulados
        seed: Semente pseudo-aleatória

    Returns:
        MonteCarloSimulation com percentis, drawdowns e amostra de trajetórias.
    """
    rng = np.random.default_rng(seed)
    f_star = calculate_kelly_fraction(p_win, odd)
    fraction = min(f_star * kelly_multiplier, max_stake_pct)

    if fraction <= 0.0:
        flat = [initial_bankroll] * (n_bets + 1)
        return MonteCarloSimulation(
            initial_bankroll=initial_bankroll,
            median_final_bankroll=initial_bankroll,
            percentile_10=initial_bankroll,
            percentile_90=initial_bankroll,
            max_drawdown_median=0.0,
            risk_of_ruin=0.0,
            trajectories_sample=[flat for _ in range(5)],
        )

    b = odd - 1.0
    all_trajectories = np.zeros((n_simulations, n_bets + 1))
    all_trajectories[:, 0] = initial_bankroll
    max_drawdowns = np.zeros(n_simulations)

    outcomes = rng.random((n_simulations, n_bets)) < p_win

    for i in range(n_simulations):
        current_b = initial_bankroll
        peak = initial_bankroll
        max_dd = 0.0

        for t in range(n_bets):
            stake = current_b * fraction
            if outcomes[i, t]:
                current_b += stake * b
            else:
                current_b -= stake
                if current_b < 0.01:
                    current_b = 0.0

            if current_b > peak:
                peak = current_b
            dd = (peak - current_b) / peak if peak > 0 else 0.0
            if dd > max_dd:
                max_dd = dd

            all_trajectories[i, t + 1] = current_b

        max_drawdowns[i] = max_dd

    finals = all_trajectories[:, -1]
    median_final = float(np.median(finals))
    p10 = float(np.percentile(finals, 10))
    p90 = float(np.percentile(finals, 90))
    median_dd = float(np.median(max_drawdowns))
    # Risco de ruína definido como probabilidade de sofrer drawdown >= 50%
    ruin_count = np.sum(max_drawdowns >= 0.50)
    risk_of_ruin = float(ruin_count / n_simulations)

    sample_indices = np.linspace(0, n_simulations - 1, 5, dtype=int)
    samples = [all_trajectories[idx].tolist() for idx in sample_indices]

    return MonteCarloSimulation(
        initial_bankroll=initial_bankroll,
        median_final_bankroll=round(median_final, 2),
        percentile_10=round(p10, 2),
        percentile_90=round(p90, 2),
        max_drawdown_median=round(median_dd * 100.0, 1),
        risk_of_ruin=round(risk_of_ruin * 100.0, 1),
        trajectories_sample=samples,
    )


@dataclass
class CLOBSideEvaluation:
    """Avaliação detalhada Maker vs Taker para um lado no livro CLOB."""
    side: str
    model_prob: float
    best_bid: Optional[float]
    best_ask: Optional[float]
    spread: Optional[float]
    top5_ask_depth_usd: float
    maker_price: Optional[float]
    ev_maker: float
    kelly_maker_fraction: float
    stake_maker_usd: float
    vwap_taker: Optional[float]
    taker_fee_per_share: float
    effective_taker_price: Optional[float]
    ev_taker: float
    kelly_taker_fraction: float
    stake_taker_usd: float
    taker_filled: bool
    top5_bid_depth_usd: float = 0.0
    market_prob: Optional[float] = None
    edge_pp: Optional[float] = None


@dataclass
class CLOBBetOpportunity:
    """Veredito unificado para entrada no Polymarket CLOB."""
    best_side: Optional[str]
    preferred_mode: Optional[str]  # 'maker', 'taker' ou None
    radiant_eval: CLOBSideEvaluation
    dire_eval: CLOBSideEvaluation
    is_actionable_maker: bool
    is_actionable_taker: bool
    reason: str


def _extract_level_tuple(level: Any) -> Tuple[float, float]:
    if isinstance(level, dict):
        return float(level["price"]), float(level["size"])
    if hasattr(level, "price") and hasattr(level, "size"):
        return float(level.price), float(level.size)
    return float(level[0]), float(level[1])


def calculate_polymarket_taker_fee(price: float, fee_rate: float = 0.05) -> float:
    """Calcula a taxa parabólica de Taker por share no Polymarket: feeRate * p * (1 - p)."""
    if price <= 0.0 or price >= 1.0 or fee_rate <= 0.0:
        return 0.0
    return float(fee_rate * price * (1.0 - price))


def calculate_vwap_for_usd(
    asks: Sequence[Any],
    target_usd: float,
) -> Tuple[Optional[float], float, bool]:
    """Calcula o preço médio ponderado (VWAP) ao consumir níveis de venda (asks) até target_usd.

    Returns:
        (vwap_price, total_available_usd, filled_completely)
    """
    parsed = sorted(
        (_extract_level_tuple(lvl) for lvl in asks),
        key=lambda x: x[0],
    )
    parsed = [(p, s) for p, s in parsed if 0.0 < p < 1.0 and s > 0.0]
    if not parsed:
        return None, 0.0, False

    total_available_usd = sum(p * s for p, s in parsed)
    if target_usd <= 0.0:
        return parsed[0][0], round(total_available_usd, 2), True

    remaining = float(target_usd)
    usd_spent = 0.0
    shares_bought = 0.0
    for price, size in parsed:
        if remaining <= 1e-9:
            break
        level_usd = price * size
        take_usd = min(remaining, level_usd)
        usd_spent += take_usd
        shares_bought += take_usd / price
        remaining -= take_usd

    vwap = (usd_spent / shares_bought) if shares_bought > 0.0 else None
    filled = remaining <= 1e-6
    return vwap, round(total_available_usd, 2), filled


def _evaluate_clob_side(
    side: str,
    p_model: float,
    bids: Sequence[Any],
    asks: Sequence[Any],
    bankroll_usd: float,
    fee_rate: float,
    kelly_multiplier: float,
    max_stake_pct: float,
    tick_size: float,
) -> CLOBSideEvaluation:
    parsed_bids = sorted((_extract_level_tuple(b) for b in bids), key=lambda x: x[0], reverse=True)
    parsed_asks = sorted((_extract_level_tuple(a) for a in asks), key=lambda x: x[0])

    best_bid = parsed_bids[0][0] if parsed_bids else None
    best_ask = parsed_asks[0][0] if parsed_asks else None
    spread = round(best_ask - best_bid, 4) if (best_bid is not None and best_ask is not None) else None
    top5_ask_depth = round(sum(p * s for p, s in parsed_asks[:5]), 2)
    top5_bid_depth = round(sum(p * s for p, s in parsed_bids[:5]), 2)

    # 1. Maker (Post-Only, 0% taxa): melhora o bid em 1 tick real do mercado
    maker_price: Optional[float] = None
    if best_bid is not None and best_ask is not None:
        if (best_ask - best_bid) > tick_size + 1e-9:
            maker_price = round(min(best_bid + tick_size, best_ask - tick_size), 4)
        else:
            maker_price = round(best_bid, 4)
    elif best_bid is not None:
        maker_price = round(best_bid, 4)

    if maker_price is not None and 0.0 < maker_price < 1.0:
        maker_odd = 1.0 / maker_price
        ev_maker = calculate_ev(p_model, maker_odd)
        k_maker = min(calculate_kelly_fraction(p_model, maker_odd) * kelly_multiplier, max_stake_pct)
        stake_maker = round(bankroll_usd * k_maker, 2)
    else:
        ev_maker = -1.0
        k_maker = 0.0
        stake_maker = 0.0

    # 2. Taker (VWAP + taxa parabólica)
    vwap_taker: Optional[float] = None
    taker_fee = 0.0
    eff_taker: Optional[float] = None
    ev_taker = -1.0
    k_taker = 0.0
    stake_taker = 0.0
    taker_filled = False

    if best_ask is not None and 0.0 < best_ask < 1.0:
        prelim_eff = best_ask + calculate_polymarket_taker_fee(best_ask, fee_rate)
        prelim_stake = 1.0
        if 0.0 < prelim_eff < 1.0:
            prelim_k = min(calculate_kelly_fraction(p_model, 1.0 / prelim_eff) * kelly_multiplier, max_stake_pct)
            if prelim_k > 0.0:
                prelim_stake = max(round(bankroll_usd * prelim_k, 2), 1.0)

        vwap_taker, _, taker_filled = calculate_vwap_for_usd(parsed_asks, prelim_stake)
        if vwap_taker is not None and 0.0 < vwap_taker < 1.0:
            taker_fee = calculate_polymarket_taker_fee(vwap_taker, fee_rate)
            eff_taker = vwap_taker + taker_fee
            if 0.0 < eff_taker < 1.0:
                taker_odd = 1.0 / eff_taker
                ev_taker = calculate_ev(p_model, taker_odd)
                k_taker = min(calculate_kelly_fraction(p_model, taker_odd) * kelly_multiplier, max_stake_pct)
                stake_taker = round(bankroll_usd * k_taker, 2)

    return CLOBSideEvaluation(
        side=side,
        model_prob=round(p_model, 4),
        best_bid=best_bid,
        best_ask=best_ask,
        spread=spread,
        top5_ask_depth_usd=top5_ask_depth,
        maker_price=maker_price,
        ev_maker=round(ev_maker, 4),
        kelly_maker_fraction=round(k_maker, 4),
        stake_maker_usd=stake_maker,
        vwap_taker=round(vwap_taker, 4) if vwap_taker is not None else None,
        taker_fee_per_share=round(taker_fee, 5),
        effective_taker_price=round(eff_taker, 4) if eff_taker is not None else None,
        ev_taker=round(ev_taker, 4),
        kelly_taker_fraction=round(k_taker, 4),
        stake_taker_usd=stake_taker,
        taker_filled=taker_filled,
        top5_bid_depth_usd=top5_bid_depth,
    )


def _side_mode_blocks(
    ev_side: CLOBSideEvaluation,
    mode: str,
    min_ev: float,
    max_spread: float,
    min_depth_usd: float,
    min_edge_pp: Optional[float],
    min_price: Optional[float],
    max_price: Optional[float],
) -> list:
    """Lista os motivos que bloqueiam a entrada de um lado em um modo (maker/taker)."""
    blocks = []
    if ev_side.spread is None or ev_side.spread > max_spread:
        blocks.append(f"spread={ev_side.spread} > {max_spread}")

    if mode == "taker":
        depth = ev_side.top5_ask_depth_usd
        price = ev_side.effective_taker_price
        ev = ev_side.ev_taker
        stake = ev_side.stake_taker_usd
        if not ev_side.taker_filled:
            blocks.append("taker_not_filled")
    else:
        # Ordem passiva: o que importa é a atividade total do livro, não só o lado vendedor.
        depth = ev_side.top5_ask_depth_usd + ev_side.top5_bid_depth_usd
        price = ev_side.maker_price
        ev = ev_side.ev_maker
        stake = ev_side.stake_maker_usd

    if depth < min_depth_usd:
        blocks.append(f"depth=${depth:.2f} < ${min_depth_usd}")
    if price is None:
        blocks.append("price=None")
    else:
        if min_price is not None and price < min_price:
            blocks.append(f"price={price} < {min_price}")
        if max_price is not None and price > max_price:
            blocks.append(f"price={price} > {max_price}")
    if ev < min_ev:
        blocks.append(f"EV_{mode}={ev*100:.1f}% < {min_ev*100:.1f}%")
    if min_edge_pp is not None and ev_side.edge_pp is not None and ev_side.edge_pp < min_edge_pp:
        blocks.append(f"edge={ev_side.edge_pp*100:.1f}pp < {min_edge_pp*100:.1f}pp")
    if stake <= 0.0:
        blocks.append("stake=0")
    return blocks


def evaluate_clob_opportunity(
    p_model_radiant: float,
    rad_bids: Sequence[Any],
    rad_asks: Sequence[Any],
    dire_bids: Sequence[Any],
    dire_asks: Sequence[Any],
    bankroll_usd: float = 1000.0,
    fee_rate: float = 0.05,
    kelly_multiplier: float = 0.25,
    max_stake_pct: float = 0.05,
    min_ev: float = 0.03,
    max_spread: float = 0.12,
    min_depth_usd: float = 50.0,
    tick_size: float = 0.01,
    market_prob_radiant: Optional[float] = None,
    min_edge_pp: Optional[float] = None,
    min_price: Optional[float] = None,
    max_price: Optional[float] = None,
    allowed_sides: Optional[Sequence[str]] = None,
) -> CLOBBetOpportunity:
    """Avalia oportunidades Maker e Taker em um mercado binário do Polymarket CLOB.

    ``p_model_radiant`` deve ser a probabilidade final usada para decidir (na Fase 0, o
    ``p*`` combinado com o mercado). As travas opcionais (edge em pontos percentuais
    contra ``market_prob_radiant`` e faixa de preço de entrada) ficam desligadas quando
    ``None``. ``allowed_sides`` restringe os lados elegíveis (ex.: só o lado que o modelo favorece).
    """
    rad_eval = _evaluate_clob_side(
        "radiant", p_model_radiant, rad_bids, rad_asks,
        bankroll_usd, fee_rate, kelly_multiplier, max_stake_pct, tick_size,
    )
    dire_eval = _evaluate_clob_side(
        "dire", 1.0 - p_model_radiant, dire_bids, dire_asks,
        bankroll_usd, fee_rate, kelly_multiplier, max_stake_pct, tick_size,
    )

    if market_prob_radiant is not None:
        rad_eval.market_prob = round(float(market_prob_radiant), 4)
        dire_eval.market_prob = round(1.0 - float(market_prob_radiant), 4)
        rad_eval.edge_pp = round(rad_eval.model_prob - rad_eval.market_prob, 4)
        dire_eval.edge_pp = round(dire_eval.model_prob - dire_eval.market_prob, 4)

    gate_args = (min_ev, max_spread, min_depth_usd, min_edge_pp, min_price, max_price)
    side_status = {}
    for ev_side in (rad_eval, dire_eval):
        maker_blocks = _side_mode_blocks(ev_side, "maker", *gate_args)
        taker_blocks = _side_mode_blocks(ev_side, "taker", *gate_args)
        if allowed_sides is not None and ev_side.side not in allowed_sides:
            msg = "modelo não favorece este lado"
            maker_blocks = maker_blocks + [msg]
            taker_blocks = taker_blocks + [msg]
        side_status[ev_side.side] = (maker_blocks, taker_blocks)

    def _ok_ev(ev_side: CLOBSideEvaluation) -> float:
        maker_blocks, taker_blocks = side_status[ev_side.side]
        candidates = []
        if not maker_blocks:
            candidates.append(ev_side.ev_maker)
        if not taker_blocks:
            candidates.append(ev_side.ev_taker)
        return max(candidates) if candidates else float("-inf")

    rad_ok, dire_ok = _ok_ev(rad_eval), _ok_ev(dire_eval)
    if rad_ok > float("-inf") or dire_ok > float("-inf"):
        best_eval = rad_eval if rad_ok >= dire_ok else dire_eval
    else:
        best_eval = rad_eval if max(rad_eval.ev_maker, rad_eval.ev_taker) >= max(dire_eval.ev_maker, dire_eval.ev_taker) else dire_eval

    maker_blocks, taker_blocks = side_status[best_eval.side]
    actionable_maker = not maker_blocks
    actionable_taker = not taker_blocks

    if actionable_taker:
        preferred = "taker"
        reason = (
            f"Entrada +EV Taker/Maker em {best_eval.side.upper()}! "
            f"EV_taker=+{best_eval.ev_taker*100:.1f}% (eff={best_eval.effective_taker_price}), "
            f"EV_maker=+{best_eval.ev_maker*100:.1f}% (price={best_eval.maker_price})."
        )
    elif actionable_maker:
        preferred = "maker"
        reason = (
            f"Entrada +EV Maker (0% taxa) em {best_eval.side.upper()}: "
            f"EV_maker=+{best_eval.ev_maker*100:.1f}% a {best_eval.maker_price} "
            f"(Taker EV={best_eval.ev_taker*100:.1f}%)."
        )
    else:
        preferred = None
        blocks = list(maker_blocks)
        blocks.extend(b for b in taker_blocks if b not in blocks)
        reason = f"Sem entrada acionável em {best_eval.side.upper()} ({', '.join(blocks)})."

    return CLOBBetOpportunity(
        best_side=best_eval.side if (actionable_maker or actionable_taker) else None,
        preferred_mode=preferred,
        radiant_eval=rad_eval,
        dire_eval=dire_eval,
        is_actionable_maker=actionable_maker,
        is_actionable_taker=actionable_taker,
        reason=reason,
    )
