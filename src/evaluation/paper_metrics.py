"""Métricas da Fase 1 para paper trading: comparação pareada com o mercado, CLV, fill maker
simulado, ROI com intervalo de confiança e replay offline da política de negociação.

Todas as funções recebem ``pandas.DataFrame`` com o esquema de ``paper_trades`` e
``market_snapshots`` (ver ``src/polymarket/storage.py``), de modo que funcionam tanto com o
Postgres do Railway quanto com um CSV exportado.
"""

from dataclasses import replace
import math
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from ..betting.engine import calculate_ev, calculate_kelly_fraction
from ..betting.policy import TradingPolicy

_EPS = 1e-6
CLV_CHECKPOINTS = ("horn", "g60", "g180", "g300")


# ----------------------------------------------------------------------------- utilidades

def _as_float(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, _EPS, 1.0 - _EPS)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def bootstrap_ci(
    values: np.ndarray,
    stat=np.mean,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, Optional[float]]:
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if values.size == 0:
        return {"estimate": None, "low": None, "high": None, "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, values.size, size=(n_boot, values.size))
    boots = np.apply_along_axis(stat, 1, values[idx])
    return {
        "estimate": round(float(stat(values)), 5),
        "low": round(float(np.quantile(boots, alpha / 2)), 5),
        "high": round(float(np.quantile(boots, 1 - alpha / 2)), 5),
        "n": int(values.size),
    }


def radiant_outcome(df: pd.DataFrame) -> pd.Series:
    """y=1 se Radiant venceu; 0.5 em mapas resolvidos 50-50; NaN se não liquidado."""
    if "payout" in df.columns and df["payout"].notna().any():
        payout = _as_float(df["payout"])
    else:
        payout = pd.Series(np.nan, index=df.index)
    by_winner = df["winner_side"].map({"radiant": 1.0, "dire": 0.0, "split": 0.5})
    return payout.fillna(by_winner)


# ---------------------------------------------------------------- comparação com o mercado

def flag_contaminated(df: pd.DataFrame, low: float = 0.03, high: float = 0.97) -> pd.Series:
    """Trades registrados contra mercados já decididos (bug de matching de G1/G2) ou sem livro."""
    p_mkt = _as_float(df.get("p_market", pd.Series(np.nan, index=df.index)))
    p_mkt = p_mkt.fillna(_as_float(df["market_prob_radiant"]))
    return p_mkt.isna() | (p_mkt <= low) | (p_mkt >= high)


def paired_market_comparison(
    df: pd.DataFrame,
    prob_columns: Sequence[str] = ("p_star", "p_model", "p_lr", "p_nn", "p_ensemble"),
    n_boot: int = 2000,
) -> Dict[str, Any]:
    """Brier/log-loss de cada probabilidade vs o mercado, nos MESMOS mapas, com IC por bootstrap.

    O delta é ``score(coluna) - score(mercado)``: negativo significa que a coluna bateu o mercado.
    """
    settled = df[df["status"] == "settled"].copy()
    settled["y"] = radiant_outcome(settled)
    settled = settled[settled["y"].isin([0.0, 1.0])]
    settled = settled[~flag_contaminated(settled)]
    p_mkt_col = "p_market" if "p_market" in settled.columns and settled["p_market"].notna().any() else "market_prob_radiant"
    settled["p_mkt"] = _as_float(settled[p_mkt_col]).fillna(_as_float(settled["market_prob_radiant"]))

    out: Dict[str, Any] = {"n_maps": int(len(settled))}
    if settled.empty:
        return out
    y = settled["y"].to_numpy(dtype=float)
    p_mkt = settled["p_mkt"].to_numpy(dtype=float)
    out["market"] = {"brier": round(brier(p_mkt, y), 4), "log_loss": round(log_loss(p_mkt, y), 4)}

    for col in prob_columns:
        if col not in settled.columns:
            continue
        p = _as_float(settled[col]).to_numpy(dtype=float)
        mask = ~np.isnan(p)
        if mask.sum() < 3:
            continue
        sq_diff = (p[mask] - y[mask]) ** 2 - (p_mkt[mask] - y[mask]) ** 2
        pc = np.clip(p[mask], _EPS, 1 - _EPS)
        mc = np.clip(p_mkt[mask], _EPS, 1 - _EPS)
        ll_diff = -(y[mask] * np.log(pc) + (1 - y[mask]) * np.log(1 - pc)) + (
            y[mask] * np.log(mc) + (1 - y[mask]) * np.log(1 - mc)
        )
        out[col] = {
            "n": int(mask.sum()),
            "brier": round(brier(p[mask], y[mask]), 4),
            "log_loss": round(log_loss(p[mask], y[mask]), 4),
            "delta_brier_vs_market": bootstrap_ci(sq_diff, n_boot=n_boot),
            "delta_logloss_vs_market": bootstrap_ci(ll_diff, n_boot=n_boot),
        }
    return out


# --------------------------------------------------------------------- CLV e fill maker

def _side_mid(snapshot: pd.Series, side: str) -> Optional[float]:
    p = snapshot.get("p_market_radiant")
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return None
    return float(p) if side == "radiant" else 1.0 - float(p)


def _side_best_ask(snapshot: pd.Series, side: str) -> Optional[float]:
    val = snapshot.get("rad_best_ask") if side == "radiant" else snapshot.get("dire_best_ask")
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    return float(val)


def entry_price(trade: pd.Series) -> Optional[float]:
    mode = trade.get("preferred_mode")
    if mode == "taker":
        return trade.get("effective_taker_price")
    if mode == "maker":
        return trade.get("maker_price")
    return None


def compute_clv(trades: pd.DataFrame, snapshots: pd.DataFrame) -> pd.DataFrame:
    """CLV por trade acionável: meio do livro do lado comprado em cada checkpoint menos o preço de entrada.

    CLV positivo = o mercado andou a favor da posição depois da entrada (sinal de edge real,
    com variância muito menor que o PnL).
    """
    rows: List[Dict[str, Any]] = []
    if trades.empty:
        return pd.DataFrame(rows)
    snaps = snapshots.copy() if snapshots is not None else pd.DataFrame()
    for _, t in trades.iterrows():
        side = t.get("chosen_side")
        price = entry_price(t)
        if side not in ("radiant", "dire") or price is None or pd.isna(price):
            continue
        rec: Dict[str, Any] = {"market_id": t["market_id"], "side": side, "entry_price": float(price)}
        t_snaps = snaps[snaps["market_id"].astype(str) == str(t["market_id"])] if not snaps.empty else snaps
        for label in CLV_CHECKPOINTS:
            sel = t_snaps[t_snaps["label"] == label] if not t_snaps.empty else t_snaps
            mid = _side_mid(sel.iloc[0], side) if len(sel) else None
            rec[f"clv_{label}"] = round(mid - float(price), 4) if mid is not None else None
        closing = next((rec[f"clv_{lbl}"] for lbl in CLV_CHECKPOINTS if rec.get(f"clv_{lbl}") is not None), None)
        rec["clv_close"] = closing
        rec["maker_filled_sim"] = simulate_maker_fill(t, t_snaps)
        rows.append(rec)
    return pd.DataFrame(rows)


def simulate_maker_fill(trade: pd.Series, snapshots: pd.DataFrame) -> Optional[bool]:
    """Ordem maker de compra a ``maker_price`` é considerada executada se, depois da entrada,
    o melhor ask do mesmo lado chegou a ``<= maker_price`` (algum vendedor cruzou o preço).

    Retorna ``None`` quando não há snapshots de acompanhamento (fill desconhecido).
    """
    side = trade.get("chosen_side")
    price = trade.get("maker_price")
    if trade.get("preferred_mode") != "maker" and not trade.get("is_actionable_maker"):
        return None
    if side not in ("radiant", "dire") or price is None or pd.isna(price):
        return None
    if snapshots is None or snapshots.empty:
        return None
    follow = snapshots[snapshots["label"].isin(CLV_CHECKPOINTS)]
    if follow.empty:
        return None
    for _, s in follow.iterrows():
        ask = _side_best_ask(s, side)
        if ask is not None and ask <= float(price) + 1e-9:
            return True
    return False


# ------------------------------------------------------------------------ ROI e amostra

def roi_summary(pnl: Iterable[float], stakes: Iterable[float], n_boot: int = 2000) -> Dict[str, Any]:
    pnl_arr = np.asarray(list(pnl), dtype=float)
    stake_arr = np.asarray(list(stakes), dtype=float)
    mask = stake_arr > 0
    pnl_arr, stake_arr = pnl_arr[mask], stake_arr[mask]
    if stake_arr.size == 0:
        return {"n_bets": 0}
    ret = pnl_arr / stake_arr
    staked = float(stake_arr.sum())
    rng = np.random.default_rng(7)
    idx = rng.integers(0, ret.size, size=(n_boot, ret.size))
    roi_boot = pnl_arr[idx].sum(axis=1) / stake_arr[idx].sum(axis=1)
    std = float(np.std(ret, ddof=1)) if ret.size > 1 else float("nan")
    return {
        "n_bets": int(ret.size),
        "staked_usd": round(staked, 2),
        "pnl_usd": round(float(pnl_arr.sum()), 2),
        "roi": round(float(pnl_arr.sum()) / staked, 4),
        "roi_ci95": [round(float(np.quantile(roi_boot, 0.025)), 4), round(float(np.quantile(roi_boot, 0.975)), 4)],
        "return_std_per_dollar": round(std, 4) if not math.isnan(std) else None,
        "bets_needed_for_10pct_roi": required_bets(0.10, std),
        "bets_needed_for_5pct_roi": required_bets(0.05, std),
    }


def required_bets(target_roi: float, std_per_dollar: float, z: float = 1.96) -> Optional[int]:
    """Número de apostas para que um ROI ``target_roi`` fique fora de zero com 95% de confiança."""
    if std_per_dollar is None or math.isnan(std_per_dollar) or target_roi <= 0:
        return None
    return int(math.ceil((z * std_per_dollar / target_roi) ** 2))


# --------------------------------------------------------------------- replay da política

def replay_policy(
    df: pd.DataFrame,
    policy: TradingPolicy,
    bankroll: float = 1000.0,
    execution: str = "maker",
    taker_fee_rate: float = 0.0,
) -> pd.DataFrame:
    """Reaplica a política a trades já liquidados usando apenas campos gravados (aproximação).

    Para linhas antigas (antes da Fase 0) só existe o livro do lado escolhido; o preço maker do
    outro lado é aproximado por ``1 - midpoint - spread/2 + tick``. Exposição por série e aberta
    são respeitadas na ordem cronológica.

    ``execution="maker"`` supõe execução sempre a ``bid+tick`` (otimista: ignora seleção adversa);
    ``execution="taker"`` paga o ask (mid + spread/2) e a taxa parabólica ``rate·p·(1−p)`` por ação.
    """
    settled = df[df["status"] == "settled"].copy()
    if settled.empty:
        return pd.DataFrame()
    sort_col = "detected_at" if "detected_at" in settled.columns else "market_id"
    settled = settled.sort_values(sort_col)
    settled["y"] = radiant_outcome(settled)

    series_exposure: Dict[str, float] = {}
    rows = []
    for _, t in settled.iterrows():
        p_model = t.get("p_lr") if not policy.use_nn else t.get("p_ensemble")
        if p_model is None or pd.isna(p_model):
            p_model = t.get("p_model", t.get("p_ensemble"))
        p_mkt = t.get("p_market") if "p_market" in t and not pd.isna(t.get("p_market")) else t.get("market_prob_radiant")
        rec = {"market_id": t["market_id"], "event_id": t.get("event_id"), "y": t["y"], "stake": 0.0, "pnl": 0.0, "side": None}
        if p_model is None or pd.isna(p_model) or p_mkt is None or pd.isna(p_mkt) or policy.is_decided(float(p_mkt)):
            rec["block"] = "sem preço/modelo ou mercado decidido"
            rows.append(rec)
            continue
        if int(t.get("game_time") or 0) > policy.max_game_time:
            rec["block"] = "timing"
            rows.append(rec)
            continue
        p_mkt = float(p_mkt)
        p_star = policy.combine(float(p_model), p_mkt)
        spread = float(t.get("spread") or 0.02)
        tick = float(t.get("tick_size") or 0.01)
        best = None
        for side, p_side, mid in (("radiant", p_star, p_mkt), ("dire", 1 - p_star, 1 - p_mkt)):
            if execution == "taker":
                maker = max(0.01, min(0.99, mid + spread / 2))
                fee = taker_fee_rate * maker * (1.0 - maker)
                eff = min(0.999, maker + fee)
            else:
                maker = max(0.01, min(0.99, mid - spread / 2 + (tick if spread > tick else 0.0)))
                eff = maker
            edge = p_side - mid
            ev = calculate_ev(p_side, 1.0 / eff)
            ok = (
                policy.side_allowed(float(p_model), side)
                and spread <= policy.max_spread
                and policy.min_price <= maker <= policy.max_price
                and edge >= policy.min_edge_pp
                and ev >= policy.min_ev
            )
            if ok and (best is None or ev > best[3]):
                best = (side, p_side, maker, ev, eff)
        if best is None:
            rec["block"] = "travas de preço/edge/EV/spread"
            rows.append(rec)
            continue
        side, p_side, maker, ev, eff = best
        ev_id = str(t.get("event_id"))
        cap = min(
            bankroll * policy.max_stake_pct_map,
            bankroll * policy.max_stake_pct_series - series_exposure.get(ev_id, 0.0),
        )
        stake = round(max(0.0, min(bankroll * calculate_kelly_fraction(p_side, 1.0 / eff) * policy.kelly_multiplier, cap)), 2)
        if stake < policy.min_order_usd:
            rec["block"] = "limite de exposição"
            rows.append(rec)
            continue
        series_exposure[ev_id] = series_exposure.get(ev_id, 0.0) + stake
        payout = t["y"] if side == "radiant" else 1.0 - t["y"]
        rec.update({"side": side, "p_star": round(p_star, 4), "price": round(maker, 4), "ev": round(ev, 4),
                    "stake": stake, "pnl": round(stake * (payout / eff - 1.0), 2), "block": None})
        rows.append(rec)
    return pd.DataFrame(rows)


def legacy_policy() -> TradingPolicy:
    """Aproximação da lógica pré-Fase 0 (para comparar no replay)."""
    return replace(
        TradingPolicy(),
        model_weight=1.0,
        min_edge_pp=-1.0,
        min_price=0.0,
        max_price=1.0,
        kelly_multiplier=0.25,
        max_stake_pct_map=0.05,
        max_stake_pct_series=1.0,
        max_open_exposure_pct=1.0,
        max_spread=0.12,
        min_liquidity_usd=0.0,
        max_game_time=240,
        use_nn=True,
        nn_weight=0.5,
        require_model_favors_side=False,
    )
