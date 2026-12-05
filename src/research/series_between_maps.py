"""E13 — Coerência série × mapa entre mapas (BO3 em 1–0) (T24).

Pré-registro: ``docs/HANDOFF_EXECUCAO_E10_E13.md``, seção 4.4.
* Faixa implícita (sem modelo): ``S_impl(p3) = p2 + (1 − p2) * p3``, com
  ``p3 ∈ [p2 − 0,10; p2 + 0,10] ∩ [0,02; 0,98]`` (ou ``p3_mkt ± 0,05`` se o mercado do mapa 3 existir).
* Desvio ``D``: distância com sinal de ``S`` até a faixa ``[S_lo, S_hi]`` (0 dentro dela).
* Custo de ida: taxa de taker nas duas pernas + 2 pp.
* H13a (portão): fração de BO3 em 1–0 com ``|D| > custo`` por ≥ 2 min seguidos (critério: ≥ 20%).
* H13b: convergência em 10 min do primeiro episódio ``|D| > custo``, limitada a ``[-1, 1]`` (critério: ≥ 0,5).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .stats import cluster_bootstrap, summarize_bootstrap

DEFAULT_FEE_RATE = 0.05


def implied_band(p2: float, p3_mkt: Optional[float] = None) -> Tuple[float, float]:
    """Faixa implícita ``[S_lo, S_hi]`` para série BO3 em 1–0."""
    if p3_mkt is not None and np.isfinite(p3_mkt):
        p3_lo = max(0.02, float(p3_mkt) - 0.05)
        p3_hi = min(0.98, float(p3_mkt) + 0.05)
    else:
        p3_lo = max(0.02, float(p2) - 0.10)
        p3_hi = min(0.98, float(p2) + 0.10)
    if p3_lo > p3_hi:
        p3_lo = p3_hi = float(np.clip(p2, 0.02, 0.98))
    return float(p2 + (1.0 - p2) * p3_lo), float(p2 + (1.0 - p2) * p3_hi)


def deviation_from_band(s_price: float, p2: float, p3_mkt: Optional[float] = None) -> float:
    """Desvio com sinal ``D`` de ``S`` até ``[S_lo, S_hi]`` (0 dentro da faixa)."""
    s_lo, s_hi = implied_band(p2, p3_mkt)
    if s_price > s_hi:
        return float(s_price - s_hi)
    if s_price < s_lo:
        return float(s_price - s_lo)
    return 0.0


def roundtrip_cost(s_price: float, p2: float, fee_rate: float = DEFAULT_FEE_RATE, spread_cost: float = 0.02) -> float:
    """Taxa de taker nas duas pernas + 2 pp."""
    fee_s = fee_rate * s_price * (1.0 - s_price)
    fee_p2 = fee_rate * p2 * (1.0 - p2)
    return float(fee_s + fee_p2 + spread_cost)


def _find_first_episode(times: np.ndarray, dev: np.ndarray, cost: np.ndarray, min_consec: int = 2) -> Optional[int]:
    above = np.abs(dev) > cost
    run = 0
    for i, flag in enumerate(above):
        if flag:
            run += 1
            if run >= min_consec:
                return i - min_consec + 1
        else:
            run = 0
    return None


def _price_10m_later(times: np.ndarray, dev: np.ndarray, start_idx: int, horizon_s: int = 600) -> Optional[float]:
    target_t = times[start_idx] + horizon_s
    # Primeiro ponto em >= target_t dentro de tolerância razoável (ou último até target_t + 120s)
    idx = int(np.searchsorted(times, target_t))
    if idx < len(times) and abs(times[idx] - target_t) <= 180:
        return float(dev[idx])
    if idx > start_idx and (times[idx - 1] - times[start_idx]) >= horizon_s - 120:
        return float(dev[idx - 1])
    return None


def run_e13(
    between_df: pd.DataFrame,
    min_share_gate: float = 0.20,
    fee_rate: float = DEFAULT_FEE_RATE,
    n_boot: int = 2000,
    seed: int = 201,
) -> Dict[str, Any]:
    """Avalia H13a (portão) e H13b (convergência em 10 min) sobre séries de 1 min entre mapa 1 e mapa 2."""
    if between_df is None or between_df.empty:
        return {
            "H13a": {"n": 0, "share_ge_cost": None, "passed": False, "reason": "sem dados entre mapas"},
            "H13b": {"n": 0, "estimate": None, "p_value": None, "reason": "sem dados entre mapas"},
        }

    df = between_df.dropna(subset=["event_id", "ts", "s_price", "p2"]).sort_values(["event_id", "ts"]).copy()
    has_p3 = "p3" in df.columns

    n_series = 0
    n_qualifying = 0
    episodes: List[Dict[str, Any]] = []

    for eid, grp in df.groupby("event_id", sort=False):
        if len(grp) < 2:
            continue
        n_series += 1
        times = grp["ts"].values.astype(np.float64)
        s_arr = grp["s_price"].values.astype(np.float64)
        p2_arr = grp["p2"].values.astype(np.float64)
        p3_arr = grp["p3"].values.astype(np.float64) if has_p3 else np.full(len(grp), np.nan)

        dev = np.array([
            deviation_from_band(s, p2, p3 if np.isfinite(p3) else None)
            for s, p2, p3 in zip(s_arr, p2_arr, p3_arr)
        ], dtype=np.float64)
        cost = np.array([roundtrip_cost(s, p2, fee_rate=fee_rate) for s, p2 in zip(s_arr, p2_arr)], dtype=np.float64)

        ep_idx = _find_first_episode(times, dev, cost, min_consec=2)
        if ep_idx is None:
            continue
        n_qualifying += 1

        d0 = float(dev[ep_idx])
        d10 = _price_10m_later(times, dev, ep_idx, horizon_s=600)
        if d10 is not None and abs(d0) > 1e-9:
            conv = float(np.clip((d0 - d10) / d0, -1.0, 1.0))
            episodes.append({"event_id": str(eid), "d0": d0, "d10": d10, "convergence": conv})

    if n_series == 0:
        return {
            "H13a": {"n": 0, "share_ge_cost": None, "passed": False, "reason": "nenhuma série válida"},
            "H13b": {"n": 0, "estimate": None, "p_value": None, "reason": "nenhuma série válida"},
        }

    share = float(n_qualifying / n_series)
    h13a = {
        "n": int(n_series),
        "n_qualifying": int(n_qualifying),
        "share_ge_cost": round(share, 5),
        "min_share": min_share_gate,
        "passed": bool(share >= min_share_gate),
    }

    if not h13a["passed"]:
        return {"H13a": h13a, "H13b": {"n": 0, "estimate": None, "p_value": None, "reason": "portão H13a falhou"}}
    if len(episodes) < 5:
        return {"H13a": h13a, "H13b": {"n": len(episodes), "estimate": None, "p_value": None, "reason": "menos de 5 episódios com +10 min"}}

    edf = pd.DataFrame(episodes)
    vals = edf["convergence"].values.astype(np.float64)
    g = edf["event_id"].values
    boot = cluster_bootstrap(lambda idx: vals[idx].mean(), len(vals), g, n_boot, seed)
    h13b = summarize_bootstrap(float(vals.mean()), boot, alternative="greater")
    h13b["n"] = int(len(edf))
    return {"H13a": h13a, "H13b": h13b}
