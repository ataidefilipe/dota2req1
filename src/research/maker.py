"""E11 — Provisão de liquidez (maker) pré-jogo (T24).

Pré-registro: ``docs/HANDOFF_EXECUCAO_E10_E13.md``, seção 4.2.
* H11a: média ponderada (USD) do markout no horn (m_horn) > 0,5 pp sobre todos os trades pré-jogo.
* H11b: m_horn quando o modelo concorda com o lado do maker > m_horn quando discorda.
* H11c: simulação conservadora cotando p_justo ± delta (delta=2 pp principal; 1 e 3 pp secundários)
  entre T-6h e horn - 2 min, tamanho <= 50 USD, uma posição por mapa e lado.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..model.market_residual import fit_market_blend
from .preregistration import REGIME_START_TS
from .stats import cluster_bootstrap, logit, sigmoid, summarize_bootstrap


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    w_sum = float(np.sum(weights))
    if w_sum <= 0:
        return float("nan")
    return float(np.sum(values * weights) / w_sum)


def price_from_series(history: Sequence[Tuple[int, float]], ts: float) -> Optional[float]:
    """Último preço negociado no histórico ordenado ``[(t, p_rad), ...]`` até ``ts`` (inclusive)."""
    if not history:
        return None
    best: Optional[float] = None
    for t, p in history:
        if t <= ts:
            best = p
        else:
            break
    return best


def compute_markouts(
    trades_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    price_histories: Dict[str, List[Tuple[int, float]]],
    horizons_s: Tuple[int, ...] = (300, 3600),
) -> pd.DataFrame:
    """Calcula markouts do maker (5m, 60m, horn e liquidação) para trades pré-jogo."""
    if trades_df is None or trades_df.empty or maps_df is None or maps_df.empty:
        return pd.DataFrame()

    maps = maps_df.copy()
    maps["market_id"] = maps["market_id"].astype(str)
    meta = maps.set_index("market_id").to_dict("index")

    rows: List[Dict[str, Any]] = []
    for tr in trades_df.itertuples(index=False):
        mid = str(getattr(tr, "market_id"))
        info = meta.get(mid)
        if info is None:
            continue
        horn_ts = info.get("horn_est")
        if horn_ts is None or not np.isfinite(horn_ts):
            horn_ts = info.get("start_time")
        if horn_ts is None or not np.isfinite(horn_ts):
            continue
        horn_ts = float(horn_ts)
        ts = float(getattr(tr, "ts"))
        if ts >= horn_ts:
            continue  # estritamente pré-jogo

        hist = price_histories.get(mid) or []
        p_horn_rad = info.get("p_horn")
        if p_horn_rad is None or not np.isfinite(p_horn_rad):
            p_horn_rad = price_from_series(hist, horn_ts)
        if p_horn_rad is None or not np.isfinite(p_horn_rad):
            continue

        taker_side = str(getattr(tr, "side")).upper()
        if taker_side not in ("BUY", "SELL"):
            continue
        outcome_side = str(getattr(tr, "outcome_side")).lower()
        p_trade = float(getattr(tr, "price"))
        size = float(getattr(tr, "size"))
        size_usd = float(getattr(tr, "size_usd", size * p_trade))
        if size_usd <= 0:
            continue

        sign = 1.0 if taker_side == "BUY" else -1.0  # +1 se maker vendeu; -1 se maker comprou

        def _token_price(p_rad: Optional[float]) -> Optional[float]:
            if p_rad is None or not np.isfinite(p_rad):
                return None
            return float(p_rad) if outcome_side == "radiant" else 1.0 - float(p_rad)

        p_horn_tok = _token_price(float(p_horn_rad))
        m_horn = sign * (p_trade - p_horn_tok)

        p_t_rad = price_from_series(hist, ts)
        p_t_tok = _token_price(p_t_rad) if p_t_rad is not None else p_trade

        y_rad = info.get("y")
        m_settle = None
        if y_rad is not None and np.isfinite(y_rad):
            y_tok = float(y_rad) if outcome_side == "radiant" else 1.0 - float(y_rad)
            m_settle = sign * (p_trade - y_tok)

        rec: Dict[str, Any] = {
            "market_id": mid,
            "event_id": str(info.get("event_id") or mid),
            "ts": ts,
            "horn_ts": horn_ts,
            "taker_side": taker_side,
            "outcome_side": outcome_side,
            "price": p_trade,
            "size": size,
            "size_usd": size_usd,
            "p_market_t": p_t_tok,
            "m_horn": m_horn,
            "m_settle": m_settle,
            "p_model_asof": info.get("p_model_asof_h6") if np.isfinite(info.get("p_model_asof_h6", np.nan)) else info.get("p_model_predraft"),
            "y_rad": y_rad,
        }
        for hs in horizons_s:
            p_fut = price_from_series(hist, min(ts + hs, horn_ts))
            p_fut_tok = _token_price(p_fut)
            rec[f"m_{hs}s"] = None if p_fut_tok is None else sign * (p_trade - p_fut_tok)
        rows.append(rec)

    return pd.DataFrame(rows)


def h11a_markout_test(markouts_df: pd.DataFrame, n_boot: int = 2000, seed: int = 101) -> Dict[str, Any]:
    """H11a: média ponderada de m_horn sobre todos os trades pré-jogo desde o corte."""
    if markouts_df is None or len(markouts_df) < 10:
        return {"n": 0 if markouts_df is None else int(len(markouts_df)), "estimate": None, "p_value": None, "reason": "menos de 10 trades"}
    m = markouts_df["m_horn"].values.astype(np.float64)
    w = markouts_df["size_usd"].values.astype(np.float64)
    g = markouts_df["event_id"].values
    est = _weighted_mean(m, w)
    boot = cluster_bootstrap(lambda idx: _weighted_mean(m[idx], w[idx]), len(m), g, n_boot, seed)
    res = summarize_bootstrap(est, boot, alternative="greater")
    res["n"] = int(len(m))
    res["total_volume_usd"] = round(float(np.sum(w)), 2)
    for col in ("m_300s", "m_3600s", "m_settle"):
        if col in markouts_df.columns:
            sub = markouts_df[markouts_df[col].notna()]
            if len(sub) >= 10:
                res[f"{col}_wmean"] = round(_weighted_mean(sub[col].values.astype(np.float64), sub["size_usd"].values.astype(np.float64)), 5)
    return res


def fit_frozen_blend_pre_cutoff(
    pairs_df: pd.DataFrame,
    cutoff_ts: int = REGIME_START_TS,
    model_col: str = "p_model_predraft",
) -> Dict[str, Any]:
    """Ajusta o blend logístico estritamente antes do corte de regime (para uso congelado em H11b/H11c)."""
    if pairs_df.empty or model_col not in pairs_df.columns:
        return {"a": 0.0, "b": 1.0, "c": 0.0, "fallback": True}
    ts_col = "event_start" if "event_start" in pairs_df.columns else "start_time"
    ts = pd.to_numeric(pairs_df[ts_col], errors="coerce")
    pre = pairs_df[ts < cutoff_ts].dropna(subset=["p_market", model_col, "y"]).sort_values(ts_col)
    if len(pre) < 100:
        return {"a": 0.0, "b": 1.0, "c": 0.0, "fallback": True, "n_fit": int(len(pre))}
    res = fit_market_blend(
        pre["p_market"].values,
        pre[model_col].values,
        pre["y"].values,
        n_boot=200,
        groups=pre["event_id"].values if "event_id" in pre.columns else None,
    )
    if "market_coef" not in res or "model_coef" not in res:
        return {"a": 0.0, "b": 1.0, "c": 0.0, "fallback": True, "reason": res.get("reason")}
    return {
        "a": float(res["intercept"]),
        "b": float(res["market_coef"]),
        "c": float(res["model_coef"]),
        "n_fit": int(res["n"]),
        "fallback": False,
    }


def _apply_blend(p_mkt: np.ndarray, p_mod: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
    z = params["a"] + params["b"] * logit(p_mkt) + params["c"] * logit(p_mod)
    return np.clip(sigmoid(z), 1e-4, 1.0 - 1e-4)


def h11b_model_filter_test(
    markouts_df: pd.DataFrame,
    blend_params: Dict[str, Any],
    n_boot: int = 2000,
    seed: int = 102,
) -> Dict[str, Any]:
    """H11b: m_horn(concorda) − m_horn(discorda) com preço justo congelado antes do corte."""
    if markouts_df is None or markouts_df.empty:
        return {"n": 0, "estimate": None, "p_value": None, "reason": "sem markouts"}
    sub = markouts_df[markouts_df["p_model_asof"].notna() & markouts_df["p_market_t"].notna()].copy()
    if len(sub) < 10:
        return {"n": int(len(sub)), "estimate": None, "p_value": None, "reason": "menos de 10 trades com modelo"}

    pm_rad = sub["p_model_asof"].values.astype(np.float64)
    is_rad = (sub["outcome_side"].astype(str).str.lower() == "radiant").values
    pm_tok = np.where(is_rad, pm_rad, 1.0 - pm_rad)
    p_mkt_tok = sub["p_market_t"].values.astype(np.float64)
    p_fair = _apply_blend(p_mkt_tok, pm_tok, blend_params)

    maker_sold = (sub["taker_side"] == "BUY").values
    p_trade = sub["price"].values.astype(np.float64)
    concorda = np.where(maker_sold, p_fair < p_trade, p_fair > p_trade)
    if concorda.sum() < 5 or (~concorda).sum() < 5:
        return {"n": int(len(sub)), "estimate": None, "p_value": None, "reason": "um dos grupos tem < 5 trades"}

    m = sub["m_horn"].values.astype(np.float64)
    w = sub["size_usd"].values.astype(np.float64)
    g = sub["event_id"].values

    def _diff(idx: np.ndarray) -> float:
        c = concorda[idx]
        if c.sum() == 0 or (~c).sum() == 0:
            return float("nan")
        return _weighted_mean(m[idx][c], w[idx][c]) - _weighted_mean(m[idx][~c], w[idx][~c])

    est = _diff(np.arange(len(sub)))
    boot = cluster_bootstrap(_diff, len(sub), g, n_boot, seed)
    res = summarize_bootstrap(est, boot, alternative="greater")
    res.update({
        "n": int(len(sub)),
        "n_concorda": int(concorda.sum()),
        "n_discorda": int((~concorda).sum()),
        "mean_concorda": round(_weighted_mean(m[concorda], w[concorda]), 5),
        "mean_discorda": round(_weighted_mean(m[~concorda], w[~concorda]), 5),
    })
    return res


def h11c_maker_simulation(
    trades_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    price_histories: Dict[str, List[Tuple[int, float]]],
    blend_params: Dict[str, Any],
    delta: float = 0.02,
    max_size_usd: float = 50.0,
    n_boot: int = 2000,
    seed: int = 103,
) -> Dict[str, Any]:
    """H11c: simulação conservadora cotando p_justo ± delta de T-6h até horn - 2 min."""
    if trades_df is None or trades_df.empty or maps_df is None or maps_df.empty:
        return {"n": 0, "estimate": None, "p_value": None, "reason": "sem dados"}

    maps = maps_df.copy()
    maps["market_id"] = maps["market_id"].astype(str)
    meta = maps.set_index("market_id").to_dict("index")

    tdf = trades_df.copy()
    tdf["market_id"] = tdf["market_id"].astype(str)
    tdf = tdf.sort_values("ts")

    map_rois: List[Dict[str, Any]] = []
    for mid, grp in tdf.groupby("market_id", sort=False):
        info = meta.get(mid)
        if info is None:
            continue
        horn_ts = info.get("horn_est")
        t0 = info.get("event_start") if np.isfinite(info.get("event_start", np.nan)) else info.get("start_time")
        y_rad = info.get("y")
        pm_rad = info.get("p_model_asof_h6") if np.isfinite(info.get("p_model_asof_h6", np.nan)) else info.get("p_model_predraft")
        if horn_ts is None or t0 is None or y_rad is None or pm_rad is None:
            continue
        if not (np.isfinite(horn_ts) and np.isfinite(t0) and np.isfinite(y_rad) and np.isfinite(pm_rad)):
            continue

        win_start = float(t0) - 6 * 3600
        win_end = float(horn_ts) - 120.0
        hist = price_histories.get(mid) or []
        sub_tr = grp[(grp["ts"] >= win_start) & (grp["ts"] <= win_end)]
        if sub_tr.empty:
            continue

        filled_keys = set()
        total_pnl = 0.0
        total_risk = 0.0
        for tr in sub_tr.itertuples(index=False):
            side_tok = str(getattr(tr, "outcome_side")).lower()
            if side_tok not in ("radiant", "dire"):
                continue
            taker_side = str(getattr(tr, "side")).upper()
            if taker_side not in ("BUY", "SELL"):
                continue
            key = (side_tok, "ask" if taker_side == "BUY" else "bid")
            if key in filled_keys:
                continue

            ts = float(getattr(tr, "ts"))
            p_mkt_rad = price_from_series(hist, ts)
            if p_mkt_rad is None:
                continue
            p_mkt_tok = p_mkt_rad if side_tok == "radiant" else 1.0 - p_mkt_rad
            pm_tok = float(pm_rad) if side_tok == "radiant" else 1.0 - float(pm_rad)
            p_fair = float(_apply_blend(np.array([p_mkt_tok]), np.array([pm_tok]), blend_params)[0])

            p_tr = float(getattr(tr, "price"))
            tr_usd = float(getattr(tr, "size_usd", float(getattr(tr, "size")) * p_tr))
            y_tok = float(y_rad) if side_tok == "radiant" else 1.0 - float(y_rad)

            if taker_side == "BUY":
                q_ask = min(0.99, p_fair + delta)
                if p_tr > q_ask:
                    stake_risk = min(tr_usd, max_size_usd)
                    shares = stake_risk / max(1.0 - q_ask, 1e-4)
                    pnl = shares * (q_ask - y_tok)
                    total_pnl += pnl
                    total_risk += stake_risk
                    filled_keys.add(key)
            else:
                q_bid = max(0.01, p_fair - delta)
                if p_tr < q_bid:
                    stake_risk = min(tr_usd, max_size_usd)
                    shares = stake_risk / max(q_bid, 1e-4)
                    pnl = shares * (y_tok - q_bid)
                    total_pnl += pnl
                    total_risk += stake_risk
                    filled_keys.add(key)

        if total_risk > 0:
            map_rois.append({
                "market_id": mid,
                "event_id": str(info.get("event_id") or mid),
                "roi": total_pnl / total_risk,
                "pnl": total_pnl,
                "risk": total_risk,
                "n_fills": len(filled_keys),
            })

    if len(map_rois) < 5:
        return {"n": len(map_rois), "delta": delta, "estimate": None, "p_value": None, "reason": "menos de 5 mapas com fill"}

    rdf = pd.DataFrame(map_rois)
    rois = rdf["roi"].values.astype(np.float64)
    g = rdf["event_id"].values
    boot = cluster_bootstrap(lambda idx: rois[idx].mean(), len(rois), g, n_boot, seed)
    res = summarize_bootstrap(float(rois.mean()), boot, alternative="greater")
    res.update({
        "n": int(len(rdf)),
        "delta": delta,
        "total_pnl_usd": round(float(rdf["pnl"].sum()), 2),
        "total_risk_usd": round(float(rdf["risk"].sum()), 2),
        "mean_fills_per_map": round(float(rdf["n_fills"].mean()), 2),
    })
    return res


def run_e11(
    trades_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    price_histories: Dict[str, List[Tuple[int, float]]],
    blend_params: Dict[str, Any],
    n_boot: int = 2000,
) -> Dict[str, Any]:
    """Executa H11a, H11b e H11c (com delta=2 pp principal e 1/3 pp secundários)."""
    markouts = compute_markouts(trades_df, maps_df, price_histories)
    h11a = h11a_markout_test(markouts, n_boot=n_boot)
    h11b = h11b_model_filter_test(markouts, blend_params, n_boot=n_boot)
    h11c = h11c_maker_simulation(trades_df, maps_df, price_histories, blend_params, delta=0.02, n_boot=n_boot)
    h11c_grid = {
        f"delta_{int(d * 100)}pp": h11c_maker_simulation(
            trades_df, maps_df, price_histories, blend_params, delta=d, n_boot=min(n_boot, 500)
        )
        for d in (0.01, 0.02, 0.03)
    }
    return {"H11a": h11a, "H11b": h11b, "H11c": h11c, "H11c_sensitivity": h11c_grid}
