"""E10 — Mercado cedo: contraparte real e CLV executável (T24).

Pré-registro: ``docs/HANDOFF_EXECUCAO_E10_E13.md``, seção 4.1.
* H10a (portão descritivo): fração de mapas G1 com >= 200 USD de volume taker comprando o lado
  favorecido pelo modelo as-of a preço <= pr_t0(lado) - 3 pp antes de T-6h (critério: >= 30%).
* H10b: CLV executável em entradas {open, T-24h, T-6h} vs placebo permutado (200 permutações).
* H10c (diagnóstico): H10b(p_model_asof) - H10b(p_model_predraft).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .stats import cluster_bootstrap, summarize_bootstrap

DEFAULT_HORIZONS = ("open", "h24", "h6")
DEFAULT_FEE_RATE = 0.05


def _taker_fee(price: float, fee_rate: float = DEFAULT_FEE_RATE) -> float:
    return float(fee_rate * price * (1.0 - price))


def _model_col_for_horizon(horizon: str, prefer_asof: bool = True) -> str:
    if prefer_asof:
        return f"p_model_asof_{horizon}"
    return "p_model_predraft"


def _prepare_g1_maps(pairs_df: pd.DataFrame) -> pd.DataFrame:
    if pairs_df.empty:
        return pairs_df.copy()
    df = pairs_df.copy()
    if "game_number" in df.columns:
        df = df[pd.to_numeric(df["game_number"], errors="coerce") == 1].copy()
    df["market_id"] = df["market_id"].astype(str)
    return df.reset_index(drop=True)


def _index_trades_by_market(trades_df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    if trades_df is None or trades_df.empty:
        return {}
    tdf = trades_df.copy()
    tdf["market_id"] = tdf["market_id"].astype(str)
    tdf["ts"] = pd.to_numeric(tdf["ts"], errors="coerce")
    tdf["price"] = pd.to_numeric(tdf["price"], errors="coerce")
    if "size_usd" not in tdf.columns:
        tdf["size_usd"] = pd.to_numeric(tdf["size"], errors="coerce") * tdf["price"]
    else:
        tdf["size_usd"] = pd.to_numeric(tdf["size_usd"], errors="coerce")
    tdf = tdf.dropna(subset=["market_id", "ts", "price", "size_usd"]).sort_values("ts")
    return {mid: grp for mid, grp in tdf.groupby("market_id", sort=False)}


def h10a_gate(
    pairs_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    min_volume_usd: float = 200.0,
    min_share: float = 0.30,
    edge_min: float = 0.03,
) -> Dict[str, Any]:
    """H10a (portão descritivo): contraparte real antes de T-6h em mapas G1."""
    g1 = _prepare_g1_maps(pairs_df)
    if g1.empty or trades_df is None or trades_df.empty:
        return {"n": 0, "share_ge_min_vol": None, "passed": False, "reason": "sem dados G1 ou trades"}

    by_mkt = _index_trades_by_market(trades_df)
    vols: List[float] = []
    for _, row in g1.iterrows():
        mid = str(row["market_id"])
        pm = row.get("p_model_asof_h6")
        if pm is None or not np.isfinite(pm):
            pm = row.get("p_model_asof_open")
        pr_t0 = row.get("pr_t0")
        t0 = row.get("event_start") if np.isfinite(row.get("event_start", np.nan)) else row.get("start_time")
        if pm is None or pr_t0 is None or t0 is None:
            continue
        if not (np.isfinite(pm) and np.isfinite(pr_t0) and np.isfinite(t0)):
            continue
        fav_side = "radiant" if float(pm) >= 0.5 else "dire"
        pr_t0_side = float(pr_t0) if fav_side == "radiant" else 1.0 - float(pr_t0)
        max_price = pr_t0_side - edge_min
        cutoff_ts = float(t0) - 6 * 3600

        mtr = by_mkt.get(mid)
        if mtr is None or mtr.empty:
            vols.append(0.0)
            continue
        mask = (
            (mtr["side"].astype(str).str.upper() == "BUY")
            & (mtr["outcome_side"].astype(str).str.lower() == fav_side)
            & (mtr["ts"] <= cutoff_ts)
            & (mtr["price"] <= max_price)
        )
        vols.append(float(mtr.loc[mask, "size_usd"].sum()))

    if not vols:
        return {"n": 0, "share_ge_min_vol": None, "passed": False, "reason": "sem mapas G1 elegíveis"}
    arr = np.asarray(vols, dtype=np.float64)
    share = float((arr >= min_volume_usd).mean())
    return {
        "n": int(len(arr)),
        "min_volume_usd": min_volume_usd,
        "min_share": min_share,
        "share_ge_min_vol": round(share, 5),
        "median_volume_usd": round(float(np.median(arr)), 2),
        "mean_volume_usd": round(float(np.mean(arr)), 2),
        "passed": bool(share >= min_share),
    }


def _precompute_first_buys(
    g1: pd.DataFrame,
    by_mkt: Dict[str, pd.DataFrame],
    horizons: Sequence[str],
    price_band: Tuple[float, float] = (0.15, 0.85),
    window_s: int = 3600,
    default_fee_rate: float = DEFAULT_FEE_RATE,
) -> Dict[Tuple[int, str, str], Tuple[float, float, float]]:
    """Pré-calcula o primeiro preço BUY válido para cada ``(row_idx, horizon, side)``.

    Retorna ``{(row_idx, h, side): (entry_price, pr_t0_side, fee)}``. Independe das previsões do modelo.
    """
    cache: Dict[Tuple[int, str, str], Tuple[float, float, float]] = {}
    for row_idx, row in enumerate(g1.itertuples(index=False)):
        mid = str(getattr(row, "market_id"))
        mtr = by_mkt.get(mid)
        if mtr is None or mtr.empty:
            continue
        pr_t0 = getattr(row, "pr_t0", None)
        ev_st = getattr(row, "event_start", None)
        st_tm = getattr(row, "start_time", None)
        t0 = ev_st if (ev_st is not None and np.isfinite(ev_st)) else st_tm
        if pr_t0 is None or t0 is None or not (np.isfinite(pr_t0) and np.isfinite(t0)):
            continue
        pr_t0 = float(pr_t0)
        t0 = float(t0)
        fr_val = getattr(row, "fee_rate", np.nan)
        fee_rate = float(fr_val) if (fr_val is not None and np.isfinite(fr_val)) else default_fee_rate
        ot_val = getattr(row, "open_ts", np.nan)
        open_ts = float(ot_val) if (ot_val is not None and np.isfinite(ot_val)) else float(mtr["ts"].min())

        buys = mtr[mtr["side"].astype(str).str.upper() == "BUY"]
        if buys.empty:
            continue
        ts_arr = buys["ts"].values
        side_arr = buys["outcome_side"].astype(str).str.lower().values
        price_arr = buys["price"].values

        for h in horizons:
            if h == "open":
                t_start = open_ts
            elif h == "h24":
                t_start = t0 - 24 * 3600
            elif h == "h6":
                t_start = t0 - 6 * 3600
            else:
                continue
            in_win = (ts_arr >= t_start) & (ts_arr <= t_start + window_s)
            if not in_win.any():
                continue
            for side in ("radiant", "dire"):
                m = in_win & (side_arr == side)
                if not m.any():
                    continue
                entry_price = float(price_arr[m][0])
                if not (price_band[0] <= entry_price <= price_band[1]):
                    continue
                pr_t0_side = pr_t0 if side == "radiant" else 1.0 - pr_t0
                fee = _taker_fee(entry_price, fee_rate)
                cache[(row_idx, h, side)] = (entry_price, pr_t0_side, fee)
    return cache


def _entries_from_cache(
    g1: pd.DataFrame,
    cache: Dict[Tuple[int, str, str], Tuple[float, float, float]],
    model_arrays: Dict[str, np.ndarray],
    horizons: Sequence[str],
    edge_min: float = 0.03,
) -> pd.DataFrame:
    event_ids = g1["event_id"].astype(str).values if "event_id" in g1.columns else g1["market_id"].astype(str).values
    market_ids = g1["market_id"].astype(str).values
    rows: List[Dict[str, Any]] = []
    n_rows = len(g1)
    for h in horizons:
        pm_arr = model_arrays[h]
        for row_idx in range(n_rows):
            pm_raw = pm_arr[row_idx]
            if not np.isfinite(pm_raw):
                continue
            pm_rad = float(pm_raw)
            fav_side = "radiant" if pm_rad >= 0.5 else "dire"
            pm_side = pm_rad if fav_side == "radiant" else 1.0 - pm_rad
            item = cache.get((row_idx, h, fav_side))
            if item is None:
                continue
            entry_price, pr_t0_side, fee = item
            if (pm_side - entry_price) < edge_min:
                continue
            rows.append({
                "market_id": market_ids[row_idx],
                "event_id": event_ids[row_idx],
                "horizon": h,
                "side": fav_side,
                "entry_price": entry_price,
                "close_price": pr_t0_side,
                "taker_fee": fee,
                "clv_exec": pr_t0_side - entry_price - fee,
            })
    return pd.DataFrame(rows)


def h10b_executable_clv(
    pairs_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    horizons: Sequence[str] = DEFAULT_HORIZONS,
    prefer_asof: bool = True,
    edge_min: float = 0.03,
    n_perm: int = 200,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """H10b: CLV executável no mercado cedo vs modelo placebo (previsões permutadas)."""
    g1 = _prepare_g1_maps(pairs_df)
    if g1.empty or trades_df is None or trades_df.empty:
        return {"n": 0, "estimate": None, "p_value": None, "reason": "sem dados G1 ou trades"}

    by_mkt = _index_trades_by_market(trades_df)
    model_cols = {h: _model_col_for_horizon(h, prefer_asof=prefer_asof) for h in horizons}
    present = [h for h in horizons if model_cols[h] in g1.columns]
    if not present:
        return {"n": 0, "estimate": None, "p_value": None, "reason": "colunas de modelo ausentes"}

    cache = _precompute_first_buys(g1, by_mkt, present)
    base_arrays = {h: pd.to_numeric(g1[model_cols[h]], errors="coerce").values.astype(np.float64) for h in present}
    entries = _entries_from_cache(g1, cache, base_arrays, present, edge_min=edge_min)
    if len(entries) < 5:
        return {"n": int(len(entries)), "estimate": None, "p_value": None, "reason": "menos de 5 entradas executáveis"}

    obs_mean = float(entries["clv_exec"].mean())

    rng = np.random.default_rng(seed)
    placebo_means = np.empty(n_perm, dtype=np.float64)
    n_g1 = len(g1)
    for i in range(n_perm):
        perm_idx = rng.permutation(n_g1)
        perm_arrays = {h: base_arrays[h][perm_idx] for h in present}
        p_ent = _entries_from_cache(g1, cache, perm_arrays, present, edge_min=edge_min)
        placebo_means[i] = float(p_ent["clv_exec"].mean()) if len(p_ent) >= 3 else np.nan

    valid_placebo = placebo_means[np.isfinite(placebo_means)]
    if len(valid_placebo) == 0:
        return {"n": int(len(entries)), "estimate": None, "p_value": None, "reason": "placebo sem entradas"}

    placebo_avg = float(valid_placebo.mean())
    diff_arr = entries["clv_exec"].values.astype(np.float64) - placebo_avg
    boot = cluster_bootstrap(lambda idx: diff_arr[idx].mean(), len(diff_arr), entries["event_id"].values, n_boot, seed)
    res = summarize_bootstrap(obs_mean - placebo_avg, boot, alternative="greater")
    p_perm = float((np.sum(valid_placebo >= obs_mean) + 1) / (len(valid_placebo) + 1))

    by_h = {
        h: {
            "n": int((entries["horizon"] == h).sum()),
            "mean_clv_exec": round(float(entries.loc[entries["horizon"] == h, "clv_exec"].mean()), 5),
        }
        for h in present if (entries["horizon"] == h).any()
    }
    res.update({
        "n": int(len(entries)),
        "mean_clv_exec": round(obs_mean, 5),
        "placebo_mean": round(placebo_avg, 5),
        "p_perm": round(p_perm, 5),
        "p_value": round(p_perm, 5),
        "n_perm": int(len(valid_placebo)),
        "by_horizon": by_h,
    })
    return res


def h10c_leakage_diagnostic(
    pairs_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    horizons: Sequence[str] = DEFAULT_HORIZONS,
    n_perm: int = 100,
    n_boot: int = 500,
    seed: int = 43,
) -> Dict[str, Any]:
    """H10c (diagnóstico): diferença entre H10b as-of e H10b com p_model_predraft atual."""
    res_asof = h10b_executable_clv(pairs_df, trades_df, horizons=horizons, prefer_asof=True, n_perm=n_perm, n_boot=n_boot, seed=seed)
    res_curr = h10b_executable_clv(pairs_df, trades_df, horizons=horizons, prefer_asof=False, n_perm=n_perm, n_boot=n_boot, seed=seed)
    e_asof = res_asof.get("estimate")
    e_curr = res_curr.get("estimate")
    diff = None if (e_asof is None or e_curr is None) else round(float(e_asof - e_curr), 5)
    return {
        "asof_estimate": e_asof,
        "current_predraft_estimate": e_curr,
        "diff_asof_minus_current": diff,
        "asof": res_asof,
        "current_predraft": res_curr,
    }


def run_e10(
    pairs_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    n_perm: int = 200,
    n_boot: int = 2000,
) -> Dict[str, Any]:
    """Executa o portão H10a, a hipótese H10b e o diagnóstico H10c."""
    gate = h10a_gate(pairs_df, trades_df)
    if not gate.get("passed"):
        h10b = {"n": 0, "estimate": None, "p_value": None, "reason": "portão H10a falhou"}
        h10c = {"reason": "portão H10a falhou"}
    else:
        h10b = h10b_executable_clv(pairs_df, trades_df, n_perm=n_perm, n_boot=n_boot)
        h10c = h10c_leakage_diagnostic(pairs_df, trades_df, n_perm=min(n_perm, 100), n_boot=min(n_boot, 500))
    return {"H10a": gate, "H10b": h10b, "H10c": h10c}
