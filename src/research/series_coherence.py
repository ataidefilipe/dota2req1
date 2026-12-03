"""E7 — coerência entre o mercado da série e o mercado do mapa 1 (T18).

Se os mapas fossem independentes com a mesma probabilidade ``p``, o preço da série deveria ser
``f(p)`` = P(vencer primeiro k = ⌈n/2⌉ mapas). Mercados relacionados que não batem entre si são uma
ineficiência clássica de mercados preditivos. Na prática os mapas não são iid (escolha de lado,
momentum), então a pergunta é empírica:

**H7**: ``y_série ~ logit(p_série) + δ·logit(f(p_mapa1))`` — δ ≠ 0 significa que o implícito pelo
mapa 1 carrega informação que o preço da série não tem (ou vice-versa, se δ < 0).

BO1 é trivial (série = mapa) e BO2 tem empate; só BO3/BO5 entram.
"""

from math import comb
from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .stats import cluster_bootstrap, logit, row_log_loss, summarize_bootstrap


def implied_series_prob(p_map, best_of: int) -> np.ndarray:
    """P(vencer a série) com mapas iid de probabilidade ``p_map`` (BO ímpar)."""
    if best_of % 2 == 0 or best_of < 1:
        raise ValueError("best_of deve ser ímpar (BO2 tem empate)")
    p = np.clip(np.asarray(p_map, dtype=np.float64), 0.0, 1.0)
    k = best_of // 2 + 1
    total = np.zeros_like(p)
    for j in range(k):  # j = mapas perdidos antes da k-ésima vitória
        total = total + comb(k - 1 + j, j) * p ** k * (1 - p) ** j
    return total


def series_frame(series_df: pd.DataFrame, horizon: str = "t0") -> pd.DataFrame:
    if series_df is None or series_df.empty:
        return pd.DataFrame()
    df = series_df.copy()
    df["best_of"] = pd.to_numeric(df.get("best_of"), errors="coerce")
    df = df[df["best_of"].isin([3, 5])]
    ps = pd.to_numeric(df.get(f"p_series_{horizon}"), errors="coerce")
    pm = pd.to_numeric(df.get(f"p_map1_{horizon}"), errors="coerce")
    y = pd.to_numeric(df.get("series_a_won"), errors="coerce")
    ok = ps.notna() & pm.notna() & y.isin([0, 1])
    df = df[ok.values].copy()
    if df.empty:
        return df
    df["_ps"] = ps[ok].values
    df["_y"] = y[ok].values.astype(float)
    df["_implied"] = [float(implied_series_prob(p, int(bo))) for p, bo in zip(pm[ok].values, df["best_of"].values)]
    df["_gap"] = df["_ps"] - df["_implied"]
    return df


def _delta(zs: np.ndarray, zi: np.ndarray, y: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return np.nan
    m = LogisticRegression(C=1e4, max_iter=1000).fit(np.column_stack([zs, zi]), y)
    return float(m.coef_[0][1])


def h7_series_test(series_df: pd.DataFrame, horizon: str = "t0", n_boot: int = 1000, seed: int = 7,
                   min_rows: int = 40) -> Dict[str, Any]:
    df = series_frame(series_df, horizon)
    base: Dict[str, Any] = {"horizon": horizon, "n": int(len(df))}
    if len(df) < min_rows:
        base.update({"estimate": None, "p_value": None, "reason": f"menos de {min_rows} séries BO3/BO5"})
        return base
    zs, zi, y = logit(df["_ps"].values), logit(df["_implied"].values), df["_y"].values
    est = _delta(zs, zi, y)
    boot = cluster_bootstrap(lambda idx: _delta(zs[idx], zi[idx], y[idx]), len(y), None, n_boot, seed)
    out = summarize_bootstrap(est, boot, alternative="two-sided")
    out.update(base)
    gap = df["_gap"].values
    out.update({
        "ll_series_price": round(float(row_log_loss(y, df["_ps"].values).mean()), 5),
        "ll_implied_from_map1": round(float(row_log_loss(y, df["_implied"].values).mean()), 5),
        "mean_abs_gap": round(float(np.mean(np.abs(gap))), 4),
        "mean_gap": round(float(np.mean(gap)), 4),
        "share_gap_over_3pp": round(float(np.mean(np.abs(gap) > 0.03)), 4),
    })
    return out
