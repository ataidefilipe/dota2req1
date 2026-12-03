"""Diagnósticos de base mercado × modelo (seção 1.3 do plano) — reproduzíveis (T20).

Todos descritivos: não decidem nada (o que decide são as hipóteses pré-registradas). Servem para
acompanhar se o quadro muda com mais amostra.
"""

import re
from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from .stats import cluster_bootstrap, logit, row_log_loss, summarize_bootstrap

TIER1_RE = re.compile(r"International|Riyadh|Esports World Cup|PGL|DreamLeague|ESL|BLAST|FISSURE|"
                      r"BetBoom Dacha|Clavision|Major", re.I)


def _num(df: pd.DataFrame, col: str) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), np.nan)
    return pd.to_numeric(df[col], errors="coerce").values.astype(np.float64)


def _metrics(y: np.ndarray, p: np.ndarray) -> Dict[str, Any]:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    out = {"log_loss": round(float(row_log_loss(y, p).mean()), 5),
           "brier": round(float(np.mean((p - y) ** 2)), 5), "std": round(float(np.std(p)), 4)}
    out["auc"] = round(float(roc_auc_score(y, p)), 4) if len(np.unique(y)) > 1 else None
    return out


def overall(df: pd.DataFrame, model_col: str = "p_model", n_boot: int = 1000) -> Dict[str, Any]:
    y, pk, pm = _num(df, "y"), _num(df, "p_market"), _num(df, model_col)
    ok = np.isfinite(y) & np.isfinite(pk) & np.isfinite(pm)
    y, pk, pm = y[ok], pk[ok], pm[ok]
    if len(y) < 10:
        return {"n": int(len(y))}
    delta = row_log_loss(y, pm) - row_log_loss(y, pk)
    g = df["event_id"].values[ok] if "event_id" in df.columns else None
    boot = cluster_bootstrap(lambda idx: delta[idx].mean(), len(delta), g, n_boot, 0)
    return {
        "n": int(len(y)),
        "n_events": int(len(np.unique(g))) if g is not None else None,
        "market": _metrics(y, pk),
        "model": _metrics(y, pm),
        "delta_ll_model_minus_market": summarize_bootstrap(float(delta.mean()), boot),
        "corr_logit": round(float(np.corrcoef(logit(pk), logit(pm))[0, 1]), 4),
    }


def by_group(df: pd.DataFrame, key: pd.Series, model_col: str = "p_model", min_n: int = 30) -> Dict[str, Any]:
    out = {}
    y, pk, pm = _num(df, "y"), _num(df, "p_market"), _num(df, model_col)
    for k in pd.unique(key.dropna()):
        m = (key == k).values & np.isfinite(y) & np.isfinite(pk) & np.isfinite(pm)
        if m.sum() < min_n:
            continue
        out[str(k)] = {"n": int(m.sum()), "ll_market": round(float(row_log_loss(y[m], pk[m]).mean()), 5),
                       "ll_model": round(float(row_log_loss(y[m], pm[m]).mean()), 5)}
    return out


def calibration(df: pd.DataFrame, model_col: str = "p_model") -> Dict[str, Any]:
    y, pk, pm = _num(df, "y"), _num(df, "p_market"), _num(df, model_col)
    bins = [0, .2, .35, .45, .55, .65, .8, 1.0001]
    out = {}
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (pk >= lo) & (pk < hi) & np.isfinite(y)
        if m.sum():
            out[f"{lo:.2f}-{min(hi, 1):.2f}"] = {"n": int(m.sum()), "p_market": round(float(pk[m].mean()), 4),
                                                "observed": round(float(y[m].mean()), 4),
                                                "p_model": round(float(np.nanmean(pm[m])), 4)}
    return out


def disagreement(df: pd.DataFrame, model_col: str = "p_model") -> Dict[str, Any]:
    y, pk, pm = _num(df, "y"), _num(df, "p_market"), _num(df, model_col)
    d = pm - pk
    out = {}
    for lo, hi in [(-1, -.10), (-.10, -.04), (-.04, .04), (.04, .10), (.10, 1)]:
        m = (d >= lo) & (d < hi) & np.isfinite(y)
        if m.sum():
            out[f"{lo:+.2f}..{hi:+.2f}"] = {"n": int(m.sum()), "p_market": round(float(pk[m].mean()), 4),
                                            "p_model": round(float(pm[m].mean()), 4),
                                            "observed": round(float(y[m].mean()), 4)}
    big = np.abs(d) >= 0.10
    if big.sum():
        fav_rad = pk >= 0.5
        backs_dog = ((d > 0) & ~fav_rad) | ((d < 0) & fav_rad)
        mdog, mfav = big & backs_dog, big & ~backs_dog
        out["big_disagreements"] = {
            "n": int(big.sum()),
            "share_model_backs_underdog": round(float(backs_dog[big].mean()), 4),
            "ll_market_when_backs_dog": round(float(row_log_loss(y[mdog], pk[mdog]).mean()), 5) if mdog.sum() else None,
            "ll_model_when_backs_dog": round(float(row_log_loss(y[mdog], pm[mdog]).mean()), 5) if mdog.sum() else None,
            "ll_market_when_backs_fav": round(float(row_log_loss(y[mfav], pk[mfav]).mean()), 5) if mfav.sum() else None,
            "ll_model_when_backs_fav": round(float(row_log_loss(y[mfav], pm[mfav]).mean()), 5) if mfav.sum() else None,
        }
    return out


def g1_reaction(df: pd.DataFrame) -> Dict[str, Any]:
    """O mercado precifica o resultado do G1 no G2? (ótica team_a: p_a, a_won)."""
    need = {"event_id", "game_number", "p_a", "a_won"}
    if not need.issubset(df.columns):
        return {}
    g1 = df[df.game_number == 1].drop_duplicates("event_id").set_index("event_id")
    g2 = df[df.game_number == 2].drop_duplicates("event_id").set_index("event_id")
    ev = g1.index.intersection(g2.index)
    if len(ev) < 30:
        return {"n": int(len(ev))}
    p2 = np.clip(g2.loc[ev, "p_a"].astype(float).values, 1e-4, 1 - 1e-4)
    w1 = g1.loc[ev, "a_won"].astype(float).values
    w2 = g2.loc[ev, "a_won"].astype(float).values
    lr = LogisticRegression(C=1e4, max_iter=1000).fit(np.column_stack([logit(p2), 2 * w1 - 1]), w2)
    return {"n": int(len(ev)), "coef_logit_price_g2": round(float(lr.coef_[0][0]), 4),
            "coef_won_g1": round(float(lr.coef_[0][1]), 4),
            "resid_if_won_g1": round(float((w2 - p2)[w1 == 1].mean()), 4),
            "resid_if_lost_g1": round(float((w2 - p2)[w1 == 0].mean()), 4)}


def price_band_roi(df: pd.DataFrame) -> Dict[str, Any]:
    y, pk = _num(df, "y"), _num(df, "p_market")
    prices = np.concatenate([pk, 1 - pk])
    wins = np.concatenate([y == 1, y == 0])
    ok = np.isfinite(prices)
    pnl = np.where(wins, (1 - prices) / np.clip(prices, 1e-4, None), -1.0)
    out = {}
    for lo, hi in [(0, .25), (.25, .4), (.4, .5), (.5, .6), (.6, .75), (.75, 1.0001)]:
        m = ok & (prices >= lo) & (prices < hi)
        if m.sum():
            out[f"{lo:.2f}-{min(hi, 1):.2f}"] = {"n": int(m.sum()), "roi": round(float(pnl[m].mean()), 4)}
    return out


def tournament_tier(df: pd.DataFrame, model_col: str = "p_model") -> Dict[str, Any]:
    if "title" not in df.columns:
        return {}
    key = pd.Series(np.where(df["title"].astype(str).str.contains(TIER1_RE), "tier1", "outros"), index=df.index)
    return by_group(df, key, model_col)


def side_bias(df: pd.DataFrame, n_boot: int = 1000) -> Dict[str, Any]:
    y, pk = _num(df, "y"), _num(df, "p_market")
    ok = np.isfinite(y) & np.isfinite(pk)
    resid = (y - pk)[ok]
    if len(resid) < 10:
        return {"n": int(len(resid))}
    g = df["event_id"].values[ok] if "event_id" in df.columns else None
    boot = cluster_bootstrap(lambda idx: resid[idx].mean(), len(resid), g, n_boot, 5)
    out = summarize_bootstrap(float(resid.mean()), boot)
    out.update({"radiant_observed": round(float(y[ok].mean()), 4), "radiant_market": round(float(pk[ok].mean()), 4)})
    return out


def run_all(df: pd.DataFrame, model_col: str = "p_model", n_boot: int = 1000) -> Dict[str, Any]:
    gnum = pd.to_numeric(df.get("game_number"), errors="coerce") if "game_number" in df.columns else None
    quarter = (pd.to_datetime(pd.to_numeric(df["start_time"], errors="coerce"), unit="s").dt.to_period("Q").astype(str)
               if "start_time" in df.columns else None)
    return {
        "overall": overall(df, model_col, n_boot),
        "by_game": by_group(df, np.minimum(gnum, 3).astype("Int64").astype(str), model_col) if gnum is not None else {},
        "by_quarter": by_group(df, quarter, model_col) if quarter is not None else {},
        "calibration": calibration(df, model_col),
        "disagreement": disagreement(df, model_col),
        "g1_reaction": g1_reaction(df),
        "price_band_roi": price_band_roi(df),
        "tournament_tier": tournament_tier(df, model_col),
        "side_bias": side_bias(df, n_boot),
    }
