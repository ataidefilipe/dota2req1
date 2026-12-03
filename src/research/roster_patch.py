"""E3 (stand-ins/roster) e E8 (janela de patch novo) — T14.

Entradas: pares mercado×modelo (``market_model_pairs.csv``) já com o contexto de
``match_context.attach_context``. Preços na ótica do Radiant (``p_market`` ou ``pr_*``).

* **H3**: no mapa em que só um lado tem ≥1 jogador fora do núcleo recente, o resultado desse lado
  menos o preço desse lado é negativo (o mercado desconta pouco a escalação alterada).
* **H8**: a diferença de log-loss (modelo − mercado) é menor nos primeiros ``early_days`` dias do
  patch do que depois (o modelo é relativamente melhor quando o mercado ainda não se ajustou).
"""

from typing import Any, Dict

import numpy as np
import pandas as pd

from .stats import cluster_bootstrap, row_log_loss, summarize_bootstrap


def _price(df: pd.DataFrame, col: str) -> np.ndarray:
    return pd.to_numeric(df[col], errors="coerce").values


def standin_frame(df: pd.DataFrame, price_col: str = "p_market", min_non_core: int = 1) -> pd.DataFrame:
    """Linhas em que exatamente um lado tem stand-in, orientadas a esse lado."""
    need = {"rad_non_core", "dire_non_core", price_col, "y"}
    if df.empty or not need.issubset(df.columns):
        return pd.DataFrame()
    r = pd.to_numeric(df["rad_non_core"], errors="coerce").fillna(0) >= min_non_core
    d = pd.to_numeric(df["dire_non_core"], errors="coerce").fillna(0) >= min_non_core
    one = (r ^ d).values
    sub = df[one].copy()
    if sub.empty:
        return sub
    rad_side = r[one].values
    p = _price(sub, price_col)
    y = pd.to_numeric(sub["y"], errors="coerce").values
    sub["side_price"] = np.where(rad_side, p, 1 - p)
    sub["side_y"] = np.where(rad_side, y, 1 - y)
    sub["side_resid"] = sub["side_y"] - sub["side_price"]
    if "p_model" in sub.columns:
        pm = _price(sub, "p_model")
        sub["side_model"] = np.where(rad_side, pm, 1 - pm)
        sub["side_resid_model"] = sub["side_y"] - sub["side_model"]
    return sub[np.isfinite(sub["side_resid"].values)]


def h3_standin_test(
    df: pd.DataFrame,
    price_col: str = "p_market",
    min_non_core: int = 1,
    n_boot: int = 2000,
    seed: int = 3,
) -> Dict[str, Any]:
    sub = standin_frame(df, price_col, min_non_core)
    base: Dict[str, Any] = {"price_col": price_col, "n": int(len(sub)),
                            "n_total": int(len(df)), "share": round(len(sub) / max(1, len(df)), 4)}
    if len(sub) < 10:
        base.update({"estimate": None, "p_value": None, "reason": "menos de 10 mapas com stand-in de um lado só"})
        return base
    resid = sub["side_resid"].values
    groups = sub["event_id"].values if "event_id" in sub.columns else None
    boot = cluster_bootstrap(lambda idx: resid[idx].mean(), len(resid), groups, n_boot, seed)
    out = summarize_bootstrap(float(resid.mean()), boot, alternative="less")
    out.update(base)
    out.update({
        "mean_side_price": round(float(sub["side_price"].mean()), 4),
        "side_win_rate": round(float(sub["side_y"].mean()), 4),
    })
    if "side_resid_model" in sub.columns:
        out["model_resid_mean"] = round(float(np.nanmean(sub["side_resid_model"].values)), 5)
    return out


def recent_core_change(df: pd.DataFrame, price_col: str = "p_market", max_days: float = 30.0) -> Dict[str, Any]:
    """Descritivo: resíduo do lado cujo núcleo mudou há ≤ ``max_days`` dias (o outro não)."""
    need = {"rad_days_since_core_change", "dire_days_since_core_change", price_col, "y"}
    if df.empty or not need.issubset(df.columns):
        return {"n": 0}
    rd = pd.to_numeric(df["rad_days_since_core_change"], errors="coerce").values
    dd = pd.to_numeric(df["dire_days_since_core_change"], errors="coerce").values
    r_recent = np.nan_to_num(rd, nan=1e9) <= max_days
    d_recent = np.nan_to_num(dd, nan=1e9) <= max_days
    one = r_recent ^ d_recent
    if one.sum() == 0:
        return {"n": 0}
    p = _price(df, price_col)[one]
    y = pd.to_numeric(df["y"], errors="coerce").values[one]
    rad_side = r_recent[one]
    resid = np.where(rad_side, y - p, (1 - y) - (1 - p))
    return {"n": int(one.sum()), "mean_resid": round(float(np.nanmean(resid)), 5), "max_days": max_days}


def h8_patch_window_test(
    df: pd.DataFrame,
    price_col: str = "p_market",
    model_col: str = "p_model",
    early_days: float = 14.0,
    n_boot: int = 2000,
    seed: int = 8,
) -> Dict[str, Any]:
    need = {"days_since_patch_start", price_col, model_col, "y"}
    if df.empty or not need.issubset(df.columns):
        return {"n": 0, "estimate": None, "p_value": None, "reason": "colunas ausentes"}
    days = pd.to_numeric(df["days_since_patch_start"], errors="coerce").values
    y = pd.to_numeric(df["y"], errors="coerce").values
    pm, pk = _price(df, model_col), _price(df, price_col)
    ok = np.isfinite(days) & np.isfinite(y) & np.isfinite(pm) & np.isfinite(pk)
    days, y, pm, pk = days[ok], y[ok], pm[ok], pk[ok]
    early = days <= early_days
    base: Dict[str, Any] = {"n": int(ok.sum()), "n_early": int(early.sum()), "n_late": int((~early).sum()),
                            "early_days": early_days}
    if early.sum() < 10 or (~early).sum() < 10:
        base.update({"estimate": None, "p_value": None, "reason": "janela cedo/tarde com menos de 10 mapas"})
        return base
    delta = row_log_loss(y, pm) - row_log_loss(y, pk)
    groups = df["event_id"].values[ok] if "event_id" in df.columns else None

    def stat(idx: np.ndarray) -> float:
        e = early[idx]
        if e.sum() == 0 or (~e).sum() == 0:
            return np.nan
        return delta[idx][e].mean() - delta[idx][~e].mean()

    est = float(delta[early].mean() - delta[~early].mean())
    boot = cluster_bootstrap(stat, len(delta), groups, n_boot, seed)
    out = summarize_bootstrap(est, boot, alternative="less")
    out.update(base)
    ll_mk = row_log_loss(y, pk)
    out.update({
        "delta_early": round(float(delta[early].mean()), 5),
        "delta_late": round(float(delta[~early].mean()), 5),
        "ll_market_early": round(float(ll_mk[early].mean()), 5),
        "ll_market_late": round(float(ll_mk[~early].mean()), 5),
    })
    return out
