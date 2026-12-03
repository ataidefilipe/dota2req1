"""E4 — velocidade de reação do mercado ao draft (T17).

Pergunta: quando o draft termina, o preço já incorporou o que o draft muda na probabilidade?

* ``Δdraft``  = logit(p_model com heróis) − logit(p_model pré-draft): o que o modelo acha que o draft
  mudou (ótica Radiant).
* ``Δmercado`` = logit(preço perto do horn) − logit(preço antes do draft).

Regressão 1 (descritiva): ``Δmercado ~ β·Δdraft`` — β≈1: mercado se move como o modelo; β≈0: ignora o
draft (ou o Δdraft do modelo é ruído).

Regressão 2 (**H4**): ``y ~ logit(p_horn) + γ·Δdraft`` — γ>0 significativo: o efeito de draft do
modelo prevê o resultado além do preço no horn → há informação de draft não precificada.

O preço "no horn" é tomado com margem conservadora (+5 min estimados) e há sensibilidade para outras
margens; se γ só aparece com margem 0, o efeito é artefato de timing (preço ainda no meio do draft).
"""

from typing import Any, Dict, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .stats import cluster_bootstrap, logit, summarize_bootstrap

MIN_DRAFT_WINDOW_S = 120
MAX_DRAFT_WINDOW_S = 40 * 60


def _num(df: pd.DataFrame, col: str) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), np.nan)
    return pd.to_numeric(df[col], errors="coerce").values.astype(np.float64)


def draft_frame(
    df: pd.DataFrame,
    horn_col: str = "pr_horn",
    pre_col: str = "pr_pre_draft",
    full_col: str = "p_model",
    pre_model_col: str = "p_model_predraft",
    window: Sequence[float] = (MIN_DRAFT_WINDOW_S, MAX_DRAFT_WINDOW_S),
) -> pd.DataFrame:
    win = _num(df, "draft_window_s")
    vals = {c: _num(df, c) for c in (horn_col, pre_col, full_col, pre_model_col, "y")}
    ok = np.all([np.isfinite(v) for v in vals.values()], axis=0)
    if np.isfinite(win).any():
        ok &= np.isfinite(win) & (win >= window[0]) & (win <= window[1])
    sub = df[ok].copy()
    sub["d_model"] = logit(vals[full_col][ok]) - logit(vals[pre_model_col][ok])
    sub["d_market"] = logit(vals[horn_col][ok]) - logit(vals[pre_col][ok])
    sub["z_horn"] = logit(vals[horn_col][ok])
    sub["_y"] = vals["y"][ok]
    return sub


def _ols_slope(x: np.ndarray, y: np.ndarray) -> float:
    x = x - x.mean()
    denom = float(np.dot(x, x))
    return float(np.dot(x, y - y.mean()) / denom) if denom > 0 else np.nan


def _gamma(z: np.ndarray, d: np.ndarray, y: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return np.nan
    m = LogisticRegression(C=1e4, max_iter=1000).fit(np.column_stack([z, d]), y)
    return float(m.coef_[0][1])


def h4_draft_test(
    df: pd.DataFrame,
    horn_col: str = "pr_horn",
    n_boot: int = 1000,
    seed: int = 4,
    min_rows: int = 50,
) -> Dict[str, Any]:
    sub = draft_frame(df, horn_col=horn_col)
    base: Dict[str, Any] = {"horn_col": horn_col, "n": int(len(sub))}
    win = _num(df, "draft_window_s")
    if np.isfinite(win).any():
        base["draft_window_median_s"] = round(float(np.nanmedian(win)), 1)
        base["draft_window_share_valid"] = round(float(np.mean((win >= MIN_DRAFT_WINDOW_S) & (win <= MAX_DRAFT_WINDOW_S))), 4)
    if len(sub) < min_rows:
        base.update({"estimate": None, "p_value": None, "reason": f"menos de {min_rows} mapas com preços de draft"})
        return base
    z, d, y, dm = sub["z_horn"].values, sub["d_model"].values, sub["_y"].values, sub["d_market"].values
    groups = sub["event_id"].values if "event_id" in sub.columns else None
    gamma = _gamma(z, d, y)
    boot = cluster_bootstrap(lambda idx: _gamma(z[idx], d[idx], y[idx]), len(y), groups, n_boot, seed)
    out = summarize_bootstrap(gamma, boot, alternative="greater")
    beta = _ols_slope(d, dm)
    beta_boot = cluster_bootstrap(lambda idx: _ols_slope(d[idx], dm[idx]), len(y), groups, n_boot, seed + 1)
    out.update(base)
    out.update({
        "beta_market_on_model": round(beta, 4) if np.isfinite(beta) else None,
        "beta_ci95": [round(float(np.percentile(beta_boot, 2.5)), 4), round(float(np.percentile(beta_boot, 97.5)), 4)]
        if len(beta_boot) else None,
        "d_model_std": round(float(np.std(d)), 4),
        "d_market_std": round(float(np.std(dm)), 4),
    })
    return out


def h4_sensitivity(df: pd.DataFrame, margins: Sequence[int] = (0, 120, 600), n_boot: int = 500) -> Dict[str, Any]:
    """γ com o preço "no horn" tomado em outras margens (descritivo)."""
    out = {}
    for m in margins:
        col = f"pr_horn_m{m}"
        if col in df.columns:
            r = h4_draft_test(df, horn_col=col, n_boot=n_boot)
            out[col] = {k: r.get(k) for k in ("n", "estimate", "ci95", "p_value")}
    return out
