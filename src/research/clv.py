"""E1 — trajetória de preço e closing line value (T13).

Hipótese: o preço horas antes do jogo (pouca liquidez, escalação/patch ainda não digeridos) é menos
eficiente que o preço no início; um modelo que só usa informação pré-draft pode batê-lo cedo.

* ``horizon_table``: log-loss do preço em cada horizonte vs o modelo pré-draft (padrão: só G1, onde
  o horizonte é relativo ao início do próprio mapa e o modelo não precisa do placar da série).
* ``clv_entries``: entradas simuladas no preço de um horizonte (``entry``) quando o modelo vê vantagem;
  CLV = preço do lado escolhido no fechamento − preço de entrada. CLV positivo de forma consistente
  é a evidência padrão de vantagem real, com muito menos ruído que o resultado do jogo.

Colunas esperadas (ótica do Radiant, geradas pelo backtest): ``pr_open``, ``pr_h24``, ``pr_h6``,
``pr_h1``, ``pr_m10``, ``pr_t0``, ``p_model_predraft``, ``y``, ``event_id``, ``game_number``.
"""

from typing import Any, Dict, Sequence, Tuple

import numpy as np
import pandas as pd

from .stats import cluster_bootstrap, row_log_loss, summarize_bootstrap

HORIZON_ORDER = ("open", "h24", "h6", "h1", "m10", "t0")


def _num(df: pd.DataFrame, col: str) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), np.nan)
    return pd.to_numeric(df[col], errors="coerce").values.astype(np.float64)


def _g1(df: pd.DataFrame, g1_only: bool) -> pd.DataFrame:
    if g1_only and "game_number" in df.columns:
        return df[pd.to_numeric(df["game_number"], errors="coerce") == 1]
    return df


def horizon_table(
    df: pd.DataFrame,
    model_col: str = "p_model_predraft",
    horizons: Sequence[str] = HORIZON_ORDER,
    g1_only: bool = True,
    n_boot: int = 1000,
    seed: int = 11,
) -> Dict[str, Any]:
    """Para cada horizonte: n, LL do preço, LL do modelo e ΔLL (modelo − preço) com IC por evento."""
    sub = _g1(df, g1_only)
    out: Dict[str, Any] = {"model_col": model_col, "g1_only": g1_only, "horizons": {}}
    y_all = _num(sub, "y")
    pm_all = _num(sub, model_col)
    groups_all = sub["event_id"].values if "event_id" in sub.columns else None
    for h in horizons:
        ph = _num(sub, f"pr_{h}")
        ok = np.isfinite(ph) & np.isfinite(pm_all) & np.isfinite(y_all)
        if ok.sum() < 10:
            out["horizons"][h] = {"n": int(ok.sum())}
            continue
        y, pm, pk = y_all[ok], pm_all[ok], ph[ok]
        delta = row_log_loss(y, pm) - row_log_loss(y, pk)
        g = None if groups_all is None else groups_all[ok]
        boot = cluster_bootstrap(lambda idx: delta[idx].mean(), len(delta), g, n_boot, seed)
        rec = summarize_bootstrap(float(delta.mean()), boot, alternative="less")
        rec.update({
            "n": int(ok.sum()),
            "ll_price": round(float(row_log_loss(y, pk).mean()), 5),
            "ll_model": round(float(row_log_loss(y, pm).mean()), 5),
            "price_std": round(float(np.std(pk)), 4),
        })
        out["horizons"][h] = rec
    return out


def h1_statistic(df: pd.DataFrame, model_col: str = "p_model_predraft", horizon: str = "h6",
                 n_boot: int = 2000, seed: int = 1) -> Dict[str, Any]:
    """H1: média de LL_modelo − LL_preço(horizonte) em G1 (< 0 = modelo melhor que o preço cedo)."""
    tab = horizon_table(df, model_col, (horizon,), g1_only=True, n_boot=n_boot, seed=seed)
    rec = dict(tab["horizons"].get(horizon) or {})
    if "estimate" not in rec:
        rec.update({"estimate": None, "p_value": None, "reason": "menos de 10 mapas G1 com preço no horizonte"})
    rec["horizon"] = horizon
    return rec


def clv_entries(
    df: pd.DataFrame,
    entry: str = "h6",
    close: str = "t0",
    model_col: str = "p_model_predraft",
    edge_min: float = 0.03,
    require_model_favors: bool = True,
    price_band: Tuple[float, float] = (0.15, 0.85),
    g1_only: bool = True,
) -> pd.DataFrame:
    """Uma linha por entrada simulada: lado, preço de entrada/fechamento, CLV e ROI realizado."""
    sub = _g1(df, g1_only)
    pe, pc, pm, y = _num(sub, f"pr_{entry}"), _num(sub, f"pr_{close}"), _num(sub, model_col), _num(sub, "y")
    events = sub["event_id"].values if "event_id" in sub.columns else np.arange(len(sub))
    return _entries_arrays(pe, pc, pm, y, events, edge_min, require_model_favors, price_band)


def _entries_arrays(pe, pc, pm, y, events, edge_min, require_model_favors, price_band) -> pd.DataFrame:
    ok = np.isfinite(pe) & np.isfinite(pc) & np.isfinite(pm) & np.isfinite(y)
    frames = []
    for side, p_side, e_side, c_side, y_side in (
        ("radiant", pm, pe, pc, y),
        ("dire", 1 - pm, 1 - pe, 1 - pc, 1 - y),
    ):
        m = ok & (e_side >= price_band[0]) & (e_side <= price_band[1]) & (p_side - e_side >= edge_min)
        if require_model_favors:
            m &= p_side >= 0.5
        if not m.any():
            continue
        frames.append(pd.DataFrame({
            "event_id": np.asarray(events)[m],
            "side": side,
            "p_model_side": p_side[m],
            "entry_price": e_side[m],
            "close_price": c_side[m],
            "clv": c_side[m] - e_side[m],
            "won": y_side[m],
            "roi": y_side[m] / e_side[m] - 1.0,
        }))
    if not frames:
        return pd.DataFrame(columns=["event_id", "side", "p_model_side", "entry_price", "close_price", "clv", "won", "roi"])
    return pd.concat(frames, ignore_index=True)


def clv_summary(entries: pd.DataFrame, n_boot: int = 2000, seed: int = 2) -> Dict[str, Any]:
    if entries is None or len(entries) < 5:
        return {"n": 0 if entries is None else int(len(entries)), "estimate": None, "p_value": None,
                "reason": "menos de 5 entradas"}
    clv = entries["clv"].values.astype(np.float64)
    roi = entries["roi"].values.astype(np.float64)
    g = entries["event_id"].values
    boot = cluster_bootstrap(lambda idx: clv[idx].mean(), len(clv), g, n_boot, seed)
    out = summarize_bootstrap(float(clv.mean()), boot, alternative="greater")
    roi_boot = cluster_bootstrap(lambda idx: roi[idx].mean(), len(roi), g, n_boot, seed + 1)
    out.update({
        "n": int(len(entries)),
        "clv_positive_share": round(float((clv > 0).mean()), 4),
        "mean_entry_price": round(float(entries["entry_price"].mean()), 4),
        "roi_at_entry": round(float(roi.mean()), 4),
        "roi_ci95": [round(float(np.percentile(roi_boot, 2.5)), 4), round(float(np.percentile(roi_boot, 97.5)), 4)]
        if len(roi_boot) else None,
    })
    return out


def placebo_clv(df: pd.DataFrame, entry: str = "h6", close: str = "t0", model_col: str = "p_model_predraft",
                edge_min: float = 0.03, n_perm: int = 500, seed: int = 21, min_entries: int = 5) -> np.ndarray:
    """CLV médio de modelos placebo: as previsões do modelo embaralhadas entre os mapas.

    Por que: se o preço cedo reverte à média (ruído que some até o fechamento), QUALQUER regra que
    entre quando "o preço parece baixo" ganha CLV — inclusive um modelo aleatório. O placebo mede esse
    CLV "de graça"; o que interessa é o excesso do modelo real sobre ele.
    """
    sub = _g1(df, True)
    pe, pc, pm, y = _num(sub, f"pr_{entry}"), _num(sub, f"pr_{close}"), _num(sub, model_col), _num(sub, "y")
    events = sub["event_id"].values if "event_id" in sub.columns else np.arange(len(sub))
    finite = np.isfinite(pm)
    rng = np.random.default_rng(seed)
    out = np.full(n_perm, np.nan)
    for k in range(n_perm):
        perm = pm.copy()
        perm[finite] = rng.permutation(pm[finite])
        e = _entries_arrays(pe, pc, perm, y, events, edge_min, True, (0.15, 0.85))
        if len(e) >= min_entries:
            out[k] = float(e["clv"].mean())
    return out[np.isfinite(out)]


def h1b_statistic(df: pd.DataFrame, entry: str = "h6", close: str = "t0", model_col: str = "p_model_predraft",
                  edge_min: float = 0.03, n_boot: int = 2000, seed: int = 2, n_perm: int = 500) -> Dict[str, Any]:
    """H1b: CLV médio das entradas em ``entry`` acima do CLV de modelos placebo (> 0).

    Estimativa = CLV(modelo) − média CLV(placebo); p-valor de permutação = fração de placebos com CLV
    ≥ o do modelo; IC = IC bootstrap (por evento) do CLV do modelo deslocado pela média do placebo.
    """
    entries = clv_entries(df, entry, close, model_col, edge_min)
    raw = clv_summary(entries, n_boot=n_boot, seed=seed)
    rec: Dict[str, Any] = {"entry": entry, "close": close, "edge_min": edge_min, "n": raw.get("n", 0),
                           "raw_clv": raw}
    if raw.get("estimate") is None:
        rec.update({"estimate": None, "p_value": None, "reason": raw.get("reason")})
        return rec
    placebo = placebo_clv(df, entry, close, model_col, edge_min, n_perm=n_perm, seed=seed + 100)
    if len(placebo) < 20:
        rec.update({"estimate": None, "p_value": None, "reason": "placebo sem entradas suficientes"})
        return rec
    base = float(np.mean(placebo))
    obs = float(raw["estimate"])
    p = float((np.sum(placebo >= obs) + 1) / (len(placebo) + 1))
    ci = raw.get("ci95") or [None, None]
    rec.update({
        "estimate": round(obs - base, 5),
        "ci95": [None if c is None else round(c - base, 5) for c in ci],
        "p_value": round(p, 5),
        "alternative": "greater",
        "placebo_mean_clv": round(base, 5),
        "placebo_p95": round(float(np.percentile(placebo, 95)), 5),
        "n_perm": int(len(placebo)),
    })
    return rec


def clv_grid(df: pd.DataFrame, entries: Sequence[str] = ("open", "h24", "h6", "h1"),
             edges: Sequence[float] = (0.03, 0.05, 0.08), model_col: str = "p_model_predraft",
             n_boot: int = 500) -> Dict[str, Any]:
    """Descritivo (não decide nada): CLV **bruto** (sem descontar o placebo) por horizonte e edge mínimo."""
    out: Dict[str, Any] = {}
    for e in entries:
        for edge in edges:
            s = clv_summary(clv_entries(df, e, "t0", model_col, edge), n_boot=n_boot)
            out[f"{e}_edge{int(round(edge * 100))}"] = {k: s.get(k) for k in
                                                       ("n", "estimate", "ci95", "p_value", "roi_at_entry")}
    return out
