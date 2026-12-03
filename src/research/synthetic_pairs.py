"""Pares mercado×modelo sintéticos no formato do backtest (smoke test do orquestrador, sem rede).

Parte do cenário de ``src.evaluation.synthetic.generate_pro_scene`` (que já traz ``true_prob`` e
``p_market``) e acrescenta a trajetória de preço: quanto mais cedo, mais ruidoso o preço
(``*_noise`` em unidades de logit). NÃO serve como evidência de nada sobre o mercado real.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .series_coherence import implied_series_prob
from .stats import logit, sigmoid

DEFAULT_NOISE = {"open": 0.9, "h24": 0.8, "h6": 0.6, "h1": 0.45, "m10": 0.35}


def build_synthetic_pairs(
    matches: Sequence[Dict[str, Any]],
    preds: Dict[str, np.ndarray],
    seed: int = 5,
    noise: Optional[Dict[str, float]] = None,
    tiers: Sequence[str] = ("premium", "professional"),
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    noise = dict(DEFAULT_NOISE, **(noise or {}))
    p_full = preds.get("pro_lr_full")
    p_pre = preds.get("pro_lr_predraft")
    rows: List[Dict[str, Any]] = []
    team_a_of: Dict[int, int] = {}
    for i, m in enumerate(matches):
        if m.get("league_tier") not in tiers or p_full is None or not np.isfinite(p_full[i]):
            continue
        sid = int(m["series_id"])
        rt, dt = m["radiant_team_id"], m["dire_team_id"]
        team_a = team_a_of.setdefault(sid, min(rt, dt))
        a_rad = team_a == rt
        z_true = float(logit(m["true_prob"]))
        p_mkt = float(m["p_market"])
        rec = {
            "event_id": f"syn{sid}",
            "market_id": f"m{m['match_id']}",
            "title": f"Synthetic (BO{ {0: 1, 1: 3, 2: 5}[m['series_type']] }) - "
                     + ("DreamLeague" if m["league_tier"] == "premium" else "Minor Cup"),
            "event_start": int(m["start_time"]),
            "start_time": int(m["start_time"]),
            "game_number": int(m.get("series_game_number") or 1),
            "best_of": {0: 1, 1: 3, 2: 5}[m["series_type"]],
            "team_a": f"T{team_a}",
            "team_b": f"T{dt if a_rad else rt}",
            "match_id": int(m["match_id"]),
            "a_is_radiant": bool(a_rad),
            "p_market": p_mkt,
            "p_a": p_mkt if a_rad else 1 - p_mkt,
            "a_won": int(bool(m["radiant_win"]) == a_rad),
            "y": 1.0 if m["radiant_win"] else 0.0,
            "duration": m.get("duration"),
            "pr_t0": p_mkt,
            "pr_ref": p_mkt,
            "pr_pre_draft": float(sigmoid(logit(p_mkt) + rng.normal(0, 0.2))),
            "pr_horn": p_mkt,
            "pr_horn_m0": p_mkt,
            "pr_horn_m120": p_mkt,
            "pr_horn_m600": p_mkt,
            "draft_window_s": 600.0,
            "p_model": float(p_full[i]),
            "p_model_predraft": float(p_pre[i]) if p_pre is not None else np.nan,
            "outcome_consistent": True,
            "unplayed_suspect": False,
        }
        for h, sd in noise.items():
            rec[f"pr_{h}"] = float(sigmoid(z_true + rng.normal(0, sd)))
        rows.append(rec)
    pairs = pd.DataFrame(rows)

    series_rows = []
    if not pairs.empty:
        for ev, grp in pairs.groupby("event_id"):
            bo = int(grp["best_of"].iloc[0])
            g1 = grp[grp["game_number"] == 1]
            if bo not in (3, 5) or g1.empty:
                continue
            wins_a = int(grp["a_won"].sum())
            losses_a = len(grp) - wins_a
            if max(wins_a, losses_a) < bo // 2 + 1:
                continue
            p1 = float(g1["p_a"].iloc[0])
            ps = float(sigmoid(logit(implied_series_prob(p1, bo)) + rng.normal(0, 0.15)))
            series_rows.append({
                "event_id": ev, "event_start": int(grp["event_start"].min()), "best_of": bo,
                "team_a": g1["team_a"].iloc[0], "team_b": g1["team_b"].iloc[0],
                "series_a_won": int(wins_a > losses_a),
                "p_series_t0": ps, "p_map1_t0": p1,
                "p_series_h6": ps, "p_map1_h6": p1,
            })
    return pairs, pd.DataFrame(series_rows)
