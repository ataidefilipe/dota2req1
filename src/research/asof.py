"""T22: Cálculo de previsões as-of (sem vazamento entre entrada e T0).

No instante de entrada ``t_entry`` (ex.: abertura, T-24h, T-6h), só são usadas partidas com
``end_time <= t_entry`` para atualizar o Glicko e o último lineup conhecido do time, e o modelo
``pro_lr_predraft`` é treinado exclusivamente com partidas anteriores ao mês de ``t_entry``.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..features.pro_features import BASE_DENSE_FEATURES, PREDRAFT_FEATURE_IDX, ProFeatureBuilder
from ..features.ratings import GlickoTracker
from ..model.pro_model import ProWinModel, sample_weights
from ..model.walk_forward import month_key, monthly_folds


def match_end_time(match: Dict[str, Any], default_duration: int = 2400) -> int:
    st = int(match.get("start_time") or 0)
    dur = match.get("duration")
    dur_i = int(dur) if dur is not None and int(dur) > 0 else default_duration
    return st + dur_i


def compute_asof_predictions(
    matches: Sequence[Dict[str, Any]],
    queries: Sequence[Dict[str, Any]],
    min_train: int = 500,
    glicko_params: Optional[Dict[str, Any]] = None,
    premium_weight: float = 1.0,
) -> Dict[Tuple[int, str], float]:
    """Calcula ``p_model_asof`` para uma lista de consultas ``{match_id, horizon, t_entry, ...}``.

    Retorna ``{(match_id, horizon): p_radiant}``.
    """
    matches_by_start = sorted(matches, key=lambda m: (int(m.get("start_time") or 0), int(m.get("match_id") or 0)))
    if not matches_by_start or not queries:
        return {}

    # 1) Treina um modelo pro_lr_predraft por mês usando exatamente os folds do walk-forward
    builder_wf = ProFeatureBuilder(glicko=GlickoTracker(**(glicko_params or {})))
    X_all, _ = builder_wf.compute_expanding(matches_by_start)
    X_pre = X_all[:, list(PREDRAFT_FEATURE_IDX)]
    y_all = np.array([1 if m["radiant_win"] else 0 for m in matches_by_start], dtype=np.float64)
    w_all = sample_weights(matches_by_start, premium_weight=premium_weight)

    models_by_month: Dict[str, ProWinModel] = {}
    folds = monthly_folds(matches_by_start, min_train=min_train, eval_datasets=("pro", "community"), min_test=1)
    for fold in folds:
        tr = fold["train_idx"]
        model = ProWinModel(model_type="lr", use_heroes=False).fit(X_pre[tr], None, y_all[tr], sample_weight=w_all[tr])
        models_by_month[fold["month"]] = model

    if not models_by_month:
        return {}
    sorted_months = sorted(models_by_month)

    def _model_for_ts(ts: int) -> Optional[ProWinModel]:
        mk = month_key(ts)
        if mk in models_by_month:
            return models_by_month[mk]
        # Último mês anterior disponível se ts estiver após o último fold ou antes do primeiro
        prev = [m for m in sorted_months if m <= mk]
        return models_by_month[prev[-1]] if prev else None

    # 2) Varredura cronológica por end_time: nunca incorpora partidas com end_time > t_entry
    matches_by_end = sorted(matches_by_start, key=lambda m: (match_end_time(m), int(m.get("match_id") or 0)))
    sorted_queries = sorted(queries, key=lambda q: int(q["t_entry"]))

    glicko_asof = GlickoTracker(**(glicko_params or {}))
    last_roster: Dict[int, List[int]] = {}
    series_state: Dict[int, Dict[str, Any]] = {}
    match_lookup = {int(m["match_id"]): m for m in matches_by_start if m.get("match_id") is not None}

    out: Dict[Tuple[int, str], float] = {}
    idx = 0
    n_m = len(matches_by_end)

    for q in sorted_queries:
        t_entry = int(q["t_entry"])
        while idx < n_m and match_end_time(matches_by_end[idx]) <= t_entry:
            m = matches_by_end[idx]
            idx += 1
            if m.get("radiant_win") is None:
                continue
            glicko_asof.update_match(m)
            rt = m.get("radiant_team_id")
            dt = m.get("dire_team_id")
            if rt:
                last_roster[int(rt)] = [int(a) for a in (m.get("rad_account_ids") or []) if int(a) > 0]
            if dt:
                last_roster[int(dt)] = [int(a) for a in (m.get("dire_account_ids") or []) if int(a) > 0]
            sid = m.get("series_id")
            if sid and rt and dt:
                st = series_state.setdefault(int(sid), {"wins": {}, "last_winner": None})
                win_team = int(rt) if m["radiant_win"] else int(dt)
                st["wins"][win_team] = st["wins"].get(win_team, 0) + 1
                st["last_winner"] = win_team

        mid = int(q["match_id"])
        horizon = str(q["horizon"])
        mod = _model_for_ts(t_entry)
        if mod is None:
            continue

        m_info = match_lookup.get(mid) or {}
        rt_id = q.get("radiant_team_id") or m_info.get("radiant_team_id")
        dt_id = q.get("dire_team_id") or m_info.get("dire_team_id")
        rad_accs = last_roster.get(int(rt_id), []) if rt_id else []
        dire_accs = last_roster.get(int(dt_id), []) if dt_id else []

        g_feats = glicko_asof.transform(
            radiant_team_id=rt_id,
            dire_team_id=dt_id,
            rad_account_ids=rad_accs,
            dire_account_ids=dire_accs,
            current_ts=t_entry,
            league_tier=q.get("league_tier") or m_info.get("league_tier"),
            patch_id=q.get("patch_id") or m_info.get("patch_id"),
        )
        sid = m_info.get("series_id")
        s_diff, s_prev = 0.0, 0.0
        if sid and int(sid) in series_state and rt_id and dt_id:
            st = series_state[int(sid)]
            s_diff = float(st["wins"].get(int(rt_id), 0) - st["wins"].get(int(dt_id), 0))
            if st["last_winner"] == int(rt_id):
                s_prev = 1.0
            elif st["last_winner"] == int(dt_id):
                s_prev = -1.0

        x_row = np.asarray(list(g_feats) + [s_diff, s_prev], dtype=np.float32).reshape(1, -1)
        out[(mid, horizon)] = float(mod.predict_proba(x_row, None)[0])

    return out
