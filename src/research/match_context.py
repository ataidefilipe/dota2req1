"""Contexto past-only por partida para os experimentos E3, E6 e E8 (T14).

Uma única passada cronológica sobre ``load_pro_matches()`` produz, para cada ``match_id``, o que se
sabia **antes** da partida:

* cobertura do Glicko: RD e nº de jogos de cada time (confiança do modelo — E6);
* roster: jogadores fora do núcleo recente (proxy de stand-in — E3), dias e jogos desde a última
  mudança do núcleo do time;
* patch: dias desde a primeira partida observada no patch (janela de patch novo — E8).

LGPD: ``account_id`` é usado apenas internamente; a saída só contém contagens e datas agregadas.
"""

from collections import deque
from typing import Any, Deque, Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..features.ratings import GlickoTracker

DAY = 86400.0

CONTEXT_COLUMNS = (
    "match_id", "start_time", "radiant_team_id", "dire_team_id", "league_tier", "patch_id",
    "rad_rd", "dire_rd", "max_rd", "rad_team_games", "dire_team_games", "min_team_games",
    "rad_non_core", "dire_non_core",
    "rad_days_since_core_change", "dire_days_since_core_change",
    "rad_games_with_core", "dire_games_with_core",
    "days_since_patch_start",
)


class RosterTracker:
    """Núcleo recente de cada time = jogadores com ≥ ``core_min_games`` nas últimas ``core_window`` partidas."""

    def __init__(self, core_window: int = 10, core_min_games: int = 2, min_history: int = 3):
        self.core_window = int(core_window)
        self.core_min_games = int(core_min_games)
        self.min_history = int(min_history)
        self.lineups: Dict[int, Deque[Tuple[int, ...]]] = {}
        self.core: Dict[int, FrozenSet[int]] = {}
        self.core_change_ts: Dict[int, float] = {}
        self.games_since_change: Dict[int, int] = {}

    def _compute_core(self, team_id: int) -> FrozenSet[int]:
        hist = self.lineups.get(team_id)
        if not hist:
            return frozenset()
        counts: Dict[int, int] = {}
        for lu in hist:
            for a in lu:
                counts[a] = counts.get(a, 0) + 1
        return frozenset(a for a, c in counts.items() if c >= self.core_min_games)

    def state(self, team_id: Optional[int], accounts: Sequence[int], ts: Optional[float]) -> Dict[str, float]:
        nan = float("nan")
        if team_id is None or not accounts:
            return {"non_core": nan, "days_since_core_change": nan, "games_with_core": nan}
        hist = self.lineups.get(team_id)
        core = self.core.get(team_id, frozenset())
        if not hist or len(hist) < self.min_history or not core:
            return {"non_core": nan, "days_since_core_change": nan, "games_with_core": nan}
        non_core = float(sum(1 for a in accounts if a not in core))
        change = self.core_change_ts.get(team_id)
        days = nan if (change is None or ts is None) else max(0.0, (float(ts) - change) / DAY)
        return {"non_core": non_core, "days_since_core_change": days,
                "games_with_core": float(self.games_since_change.get(team_id, 0))}

    def update(self, team_id: Optional[int], accounts: Sequence[int], ts: Optional[float]) -> None:
        if team_id is None or not accounts:
            return
        hist = self.lineups.setdefault(team_id, deque(maxlen=self.core_window))
        hist.append(tuple(sorted(accounts)))
        old = self.core.get(team_id)
        new = self._compute_core(team_id)
        self.core[team_id] = new
        if old is None or not old:
            if new:
                self.core_change_ts.setdefault(team_id, float(ts) if ts is not None else 0.0)
                self.games_since_change[team_id] = 0
            return
        if new != old:
            self.core_change_ts[team_id] = float(ts) if ts is not None else self.core_change_ts.get(team_id, 0.0)
            self.games_since_change[team_id] = 0
        else:
            self.games_since_change[team_id] = self.games_since_change.get(team_id, 0) + 1


def _clean(v: Any) -> Optional[int]:
    try:
        iv = int(v)
    except (TypeError, ValueError):
        return None
    return iv if iv > 0 else None


def _accounts(values: Any) -> List[int]:
    out = []
    for v in values or []:
        c = _clean(v)
        if c is not None:
            out.append(c)
    return out


def build_match_context(
    matches: Sequence[Dict[str, Any]],
    glicko_params: Optional[Dict[str, Any]] = None,
    core_window: int = 10,
    core_min_games: int = 2,
) -> pd.DataFrame:
    """DataFrame com ``CONTEXT_COLUMNS``, uma linha por partida, calculado só com o passado."""
    glicko = GlickoTracker(**(glicko_params or {}))
    roster = RosterTracker(core_window=core_window, core_min_games=core_min_games)
    patch_first_ts: Dict[int, float] = {}
    rows: List[Dict[str, Any]] = []
    for m in matches:
        ts = m.get("start_time")
        rt, dt = _clean(m.get("radiant_team_id")), _clean(m.get("dire_team_id"))
        ra, da = _accounts(m.get("rad_account_ids")), _accounts(m.get("dire_account_ids"))
        patch = _clean(m.get("patch_id"))

        s = glicko.side_states(rt, dt, ra, da, ts, m.get("league_tier"), patch)
        r_state, d_state = roster.state(rt, ra, ts), roster.state(dt, da, ts)
        if patch is not None and patch not in patch_first_ts and ts is not None:
            patch_first_ts[patch] = float(ts)
        days_patch = (float("nan") if patch is None or ts is None or patch not in patch_first_ts
                      else (float(ts) - patch_first_ts[patch]) / DAY)
        rows.append({
            "match_id": int(m["match_id"]),
            "start_time": ts,
            "radiant_team_id": rt,
            "dire_team_id": dt,
            "league_tier": m.get("league_tier"),
            "patch_id": patch,
            "rad_rd": s["radiant_team"][1],
            "dire_rd": s["dire_team"][1],
            "max_rd": max(s["radiant_team"][1], s["dire_team"][1]),
            "rad_team_games": s["radiant_team"][2],
            "dire_team_games": s["dire_team"][2],
            "min_team_games": min(s["radiant_team"][2], s["dire_team"][2]),
            "rad_non_core": r_state["non_core"],
            "dire_non_core": d_state["non_core"],
            "rad_days_since_core_change": r_state["days_since_core_change"],
            "dire_days_since_core_change": d_state["days_since_core_change"],
            "rad_games_with_core": r_state["games_with_core"],
            "dire_games_with_core": d_state["games_with_core"],
            "days_since_patch_start": days_patch,
        })
        glicko.update_match(m)
        if m.get("dataset", "pro") in glicko.include_datasets and m.get("radiant_win") is not None:
            roster.update(rt, ra, ts)
            roster.update(dt, da, ts)
    return pd.DataFrame(rows, columns=list(CONTEXT_COLUMNS))


def attach_context(pairs: pd.DataFrame, context: pd.DataFrame) -> pd.DataFrame:
    """Junta o contexto aos pares mercado×modelo por ``match_id`` (sem duplicar colunas existentes)."""
    if pairs.empty or context.empty:
        return pairs.copy()
    ctx = context.drop(columns=[c for c in ("start_time",) if c in context.columns])
    ctx = ctx[[c for c in ctx.columns if c == "match_id" or c not in pairs.columns]]
    return pairs.merge(ctx, on="match_id", how="left")


def standin_indicator(df: pd.DataFrame, min_non_core: int = 1) -> np.ndarray:
    """+1 se só o Dire tem jogador fora do núcleo, −1 se só o Radiant, 0 caso contrário (ótica Radiant)."""
    r = pd.to_numeric(df.get("rad_non_core"), errors="coerce").fillna(0).values >= min_non_core
    d = pd.to_numeric(df.get("dire_non_core"), errors="coerce").fillna(0).values >= min_non_core
    return d.astype(float) - r.astype(float)
