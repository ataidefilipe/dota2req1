"""Carregamento cronológico de partidas pro/community com draft, jogadores e contexto de série."""

from collections import defaultdict
import sqlite3
from typing import Any, Dict, List, Optional, Sequence

from ..config import Config
from .filters import MIN_MATCH_DURATION_S


def load_pro_matches(
    db_path: Optional[str] = None,
    datasets: Sequence[str] = ("pro", "community"),
    min_duration: int = MIN_MATCH_DURATION_S,
    since_ts: Optional[int] = None,
    until_ts: Optional[int] = None,
    with_details: bool = False,
) -> List[Dict[str, Any]]:
    """Retorna partidas em ordem cronológica (start_time, match_id) como dicionários.

    Cada partida traz: ``rad_heroes``/``dire_heroes`` (picks), ``rad_bans``/``dire_bans``,
    ``draft`` (lista ordenada de (order, is_pick, team, hero_id)), ``rad_account_ids``/
    ``dire_account_ids``, ``rad_hero_by_account``/``dire_hero_by_account`` e contexto de liga e série.

    Com ``with_details`` (fase Q), também ``detail`` (dict de ``match_detail`` ou None) e ``player_stats``
    (lista de dicts de ``player_match_stats`` com ``is_radiant``), quando as tabelas existem. Essas
    estatísticas são da partida já jogada: as features só podem usá-las para partidas futuras.
    """
    db_file = db_path or Config.SQLITE_PATH
    ds_ph = ",".join("?" for _ in datasets)
    where = [f"dataset IN ({ds_ph})", "radiant_win IS NOT NULL", "duration >= ?"]
    params: List[Any] = [*datasets, int(min_duration)]
    if since_ts is not None:
        where.append("start_time >= ?")
        params.append(int(since_ts))
    if until_ts is not None:
        where.append("start_time < ?")
        params.append(int(until_ts))

    with sqlite3.connect(db_file) as conn:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(matches)")}
        extra = [c if c in cols else f"NULL AS {c}" for c in ("series_id", "series_type", "league_tier")]
        rows = conn.execute(
            f"""
            SELECT match_id, start_time, duration, radiant_win, dataset, patch_id, leagueid,
                   radiant_team_id, dire_team_id, {', '.join(extra)}
            FROM matches WHERE {' AND '.join(where)}
            ORDER BY start_time ASC, match_id ASC
            """,
            params,
        ).fetchall()
        if not rows:
            return []
        ids = [r[0] for r in rows]

        draft: Dict[int, List[tuple]] = defaultdict(list)
        players: Dict[int, List[tuple]] = defaultdict(list)
        pcols = {row[1] for row in conn.execute("PRAGMA table_info(match_players)")}
        hero_col = "hero_id" if "hero_id" in pcols else "NULL"
        chunk = 900
        for i in range(0, len(ids), chunk):
            part = ids[i:i + chunk]
            ph = ",".join("?" for _ in part)
            for mid, order, is_pick, team, hero in conn.execute(
                f'SELECT match_id, "order", is_pick, team, hero_id FROM draft_events WHERE match_id IN ({ph})', part
            ):
                draft[mid].append((order if order is not None else 0, bool(is_pick), int(team), int(hero)))
            for mid, slot, acc, hero in conn.execute(
                f"SELECT match_id, player_slot, account_id, {hero_col} FROM match_players WHERE match_id IN ({ph})", part
            ):
                players[mid].append((slot if slot is not None else 0, acc, hero))
        details, pstats = (_load_details(conn, ids, chunk) if with_details else ({}, {}))

    matches: List[Dict[str, Any]] = []
    for (mid, start, duration, rad_win, dataset, patch_id, leagueid, rtid, dtid, series_id, series_type, tier) in rows:
        events = sorted(draft.get(mid, []), key=lambda e: e[0])
        rad_picks = [h for _, p, t, h in events if p and t == 0]
        dire_picks = [h for _, p, t, h in events if p and t == 1]
        if len(rad_picks) != 5 or len(dire_picks) != 5:
            continue
        plist = sorted(players.get(mid, []), key=lambda x: x[0])
        rad_accs = [int(a) for s, a, _ in plist if s < 128 and a]
        dire_accs = [int(a) for s, a, _ in plist if s >= 128 and a]
        matches.append({
            "match_id": int(mid),
            "start_time": int(start) if start is not None else None,
            "duration": duration,
            "radiant_win": bool(rad_win),
            "dataset": dataset,
            "patch_id": patch_id,
            "leagueid": leagueid,
            "league_tier": tier,
            "series_id": series_id,
            "series_type": series_type,
            "radiant_team_id": rtid,
            "dire_team_id": dtid,
            "rad_heroes": rad_picks,
            "dire_heroes": dire_picks,
            "rad_bans": [h for _, p, t, h in events if not p and t == 0],
            "dire_bans": [h for _, p, t, h in events if not p and t == 1],
            "draft": events,
            "rad_account_ids": rad_accs,
            "dire_account_ids": dire_accs,
            "rad_hero_by_account": {int(a): int(h) for s, a, h in plist if s < 128 and a and h},
            "dire_hero_by_account": {int(a): int(h) for s, a, h in plist if s >= 128 and a and h},
        })
        if with_details:
            matches[-1]["detail"] = details.get(int(mid))
            matches[-1]["player_stats"] = pstats.get(int(mid), [])
    return matches


def _load_details(conn: sqlite3.Connection, ids: Sequence[int], chunk: int = 900):
    """``match_detail`` e ``player_match_stats`` por partida (vazio se as tabelas não existem)."""
    from ..db.schema import MATCH_DETAIL_COLUMNS, PLAYER_STAT_COLUMNS

    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    details: Dict[int, Dict[str, Any]] = {}
    pstats: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    if "match_detail" not in tables or "player_match_stats" not in tables:
        return details, pstats
    dcols, pcols = ", ".join(MATCH_DETAIL_COLUMNS), ", ".join(PLAYER_STAT_COLUMNS)
    for i in range(0, len(ids), chunk):
        part = list(ids[i:i + chunk])
        ph = ",".join("?" for _ in part)
        for row in conn.execute(f"SELECT {dcols} FROM match_detail WHERE match_id IN ({ph})", part):
            d = dict(zip(MATCH_DETAIL_COLUMNS, row))
            details[int(d["match_id"])] = d
        for row in conn.execute(f"SELECT {pcols} FROM player_match_stats WHERE match_id IN ({ph})", part):
            p = dict(zip(PLAYER_STAT_COLUMNS, row))
            p["is_radiant"] = (p.get("player_slot") or 0) < 128
            pstats[int(p["match_id"])].append(p)
    return details, pstats
