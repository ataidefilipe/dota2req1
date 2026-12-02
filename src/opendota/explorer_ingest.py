"""Ingestão em lote de partidas profissionais via OpenDota Explorer (SQL) — Fase 2.

Uma consulta por janela de tempo traz partidas pro com draft, jogadores (account_id + herói),
série e tier da liga. Isso permite:
- reconstruir anos de histórico (Elo/Glicko de longo prazo, sem reset por patch);
- incluir partidas curtas (atropelos), que o antigo filtro de 30 minutos descartava;
- guardar ``series_id``/``series_type`` e ``league_tier`` para features de contexto.

Uso (em uma rede com acesso à OpenDota):
    python -m src.opendota.explorer_ingest --since 2024-01-01 --window-days 7
"""

import argparse
from datetime import datetime, timezone
import json
import logging
import os
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

from ..config import Config
from ..db import repo
from ..db.schema import init_db
from ..features.filters import MIN_MATCH_DURATION_S, is_valid_match
from .client import OpenDotaClient

logger = logging.getLogger(__name__)

PRO_TIERS = ("premium", "professional")

MATCHES_SQL = """
SELECT m.match_id, m.start_time, m.duration, m.radiant_win, m.leagueid, m.game_mode, m.lobby_type,
       m.radiant_team_id, m.dire_team_id, m.series_id, m.series_type, m.picks_bans,
       l.tier AS league_tier, l.name AS league_name, mp.patch AS patch_name
FROM matches m
JOIN leagues l ON l.leagueid = m.leagueid
LEFT JOIN match_patch mp ON mp.match_id = m.match_id
WHERE m.start_time >= {start} AND m.start_time < {end}
  AND l.tier IN ({tiers})
  AND m.duration >= {min_duration}
ORDER BY m.match_id
LIMIT {limit}
"""

PLAYERS_SQL = """
SELECT pm.match_id, pm.account_id, pm.hero_id, pm.player_slot, pm.leaver_status
FROM player_matches pm
JOIN matches m ON m.match_id = pm.match_id
JOIN leagues l ON l.leagueid = m.leagueid
WHERE m.start_time >= {start} AND m.start_time < {end}
  AND l.tier IN ({tiers})
  AND m.duration >= {min_duration}
"""


def load_patch_name_map(path: str = os.path.join("data", "constants", "patch.json")) -> Dict[str, int]:
    """'7.42' -> 61 (ids de patch usados no projeto)."""
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        patches = json.load(f)
    return {str(p["name"]): int(p["id"]) for p in patches if "name" in p and "id" in p}


def _rows(payload: Any) -> List[Dict[str, Any]]:
    if isinstance(payload, dict):
        if payload.get("err"):
            raise RuntimeError(f"Explorer error: {payload['err']}")
        return list(payload.get("rows") or [])
    return []


def build_match_payloads(
    match_rows: Iterable[Dict[str, Any]],
    player_rows: Iterable[Dict[str, Any]],
    patch_map: Dict[str, int],
) -> List[Dict[str, Any]]:
    """Converte linhas do explorer em payloads no formato de ``/matches/{id}`` da OpenDota."""
    players_by_match: Dict[int, List[Dict[str, Any]]] = {}
    for p in player_rows:
        players_by_match.setdefault(int(p["match_id"]), []).append({
            "account_id": p.get("account_id"),
            "hero_id": p.get("hero_id"),
            "player_slot": p.get("player_slot"),
            "leaver_status": p.get("leaver_status") or 0,
        })

    payloads = []
    for m in match_rows:
        mid = int(m["match_id"])
        pbs = m.get("picks_bans")
        if isinstance(pbs, str):
            try:
                pbs = json.loads(pbs)
            except json.JSONDecodeError:
                pbs = None
        patch_name = m.get("patch_name")
        payloads.append({
            "match_id": mid,
            "start_time": m.get("start_time"),
            "duration": m.get("duration"),
            "radiant_win": m.get("radiant_win"),
            "leagueid": m.get("leagueid"),
            "game_mode": m.get("game_mode"),
            "lobby_type": m.get("lobby_type"),
            "radiant_team_id": m.get("radiant_team_id"),
            "dire_team_id": m.get("dire_team_id"),
            "series_id": m.get("series_id"),
            "series_type": m.get("series_type"),
            "patch": patch_map.get(str(patch_name)) if patch_name is not None else None,
            "league": {"tier": m.get("league_tier"), "name": m.get("league_name")},
            "picks_bans": pbs or [],
            "players": sorted(players_by_match.get(mid, []), key=lambda x: x.get("player_slot") or 0),
        })
    return payloads


def dataset_for_tier(tier: Optional[str]) -> str:
    return "pro" if (tier or "").lower() in PRO_TIERS else "community"


def fetch_window(
    client: OpenDotaClient,
    start: int,
    end: int,
    tiers: Tuple[str, ...],
    min_duration: int,
    limit: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    tiers_sql = ",".join(f"'{t}'" for t in tiers)
    fmt = dict(start=int(start), end=int(end), tiers=tiers_sql, min_duration=int(min_duration), limit=int(limit))
    match_rows = _rows(client.get("/explorer", {"sql": MATCHES_SQL.format(**fmt)}))
    if not match_rows:
        return [], []
    player_rows = _rows(client.get("/explorer", {"sql": PLAYERS_SQL.format(**fmt)}))
    return match_rows, player_rows


def ingest_range(
    since_ts: int,
    until_ts: int,
    window_days: float = 7.0,
    tiers: Tuple[str, ...] = ("premium", "professional", "amateur"),
    min_duration: int = MIN_MATCH_DURATION_S,
    limit_per_window: int = 5000,
    client: Optional[OpenDotaClient] = None,
) -> Dict[str, int]:
    init_db()
    client = client or OpenDotaClient()
    patch_map = load_patch_name_map()
    stats = {"windows": 0, "fetched": 0, "saved": 0, "rejected": 0}
    step = int(window_days * 86400)
    cursor = int(since_ts)
    while cursor < until_ts:
        end = min(cursor + step, int(until_ts))
        match_rows, player_rows = fetch_window(client, cursor, end, tiers, min_duration, limit_per_window)
        if len(match_rows) >= limit_per_window:
            logger.warning(f"Janela {cursor}-{end} atingiu o LIMIT ({limit_per_window}); reduza --window-days.")
        payloads = build_match_payloads(match_rows, player_rows, patch_map)
        stats["windows"] += 1
        stats["fetched"] += len(payloads)
        for payload in payloads:
            ok = is_valid_match(
                payload,
                target_patch=None,
                max_leaver_status=1,
                allowed_game_modes=(1, 2, 16, 22),
                min_duration=min_duration,
            )
            if ok and repo.save_full_match(payload, dataset_for_tier(payload["league"].get("tier"))):
                stats["saved"] += 1
            else:
                stats["rejected"] += 1
        logger.info(
            f"[explorer] {datetime.fromtimestamp(cursor, timezone.utc):%Y-%m-%d} → "
            f"{datetime.fromtimestamp(end, timezone.utc):%Y-%m-%d}: {len(payloads)} partidas | totais {stats}"
        )
        cursor = end
        time.sleep(1.0)
    return stats


def _parse_date(value: str) -> int:
    if value == "now":
        return int(time.time())
    return int(datetime.fromisoformat(value).replace(tzinfo=timezone.utc).timestamp())


def main():
    from ..logger import setup_logging

    setup_logging()
    parser = argparse.ArgumentParser(description="Ingestão em lote de partidas pro via OpenDota Explorer")
    parser.add_argument("--since", required=True, help="Data inicial (YYYY-MM-DD)")
    parser.add_argument("--until", default="now", help="Data final (YYYY-MM-DD ou 'now')")
    parser.add_argument("--window-days", type=float, default=7.0)
    parser.add_argument("--tiers", default="premium,professional,amateur")
    parser.add_argument("--min-duration", type=int, default=MIN_MATCH_DURATION_S)
    args = parser.parse_args()
    stats = ingest_range(
        _parse_date(args.since),
        _parse_date(args.until),
        window_days=args.window_days,
        tiers=tuple(t.strip() for t in args.tiers.split(",") if t.strip()),
        min_duration=args.min_duration,
    )
    print(f"Ingestão concluída: {stats} (SQLITE_PATH={Config.SQLITE_PATH})")


if __name__ == "__main__":
    main()
