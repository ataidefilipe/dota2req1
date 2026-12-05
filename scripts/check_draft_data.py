"""P1: verifica quais dados de draft existem no banco, na OpenDota e na Steam ao vivo.

Responde à tabela "campo × offline × ao vivo" do ``docs/PLANO_PREDICAO_DRAFT.md`` (D4 posições, D7 ordem do
draft, D8 facetas, granularidade de patch). Grava só presença de campos e contagens — nenhum ``account_id``,
nome de jogador ou chave de API — em ``reports/draft/p1_data_availability.json``.

Uso::

    python scripts/check_draft_data.py                       # só o banco
    python scripts/check_draft_data.py --opendota --sample 30  # + /matches, /publicMatches e Explorer
    python scripts/check_draft_data.py --opendota --steam      # + Steam ao vivo (precisa de STEAM_API_KEY no ambiente)
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import sqlite3
import sys
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logger = logging.getLogger("check_draft_data")

OUT_PATH = os.path.join("reports", "draft", "p1_data_availability.json")
PLAYER_FIELDS = ("lane_role", "lane", "is_roaming", "hero_variant", "role", "facet")
MATCH_FIELDS = ("picks_bans", "draft_timings", "patch", "series_id", "series_type", "radiant_team_id")
STEAM_LIVE_URL = "https://api.steampowered.com/IDOTA2Match_570/GetLiveLeagueGames/v1/"


# ------------------------------------------------------------------ banco

def _ts(v: Any) -> Optional[str]:
    return datetime.fromtimestamp(int(v), timezone.utc).strftime("%Y-%m-%d") if v else None


def check_db(db_path: str) -> Dict[str, Any]:
    if not os.path.exists(db_path):
        return {"available": False, "error": f"banco não encontrado: {db_path}"}
    conn = sqlite3.connect(db_path)
    try:
        c = conn.cursor()
        tables = [r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
        columns = {t: [r[1] for r in c.execute(f'PRAGMA table_info("{t}")')] for t in tables}
        out: Dict[str, Any] = {"available": True, "tables": columns}
        if "matches" not in tables:
            return out
        out["matches_by_dataset"] = dict(c.execute("SELECT dataset, COUNT(*) FROM matches GROUP BY dataset").fetchall())
        n = c.execute("SELECT COUNT(*) FROM matches").fetchone()[0]
        out["n_matches"] = n
        out["duration_filled_pct"] = _pct(c.execute("SELECT COUNT(*) FROM matches WHERE duration > 0").fetchone()[0], n)
        out["series_id_filled_pct"] = _pct(c.execute("SELECT COUNT(*) FROM matches WHERE series_id IS NOT NULL").fetchone()[0], n) \
            if "series_id" in columns["matches"] else None
        out["patches"] = [
            {"patch_id": p, "matches": k, "first": _ts(a), "last": _ts(b)}
            for p, k, a, b in c.execute(
                "SELECT patch_id, COUNT(*), MIN(start_time), MAX(start_time) FROM matches GROUP BY patch_id ORDER BY patch_id")
        ]
        if "draft_events" in tables:
            with_draft = c.execute("SELECT COUNT(DISTINCT match_id) FROM draft_events").fetchone()[0]
            per_match = c.execute(
                'SELECT AVG(k), AVG(picks), AVG(bans), AVG(orders) FROM (SELECT match_id, COUNT(*) k, '
                'SUM(is_pick) picks, SUM(1 - is_pick) bans, COUNT(DISTINCT "order") orders '
                'FROM draft_events GROUP BY match_id)').fetchone()
            out["draft_events"] = {
                "matches_with_draft_pct": _pct(with_draft, n),
                "avg_events": _r(per_match[0]), "avg_picks": _r(per_match[1]), "avg_bans": _r(per_match[2]),
                "avg_distinct_order": _r(per_match[3]),
                "order_usable": bool(per_match[3] and per_match[0] and per_match[3] >= 0.95 * per_match[0]),
            }
        if "match_players" in tables:
            cols = columns["match_players"]
            np_ = c.execute("SELECT COUNT(*) FROM match_players").fetchone()[0]
            filled = {}
            for col in ("hero_id", "account_id", "rank_tier", "computed_mmr") + PLAYER_FIELDS:
                filled[col] = _pct(c.execute(f'SELECT COUNT(*) FROM match_players WHERE "{col}" IS NOT NULL').fetchone()[0], np_) \
                    if col in cols else None
            out["match_players"] = {"rows": np_, "filled_pct": filled}
        if "patch_ref" in tables:
            out["patch_ref"] = [{"patch_id": p, "name": nm, "date": d}
                                for p, nm, d in c.execute("SELECT patch_id, name, date FROM patch_ref ORDER BY patch_id")]
        return out
    finally:
        conn.close()


def _pct(a: Any, b: Any) -> Optional[float]:
    return round(100.0 * float(a) / float(b), 2) if b else None


def _r(x: Any) -> Optional[float]:
    return round(float(x), 2) if x is not None else None


# ------------------------------------------------------------------ OpenDota

def field_presence(records: Iterable[Dict[str, Any]], fields: Sequence[str]) -> Dict[str, float]:
    records = list(records)
    if not records:
        return {f: 0.0 for f in fields}
    return {f: round(100.0 * sum(1 for r in records if r.get(f) is not None) / len(records), 1) for f in fields}


def check_opendota(get: Callable[[str, Optional[dict]], Any], match_ids: Sequence[int]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    matches, players = [], []
    for mid in match_ids:
        m = get(f"/matches/{int(mid)}", None)
        if isinstance(m, dict) and m.get("match_id"):
            matches.append(m)
            players.extend(p for p in (m.get("players") or []) if isinstance(p, dict))
    pb = [m.get("picks_bans") or [] for m in matches]
    out["matches"] = {
        "sampled": len(matches),
        "match_fields_pct": field_presence(matches, MATCH_FIELDS),
        "player_fields_pct": field_presence(players, PLAYER_FIELDS),
        "picks_bans_with_order_pct": round(100.0 * sum(1 for x in pb if x and all("order" in e for e in x)) / len(pb), 1)
        if pb else 0.0,
        "lane_role_values": dict(Counter(p.get("lane_role") for p in players if p.get("lane_role") is not None)),
        "hero_variant_values": len({(p.get("hero_id"), p.get("hero_variant")) for p in players if p.get("hero_variant") is not None}),
    }
    pub = get("/publicMatches", {"min_rank": 80})
    pub = pub if isinstance(pub, list) else []
    out["public_matches"] = {
        "rows": len(pub),
        "fields": sorted({k for r in pub for k in r.keys()}),
        "radiant_team_type": type(pub[0].get("radiant_team")).__name__ if pub else None,
        "avg_rank_tier": dict(Counter(r.get("avg_rank_tier") for r in pub)),
        "oldest": _ts(min((r.get("start_time") or 0 for r in pub), default=0)),
        "newest": _ts(max((r.get("start_time") or 0 for r in pub), default=0)),
    }
    cols = get("/explorer", {"sql": "SELECT table_name, column_name FROM information_schema.columns "
                                    "WHERE table_name IN ('public_matches', 'public_player_matches') ORDER BY 1, 2"})
    rows = cols.get("rows") if isinstance(cols, dict) else None
    out["explorer"] = {
        "available": rows is not None,
        "error": (cols or {}).get("err") if isinstance(cols, dict) else "sem resposta",
        "columns": {t: [r["column_name"] for r in rows if r["table_name"] == t] for t in
                    ("public_matches", "public_player_matches")} if rows else None,
    }
    return out


# ------------------------------------------------------------------ Steam ao vivo

def summarize_steam_live(payload: Any) -> Dict[str, Any]:
    games = ((payload or {}).get("result") or {}).get("games") or []
    out: Dict[str, Any] = {"live_games": len(games)}
    if not games:
        out["note"] = "sem jogos ao vivo agora; rode de novo durante um torneio"
        return out
    pick_keys, player_keys, game_keys, sb_keys = set(), set(), set(), set()
    with_picks = with_bans = 0
    for g in games:
        game_keys.update(g.keys())
        sb = g.get("scoreboard") or {}
        sb_keys.update(sb.keys())
        for side in ("radiant", "dire"):
            s = sb.get(side) or {}
            if s.get("picks"):
                with_picks += 1
                for p in s["picks"]:
                    pick_keys.update(p.keys())
            if s.get("bans"):
                with_bans += 1
            for p in s.get("players") or []:
                player_keys.update(p.keys())
        for p in g.get("players") or []:
            player_keys.update(p.keys())
    out.update({
        "game_fields": sorted(game_keys),
        "scoreboard_fields": sorted(sb_keys),
        "pick_fields": sorted(pick_keys),
        "player_fields": sorted(player_keys),  # só os nomes dos campos, nunca os valores
        "sides_with_picks": with_picks,
        "sides_with_bans": with_bans,
        "has_pick_order": any(k in pick_keys for k in ("order", "pick_order")),
        "has_facet": any("variant" in k or "facet" in k for k in player_keys | pick_keys),
        "has_account_id": "account_id" in player_keys,
    })
    return out


def check_steam(http_get: Callable[[str, dict], Any]) -> Dict[str, Any]:
    key = os.environ.get("STEAM_API_KEY", "")
    if not key:
        return {"available": False, "error": "STEAM_API_KEY ausente no ambiente"}
    try:
        payload = http_get(STEAM_LIVE_URL, {"key": key})
    except Exception as exc:  # nunca imprime a URL com a chave
        return {"available": False, "error": type(exc).__name__}
    return {"available": True, **summarize_steam_live(payload)}


# ------------------------------------------------------------------ tabela

def availability_table(res: Dict[str, Any]) -> List[Dict[str, Any]]:
    db = res.get("db") or {}
    od = (res.get("opendota") or {}).get("matches") or {}
    live = res.get("steam") or {}
    mp_cols = ((db.get("tables") or {}).get("match_players")) or []
    pf = od.get("player_fields_pct") or {}
    return [
        {"campo": "ordem do draft", "banco": (db.get("draft_events") or {}).get("order_usable"),
         "opendota": od.get("picks_bans_with_order_pct"), "ao_vivo": live.get("has_pick_order")},
        {"campo": "bans", "banco": ((db.get("draft_events") or {}).get("avg_bans") or 0) > 0,
         "opendota": od.get("picks_bans_with_order_pct"), "ao_vivo": (live.get("sides_with_bans") or 0) > 0 if live.get("available") else None},
        {"campo": "lane_role / posição (D4)", "banco": "lane_role" in mp_cols, "opendota": pf.get("lane_role"),
         "ao_vivo": None},
        {"campo": "faceta hero_variant (D8)", "banco": "hero_variant" in mp_cols, "opendota": pf.get("hero_variant"),
         "ao_vivo": live.get("has_facet")},
        {"campo": "contas dos jogadores", "banco": "account_id" in mp_cols, "opendota": None,
         "ao_vivo": live.get("has_account_id")},
        {"campo": "duração", "banco": (db.get("duration_filled_pct") or 0) > 0, "opendota": None, "ao_vivo": None},
    ]


def main(argv: Optional[Sequence[str]] = None, http_get: Optional[Callable] = None,
         od_get: Optional[Callable] = None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=None, help="SQLite (padrão: Config.SQLITE_PATH)")
    ap.add_argument("--opendota", action="store_true")
    ap.add_argument("--sample", type=int, default=20, help="partidas pro recentes para /matches")
    ap.add_argument("--steam", action="store_true")
    ap.add_argument("--out", default=OUT_PATH)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    db_path = args.db
    if db_path is None:
        from src.config import Config

        db_path = Config.SQLITE_PATH
    res: Dict[str, Any] = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                           "db": check_db(db_path)}
    if args.opendota:
        if od_get is None:
            from src.opendota.client import OpenDotaClient

            client = OpenDotaClient()
            od_get = lambda ep, params: client.get(ep, params)  # noqa: E731
        ids: List[int] = []
        if res["db"].get("available"):
            conn = sqlite3.connect(db_path)
            ids = [r[0] for r in conn.execute(
                "SELECT match_id FROM matches WHERE dataset = 'pro' ORDER BY start_time DESC LIMIT ?", (args.sample,))]
            conn.close()
        if not ids:
            pro = od_get("/proMatches", None)
            ids = [int(m["match_id"]) for m in (pro or [])[: args.sample] if isinstance(m, dict)]
        res["opendota"] = check_opendota(od_get, ids)
    if args.steam:
        if http_get is None:
            import requests

            def http_get(url: str, params: dict) -> Any:
                r = requests.get(url, params=params, timeout=20)
                r.raise_for_status()
                return r.json()
        res["steam"] = check_steam(http_get)
    res["table"] = availability_table(res)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False, default=str)
    print("| Campo | Banco | OpenDota (% partidas) | Steam ao vivo |\n|---|---|---|---|")
    for row in res["table"]:
        print(f"| {row['campo']} | {row['banco']} | {row['opendota']} | {row['ao_vivo']} |")
    logger.info(f"P1 gravado em {args.out}")
    return res


if __name__ == "__main__":
    main()
