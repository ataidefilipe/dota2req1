"""Ingestão das estatísticas detalhadas de partidas pro via OpenDota Explorer (fase Q, task Q0b).

Complementa ``explorer_ingest`` (que traz draft, contas e heróis) com o que a partida mostrou sobre a força
dos times e dos jogadores: placar de kills, vantagem de ouro/XP aos 10 e 20 min e no fim, cluster do servidor
e, por jogador, K/D/A, GPM/XPM, ouro/last hits/XP aos 10 min, ``lane``/``lane_role``/``is_roaming`` e wards.

As colunas pedidas ao Explorer são filtradas pelo esquema salvo por ``scripts/check_q0_data.py``
(``reports/q/q0_schema.json``). Se o Explorer recusar as expressões de array (``radiant_gold_adv[11]``,
``gold_t[11]``), a janela é refeita sem elas, com aviso.

LGPD: ``player_match_stats`` guarda ``account_id`` (dado pessoal pseudonimizado). Rode só depois do
alinhamento com a Segurança da Informação (``docs/PLANO_FASE_Q.md`` §6). Caso o seu projeto envolva dados
pessoais ou dados pessoais sensíveis, comunique ao time de Segurança da Informação através do e-mail
seginfo@gcb.com.br.

Uso (em uma rede com acesso à OpenDota)::

    python -m src.opendota.detail_ingest --since 2024-01-01 --until 2026-12-03 --window-days 3
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
import os
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from ..config import Config
from ..db import repo
from ..db.schema import init_db
from ..features.filters import MIN_MATCH_DURATION_S

logger = logging.getLogger(__name__)

DEFAULT_SCHEMA_PATH = os.path.join("reports", "q", "q0_schema.json")
DEFAULT_TIERS = ("premium", "professional", "amateur")

# (alias no banco, coluna de origem no Explorer, expressão SQL, usa array?)
MATCH_FIELDS: Tuple[Tuple[str, str, str, bool], ...] = (
    ("radiant_score", "radiant_score", "m.radiant_score", False),
    ("dire_score", "dire_score", "m.dire_score", False),
    ("gold_adv_10", "radiant_gold_adv", "m.radiant_gold_adv[11]", True),
    ("gold_adv_20", "radiant_gold_adv", "m.radiant_gold_adv[21]", True),
    ("gold_adv_end", "radiant_gold_adv", "m.radiant_gold_adv[array_length(m.radiant_gold_adv, 1)]", True),
    ("xp_adv_10", "radiant_xp_adv", "m.radiant_xp_adv[11]", True),
    ("xp_adv_20", "radiant_xp_adv", "m.radiant_xp_adv[21]", True),
    ("first_blood_time", "first_blood_time", "m.first_blood_time", False),
    ("cluster", "cluster", "m.cluster", False),
    ("parse_version", "version", "m.version", False),
)
PLAYER_FIELDS: Tuple[Tuple[str, str, str, bool], ...] = (
    ("account_id", "account_id", "pm.account_id", False),
    ("hero_id", "hero_id", "pm.hero_id", False),
    ("kills", "kills", "pm.kills", False),
    ("deaths", "deaths", "pm.deaths", False),
    ("assists", "assists", "pm.assists", False),
    ("gold_per_min", "gold_per_min", "pm.gold_per_min", False),
    ("xp_per_min", "xp_per_min", "pm.xp_per_min", False),
    ("last_hits", "last_hits", "pm.last_hits", False),
    ("denies", "denies", "pm.denies", False),
    ("hero_damage", "hero_damage", "pm.hero_damage", False),
    ("tower_damage", "tower_damage", "pm.tower_damage", False),
    ("hero_healing", "hero_healing", "pm.hero_healing", False),
    ("gold_10", "gold_t", "pm.gold_t[11]", True),
    ("lh_10", "lh_t", "pm.lh_t[11]", True),
    ("xp_10", "xp_t", "pm.xp_t[11]", True),
    ("lane", "lane", "pm.lane", False),
    ("lane_role", "lane_role", "pm.lane_role", False),
    ("is_roaming", "is_roaming", "pm.is_roaming", False),
    ("obs_placed", "obs_placed", "pm.obs_placed", False),
    ("sen_placed", "sen_placed", "pm.sen_placed", False),
)

_WHERE = """
FROM {from_clause}
JOIN leagues l ON l.leagueid = m.leagueid
WHERE m.start_time >= {start} AND m.start_time < {end}
  AND l.tier IN ({tiers})
  AND m.duration >= {min_duration}
"""


# ------------------------------------------------------------------ esquema

def load_schema(path: str = DEFAULT_SCHEMA_PATH) -> Optional[Set[Tuple[str, str]]]:
    """Pares (tabela, coluna) do Explorer salvos por Q0a; None = esquema desconhecido (pede tudo)."""
    if not path or not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    rows = data.get("columns", data) if isinstance(data, dict) else data
    out = set()
    for r in rows or []:
        t, c = r.get("table_name"), r.get("column_name")
        if t and c:
            out.add((str(t), str(c)))
    return out or None


def select_fields(fields: Sequence[Tuple[str, str, str, bool]], table: str,
                  schema: Optional[Set[Tuple[str, str]]], allow_arrays: bool = True) -> List[Tuple[str, str]]:
    """(alias, expressão) das colunas que existem no esquema (todas, se o esquema for desconhecido)."""
    out = []
    for alias, col, expr, is_array in fields:
        if is_array and not allow_arrays:
            continue
        if schema is not None and (table, col) not in schema:
            continue
        out.append((alias, expr))
    return out


def build_queries(start: int, end: int, tiers: Sequence[str], min_duration: int,
                  schema: Optional[Set[Tuple[str, str]]] = None, allow_arrays: bool = True) -> Tuple[str, str]:
    tiers_sql = ",".join(f"'{t}'" for t in tiers)
    fmt = dict(start=int(start), end=int(end), tiers=tiers_sql, min_duration=int(min_duration))
    mf = select_fields(MATCH_FIELDS, "matches", schema, allow_arrays)
    pf = select_fields(PLAYER_FIELDS, "player_matches", schema, allow_arrays)
    m_sel = ", ".join(["m.match_id"] + [f"{e} AS {a}" for a, e in mf])
    p_sel = ", ".join(["pm.match_id", "pm.player_slot"] + [f"{e} AS {a}" for a, e in pf])
    q_match = f"SELECT {m_sel}" + _WHERE.format(from_clause="matches m", **fmt)
    q_players = f"SELECT {p_sel}" + _WHERE.format(from_clause="player_matches pm JOIN matches m ON m.match_id = pm.match_id",
                                                  **fmt)
    return q_match, q_players


# ------------------------------------------------------------------ conversão

def _num(v: Any) -> Optional[float]:
    if v is None or isinstance(v, bool):
        return None if v is None else float(v)
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def to_detail_rows(match_rows: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for r in match_rows:
        row = {"match_id": int(r["match_id"])}
        for alias, _, _, _ in MATCH_FIELDS:
            row[alias] = _num(r.get(alias))
        row["parsed"] = int(row.get("parse_version") is not None or row.get("gold_adv_10") is not None)
        out.append(row)
    return out


def to_player_rows(player_rows: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for r in player_rows:
        row = {"match_id": int(r["match_id"]), "player_slot": int(r.get("player_slot") or 0)}
        for alias, _, _, _ in PLAYER_FIELDS:
            v = r.get(alias)
            row[alias] = None if v is None else (int(bool(v)) if isinstance(v, bool) else _num(v))
        if row.get("account_id") is not None:
            row["account_id"] = int(row["account_id"])
        if row.get("hero_id") is not None:
            row["hero_id"] = int(row["hero_id"])
        out.append(row)
    return out


def _rows(payload: Any) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    if payload is None:
        return [], "sem resposta"
    if isinstance(payload, dict):
        if payload.get("err"):
            return [], str(payload["err"])
        return list(payload.get("rows") or []), None
    return [], f"resposta inesperada: {type(payload).__name__}"


# ------------------------------------------------------------------ ingestão

def fetch_window(client: Any, start: int, end: int, tiers: Sequence[str], min_duration: int,
                 schema: Optional[Set[Tuple[str, str]]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], bool]:
    """Linhas de partida e de jogador da janela; refaz sem arrays se o Explorer recusar. Devolve (m, p, sem_arrays)."""
    for allow_arrays in (True, False):
        qm, qp = build_queries(start, end, tiers, min_duration, schema, allow_arrays)
        m_rows, err_m = _rows(client.get("/explorer", {"sql": qm}))
        if err_m is None:
            p_rows, err_p = _rows(client.get("/explorer", {"sql": qp})) if m_rows else ([], None)
            if err_p is None:
                return m_rows, p_rows, not allow_arrays
            err_m = err_p
        logger.warning(f"[detail] janela {start}-{end} falhou ({err_m})" + ("; refazendo sem arrays" if allow_arrays else ""))
    return [], [], True


def ingest_details(since_ts: int, until_ts: int, window_days: float = 3.0, tiers: Sequence[str] = DEFAULT_TIERS,
                   min_duration: int = MIN_MATCH_DURATION_S, schema_path: str = DEFAULT_SCHEMA_PATH,
                   client: Any = None, sleep_s: float = 1.0) -> Dict[str, int]:
    init_db()
    if client is None:
        from .client import OpenDotaClient

        client = OpenDotaClient()
    schema = load_schema(schema_path)
    if schema is None:
        logger.warning(f"Esquema do Explorer não encontrado em {schema_path}: pedindo todas as colunas (rode Q0a antes).")
    stats = {"windows": 0, "matches": 0, "parsed": 0, "players": 0, "windows_without_arrays": 0, "failed_windows": 0}
    step = int(window_days * 86400)
    cursor = int(since_ts)
    while cursor < until_ts:
        end = min(cursor + step, int(until_ts))
        m_rows, p_rows, no_arrays = fetch_window(client, cursor, end, tiers, min_duration, schema)
        stats["windows"] += 1
        if not m_rows and no_arrays:
            stats["failed_windows"] += 1
        stats["windows_without_arrays"] += int(no_arrays and bool(m_rows))
        details = to_detail_rows(m_rows)
        players = to_player_rows(p_rows)
        with repo.get_db_connection() as conn:
            repo.save_match_details(details, conn)
            repo.save_player_stats(players, conn)
            conn.commit()
        stats["matches"] += len(details)
        stats["parsed"] += sum(d["parsed"] for d in details)
        stats["players"] += len(players)
        logger.info(f"[detail] {datetime.fromtimestamp(cursor, timezone.utc):%Y-%m-%d} → "
                    f"{datetime.fromtimestamp(end, timezone.utc):%Y-%m-%d}: {len(details)} partidas | totais {stats}")
        cursor = end
        if sleep_s:
            time.sleep(sleep_s)
    return stats


def _parse_date(value: str) -> int:
    if value == "now":
        return int(time.time())
    return int(datetime.fromisoformat(value).replace(tzinfo=timezone.utc).timestamp())


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, int]:
    from ..logger import setup_logging

    setup_logging()
    ap = argparse.ArgumentParser(description="Estatísticas detalhadas de partidas pro via OpenDota Explorer (fase Q)")
    ap.add_argument("--since", required=True, help="Data inicial (YYYY-MM-DD)")
    ap.add_argument("--until", default="now", help="Data final (YYYY-MM-DD ou 'now')")
    ap.add_argument("--window-days", type=float, default=3.0)
    ap.add_argument("--tiers", default=",".join(DEFAULT_TIERS))
    ap.add_argument("--min-duration", type=int, default=MIN_MATCH_DURATION_S)
    ap.add_argument("--schema", default=DEFAULT_SCHEMA_PATH)
    args = ap.parse_args(argv)
    stats = ingest_details(_parse_date(args.since), _parse_date(args.until), window_days=args.window_days,
                           tiers=tuple(t.strip() for t in args.tiers.split(",") if t.strip()),
                           min_duration=args.min_duration, schema_path=args.schema)
    print(f"Ingestão detalhada concluída: {stats} (SQLITE_PATH={Config.SQLITE_PATH})")
    return stats


if __name__ == "__main__":
    main()
