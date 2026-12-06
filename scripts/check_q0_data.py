"""Q0a da fase Q (``docs/PLANO_FASE_Q.md``): o que a OpenDota tem para prever antes do horn.

Precisa de rede (OpenDota). Faz, nesta ordem:

1. **Esquema do Explorer** (``/schema``): colunas de ``matches``, ``player_matches`` e ``leagues`` →
   ``reports/q/q0_schema.json`` (lido por ``src.opendota.detail_ingest``).
2. **Cobertura do parse** no pro (tiers premium/professional), por janela: partidas, com ``version``, com
   ``radiant_gold_adv`` e, por jogador, com ``lane_role`` e ``gold_t``.
3. **Volume por tier e mês** (todas as ligas, inclusive fora de premium/professional/amateur), para explicar a
   queda de ~2.300 para ~900 partidas pro por mês no 7.41; e o mesmo no banco local, se existir.
4. **Latência de parse**: amostra de partidas pro recentes (``/proMatches``) e, para cada uma, se ``/matches/{id}``
   já está parseada, por idade desde o fim. O p90 vira o ``detail_lag_hours`` pré-registrado.
5. **Constantes de cluster e região** (``/constants/cluster`` e ``/constants/region``) → ``data/constants/``,
   usadas pelo Elo de região (Q6).

Uso::

    python scripts/check_q0_data.py --lag-sample 80
    python scripts/check_q0_data.py --skip-coverage --skip-volume   # só latência e constantes

Saída: ``reports/q/q0_data.json`` e um resumo no terminal. Nenhum ``account_id`` é gravado.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logger = logging.getLogger("check_q0")

REPORT_DIR = os.path.join("reports", "q")
SCHEMA_TABLES = ("matches", "player_matches", "leagues", "match_patch", "teams")
LAG_BUCKETS_H = (1, 3, 6, 12, 24, 48)
PRO_TIERS_SQL = "'premium','professional'"
DAY = 86400


def _ts(date: str) -> int:
    return int(datetime.fromisoformat(date).replace(tzinfo=timezone.utc).timestamp())


def _rows(payload: Any) -> List[Dict[str, Any]]:
    if isinstance(payload, dict):
        if payload.get("err"):
            raise RuntimeError(str(payload["err"]))
        return list(payload.get("rows") or [])
    if isinstance(payload, list):
        return payload
    return []


def explorer(client: Any, sql: str) -> List[Dict[str, Any]]:
    return _rows(client.get("/explorer", {"sql": sql}))


# ------------------------------------------------------------------ 1. esquema

def fetch_schema(client: Any) -> List[Dict[str, Any]]:
    payload = client.get("/schema")
    rows = payload if isinstance(payload, list) else _rows(payload)
    return [{"table_name": r.get("table_name"), "column_name": r.get("column_name"), "data_type": r.get("data_type")}
            for r in rows if r.get("table_name") in SCHEMA_TABLES]


# ------------------------------------------------------------------ 2. cobertura

def coverage(client: Any, since: int, until: int, step_days: int = 30) -> List[Dict[str, Any]]:
    out = []
    cur = since
    while cur < until:
        end = min(cur + step_days * DAY, until)
        where = (f"FROM matches m JOIN leagues l ON l.leagueid = m.leagueid "
                 f"WHERE m.start_time >= {cur} AND m.start_time < {end} AND l.tier IN ({PRO_TIERS_SQL})")
        row: Dict[str, Any] = {"from": _iso(cur), "to": _iso(end)}
        try:
            m = explorer(client, "SELECT count(*) AS n, count(m.version) AS n_parsed, "
                                 f"count(m.radiant_gold_adv) AS n_gold_adv, count(m.cluster) AS n_cluster {where}")
            row.update(m[0] if m else {})
            p = explorer(client, "SELECT count(*) AS n_players, count(pm.lane_role) AS n_lane_role, "
                                 "count(pm.gold_t) AS n_gold_t "
                                 f"FROM player_matches pm JOIN matches m ON m.match_id = pm.match_id "
                                 f"JOIN leagues l ON l.leagueid = m.leagueid WHERE m.start_time >= {cur} "
                                 f"AND m.start_time < {end} AND l.tier IN ({PRO_TIERS_SQL})")
            row.update(p[0] if p else {})
        except RuntimeError as exc:
            row["error"] = str(exc)[:300]
        n, npl = _f(row.get("n")), _f(row.get("n_players"))
        row["parsed_pct"] = _pct(row.get("n_parsed"), n)
        row["gold_adv_pct"] = _pct(row.get("n_gold_adv"), n)
        row["lane_role_pct"] = _pct(row.get("n_lane_role"), npl)
        row["gold_t_pct"] = _pct(row.get("n_gold_t"), npl)
        out.append(row)
        logger.info(f"[cobertura] {row}")
        cur = end
    return out


# ------------------------------------------------------------------ 3. volume

def volume_by_tier(client: Any, since: int, until: int, step_days: int = 90) -> List[Dict[str, Any]]:
    agg: Dict[Tuple[str, str], int] = {}
    cur = since
    while cur < until:
        end = min(cur + step_days * DAY, until)
        sql = ("SELECT extract(year from to_timestamp(m.start_time))::int AS y, "
               "extract(month from to_timestamp(m.start_time))::int AS mo, "
               "coalesce(l.tier, '(sem liga)') AS tier, count(*) AS n "
               "FROM matches m LEFT JOIN leagues l ON l.leagueid = m.leagueid "
               f"WHERE m.start_time >= {cur} AND m.start_time < {end} AND m.leagueid > 0 "
               "GROUP BY 1, 2, 3")
        try:
            for r in explorer(client, sql):
                key = (f"{int(r['y']):04d}-{int(r['mo']):02d}", str(r["tier"]))
                agg[key] = agg.get(key, 0) + int(r["n"])
        except RuntimeError as exc:
            logger.warning(f"[volume] {_iso(cur)}: {exc}")
        cur = end
    return [{"month": m, "tier": t, "n": n} for (m, t), n in sorted(agg.items())]


def local_volume(db_path: Optional[str]) -> List[Dict[str, Any]]:
    if not db_path or not os.path.exists(db_path):
        return []
    with sqlite3.connect(db_path) as conn:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(matches)")}
        tier = "league_tier" if "league_tier" in cols else "NULL"
        rows = conn.execute(
            f"SELECT strftime('%Y-%m', start_time, 'unixepoch') AS mo, dataset, coalesce({tier}, '(nulo)'), count(*) "
            "FROM matches GROUP BY 1, 2, 3 ORDER BY 1, 2, 3").fetchall()
    return [{"month": r[0], "dataset": r[1], "tier": r[2], "n": int(r[3])} for r in rows]


# ------------------------------------------------------------------ 4. latência de parse

def is_parsed(match: Optional[Dict[str, Any]]) -> Optional[bool]:
    if not isinstance(match, dict) or not match.get("match_id"):
        return None
    return bool(match.get("version") is not None or match.get("radiant_gold_adv"))


def parse_lag_sample(client: Any, sample: int = 80, max_age_h: float = 48.0,
                     now: Optional[float] = None) -> List[Dict[str, Any]]:
    now = float(now if now is not None else time.time())
    recent = client.get("/proMatches") or []
    out = []
    for m in recent:
        try:
            end = float(m["start_time"]) + float(m.get("duration") or 0)
        except (KeyError, TypeError, ValueError):
            continue
        age_h = (now - end) / 3600.0
        if age_h < 0 or age_h > max_age_h:
            continue
        parsed = is_parsed(client.get(f"/matches/{int(m['match_id'])}"))
        if parsed is None:
            continue
        out.append({"match_id": int(m["match_id"]), "age_h": round(age_h, 2), "parsed": parsed})
        if len(out) >= sample:
            break
    return out


def lag_summary(sample: Sequence[Dict[str, Any]], buckets: Sequence[float] = LAG_BUCKETS_H) -> Dict[str, Any]:
    """Fração parseada por faixa de idade e estimativas de p50/p90 (primeira faixa com fração ≥ 0,5/0,9).

    A fração é tornada monótona (máximo acumulado), pois uma partida parseada não "desparseia".
    """
    rows, lo, frac_mono = [], 0.0, 0.0
    p50 = p90 = None
    for hi in buckets:
        sub = [s for s in sample if lo <= s["age_h"] < hi]
        frac = (sum(s["parsed"] for s in sub) / len(sub)) if sub else None
        if frac is not None:
            frac_mono = max(frac_mono, frac)
        rows.append({"age_h": f"{lo:g}-{hi:g}", "n": len(sub), "parsed_frac": None if frac is None else round(frac, 3),
                     "parsed_frac_monotone": round(frac_mono, 3) if sub or frac_mono else None})
        if p50 is None and frac_mono >= 0.5:
            p50 = hi
        if p90 is None and frac_mono >= 0.9:
            p90 = hi
        lo = hi
    return {"buckets": rows, "p50_h_upper": p50, "p90_h_upper": p90, "n": len(sample),
            "detail_lag_hours_suggested": None if p90 is None else int(math.ceil(p90))}


# ------------------------------------------------------------------ 5. constantes

def save_constants(client: Any, constants_dir: str = os.path.join("data", "constants")) -> Dict[str, Any]:
    out = {}
    for name in ("cluster", "region"):
        payload = client.get(f"/constants/{name}")
        if isinstance(payload, (dict, list)) and payload:
            os.makedirs(constants_dir, exist_ok=True)
            path = os.path.join(constants_dir, f"{name}.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=1)
            out[name] = {"path": path, "entries": len(payload)}
        else:
            out[name] = {"error": "sem resposta"}
    return out


# ------------------------------------------------------------------ util

def _f(v: Any) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def _pct(num: Any, den: float) -> Optional[float]:
    return round(100.0 * _f(num) / den, 1) if den else None


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d")


def main(argv: Optional[Sequence[str]] = None, client: Any = None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", default="2024-01-01")
    ap.add_argument("--until", default="2026-12-03")
    ap.add_argument("--coverage-step-days", type=int, default=30)
    ap.add_argument("--lag-sample", type=int, default=80)
    ap.add_argument("--db", default=None, help="SQLite local para comparar volumes (padrão: Config)")
    ap.add_argument("--skip-coverage", action="store_true")
    ap.add_argument("--skip-volume", action="store_true")
    ap.add_argument("--skip-lag", action="store_true")
    ap.add_argument("--report-dir", default=REPORT_DIR)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if client is None:
        from src.opendota.client import OpenDotaClient

        client = OpenDotaClient()
    db_path = args.db
    if db_path is None:
        from src.config import Config

        db_path = Config.SQLITE_PATH
    since, until = _ts(args.since), _ts(args.until)
    os.makedirs(args.report_dir, exist_ok=True)

    result: Dict[str, Any] = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                              "since": args.since, "until": args.until}
    schema = fetch_schema(client)
    with open(os.path.join(args.report_dir, "q0_schema.json"), "w", encoding="utf-8") as f:
        json.dump({"generated_at": result["generated_at"], "columns": schema}, f, indent=1)
    by_table: Dict[str, List[str]] = {}
    for r in schema:
        by_table.setdefault(r["table_name"], []).append(r["column_name"])
    result["schema_columns"] = {t: len(c) for t, c in by_table.items()}
    from src.opendota.detail_ingest import MATCH_FIELDS, PLAYER_FIELDS

    have = {(r["table_name"], r["column_name"]) for r in schema}
    result["detail_fields_available"] = {
        "matches": {a: (("matches", c) in have) for a, c, _, _ in MATCH_FIELDS},
        "player_matches": {a: (("player_matches", c) in have) for a, c, _, _ in PLAYER_FIELDS},
    } if schema else {"error": "esquema vazio: a ingestão vai pedir todas as colunas"}

    if not args.skip_coverage:
        result["coverage"] = coverage(client, since, until, args.coverage_step_days)
    if not args.skip_volume:
        result["volume_explorer"] = volume_by_tier(client, since, until)
        result["volume_local"] = local_volume(db_path)
    if not args.skip_lag:
        sample = parse_lag_sample(client, args.lag_sample)
        result["parse_lag"] = lag_summary(sample)
        result["parse_lag_sample"] = sample
    result["constants"] = save_constants(client)

    path = os.path.join(args.report_dir, "q0_data.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
    _print_summary(result)
    print(f"\nRelatório: {path}")
    return result


def _print_summary(r: Dict[str, Any]) -> None:
    print("\n== Q0a ==")
    print("Colunas no esquema:", r.get("schema_columns"))
    fa = r.get("detail_fields_available") or {}
    for t, fields in fa.items() if isinstance(fa, dict) else []:
        if isinstance(fields, dict):
            missing = [a for a, ok in fields.items() if not ok]
            print(f"  {t}: faltam {missing or 'nenhuma'}")
    for row in r.get("coverage") or []:
        print(f"  {row['from']}..{row['to']}: n={row.get('n')} parse={row.get('parsed_pct')}% "
              f"gold_adv={row.get('gold_adv_pct')}% lane_role={row.get('lane_role_pct')}% gold_t={row.get('gold_t_pct')}%"
              + (f" ERRO {row['error']}" if row.get("error") else ""))
    lag = r.get("parse_lag")
    if lag:
        print(f"Latência de parse (n={lag['n']}): p50 ≤ {lag['p50_h_upper']} h, p90 ≤ {lag['p90_h_upper']} h "
              f"→ detail_lag_hours sugerido = {lag['detail_lag_hours_suggested']}")
        for b in lag["buckets"]:
            print(f"  {b['age_h']} h: n={b['n']} parseadas={b['parsed_frac']}")


if __name__ == "__main__":
    main()
