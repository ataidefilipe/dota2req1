"""P4: coleta pubs de rank alto (só agregados por herói, sem contas) para o prior da meta (D3) e o tempo (D6).

Fontes (OpenDota, respeitando o limite de taxa do ``OpenDotaClient``):

* ``explorer`` (padrão, tem histórico): tabela ``public_matches`` por janelas de tempo. Tenta primeiro as
  colunas ``radiant_team``/``dire_team`` e, se não existirem, junta com ``public_player_matches``;
* ``public_api``: ``/publicMatches?min_rank=80`` paginando com ``less_than_match_id`` (só partidas recentes).

Saída: ``data/research/pubs/pubs_<fonte>_<de>_<até>.jsonl`` (não versionado) e
``reports/draft/pubs_coverage.json``. Só ficam ids de partida e de herói, resultado, duração, modo e rank
médio — nenhum ``account_id``.

Uso::

    python scripts/collect_pubs_high_rank.py --source explorer --since 2025-06-01 --until 2026-12-03
    python scripts/collect_pubs_high_rank.py --source public_api --max-requests 300
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import sys
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.features.draft_extras import load_patch_dates  # noqa: E402
from src.features.pub_stats import DEFAULT_PUBS_DIR, coverage_report, load_pub_rows, normalize_pub_row  # noqa: E402

logger = logging.getLogger("collect_pubs")

DAY = 86400
RANKED_MODES = (22, 2, 3)  # All Pick ranqueado, Captains Mode, Random Draft
MIN_DURATION_S = 900
COVERAGE_PATH = os.path.join("reports", "draft", "pubs_coverage.json")

EXPLORER_SQL_TEAMS = """
SELECT match_id, start_time, duration, radiant_win, avg_rank_tier, game_mode, lobby_type, radiant_team, dire_team
FROM public_matches
WHERE start_time >= {start} AND start_time < {end}
  AND avg_rank_tier >= {min_rank} AND duration >= {min_duration}
  AND game_mode IN ({modes})
ORDER BY match_id
LIMIT {limit}
"""

EXPLORER_SQL_JOIN = """
SELECT pm.match_id, pm.start_time, pm.duration, pm.radiant_win, pm.avg_rank_tier, pm.game_mode, pm.lobby_type,
       string_agg(ppm.hero_id::text, ',' ORDER BY ppm.player_slot) FILTER (WHERE ppm.player_slot < 128) AS radiant_team,
       string_agg(ppm.hero_id::text, ',' ORDER BY ppm.player_slot) FILTER (WHERE ppm.player_slot >= 128) AS dire_team
FROM public_matches pm
JOIN public_player_matches ppm ON ppm.match_id = pm.match_id
WHERE pm.start_time >= {start} AND pm.start_time < {end}
  AND pm.avg_rank_tier >= {min_rank} AND pm.duration >= {min_duration}
  AND pm.game_mode IN ({modes})
GROUP BY pm.match_id, pm.start_time, pm.duration, pm.radiant_win, pm.avg_rank_tier, pm.game_mode, pm.lobby_type
ORDER BY pm.match_id
LIMIT {limit}
"""


class RequestBudget:
    def __init__(self, max_requests: int):
        self.max_requests = int(max_requests)
        self.used = 0

    def take(self) -> bool:
        if self.used >= self.max_requests:
            return False
        self.used += 1
        return True


def _explorer_rows(payload: Any) -> Optional[List[Dict[str, Any]]]:
    """Linhas do Explorer; None quando a consulta falhou (erro de SQL, coluna inexistente, rede)."""
    if not isinstance(payload, dict) or payload.get("err"):
        return None
    rows = payload.get("rows")
    return rows if isinstance(rows, list) else None


def _keep(row: Optional[Dict[str, Any]], min_rank: int, modes: Sequence[int], min_duration: int) -> bool:
    if row is None:
        return False
    if (row.get("avg_rank_tier") or 0) < min_rank or row["duration"] < min_duration:
        return False
    return row.get("game_mode") is None or row["game_mode"] in modes


def collect_explorer(client: Any, since: int, until: int, budget: RequestBudget, patch_dates: Dict[int, float],
                     min_rank: int = 80, modes: Sequence[int] = RANKED_MODES, window_days: float = 1.0,
                     limit: int = 20000, min_duration: int = MIN_DURATION_S) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    sql_variants = [EXPLORER_SQL_TEAMS, EXPLORER_SQL_JOIN]
    cursor = int(since)
    step = int(window_days * DAY)
    while cursor < until:
        end = min(cursor + step, int(until))
        fmt = dict(start=cursor, end=end, min_rank=int(min_rank), min_duration=int(min_duration),
                   modes=",".join(str(int(m)) for m in modes), limit=int(limit))
        rows = None
        for i, sql in enumerate(list(sql_variants)):
            if not budget.take():
                logger.warning(f"[explorer] limite de requisições atingido ({budget.max_requests}); parando.")
                return out
            rows = _explorer_rows(client.get("/explorer", {"sql": sql.format(**fmt)}))
            if rows is not None:
                if i > 0:  # a variante que funcionou passa a ser a primeira nas próximas janelas
                    sql_variants = [sql] + [s for s in sql_variants if s is not sql]
                break
        if rows is None:
            logger.warning(f"[explorer] janela {cursor}-{end} falhou nas duas variantes de SQL; pulando.")
        else:
            if len(rows) >= limit:
                logger.warning(f"[explorer] janela {cursor}-{end} atingiu o LIMIT {limit}: use --window-days menor.")
            kept = [r for r in (normalize_pub_row(x, patch_dates, "explorer") for x in rows)
                    if _keep(r, min_rank, modes, min_duration)]
            out.extend(kept)
            logger.info(f"[explorer] {datetime.fromtimestamp(cursor, timezone.utc):%Y-%m-%d}: "
                        f"{len(rows)} linhas, {len(kept)} válidas (total {len(out)})")
        cursor = end
    return out


def collect_public_api(client: Any, budget: RequestBudget, patch_dates: Dict[int, float], min_rank: int = 80,
                       since: Optional[int] = None, modes: Sequence[int] = RANKED_MODES,
                       min_duration: int = MIN_DURATION_S, less_than_match_id: Optional[int] = None) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    cursor = less_than_match_id
    while budget.take():
        params: Dict[str, Any] = {"min_rank": int(min_rank)}
        if cursor:
            params["less_than_match_id"] = int(cursor)
        page = client.get("/publicMatches", params)
        if not isinstance(page, list) or not page:
            break
        kept = [r for r in (normalize_pub_row(x, patch_dates, "public_api") for x in page)
                if _keep(r, min_rank, modes, min_duration)]
        out.extend(kept)
        ids = [int(x["match_id"]) for x in page if x.get("match_id")]
        oldest_ts = min((int(x.get("start_time") or 0) for x in page), default=0)
        if not ids:
            break
        cursor = min(ids)
        logger.info(f"[public_api] página com {len(page)} linhas, {len(kept)} válidas (total {len(out)})")
        if since is not None and oldest_ts < since:
            break
    return out


def existing_match_ids(directory: str) -> set:
    return {r["match_id"] for r in load_pub_rows(directory, patch_dates={}, min_rank=0, min_duration=0)}


def write_rows(rows: Iterable[Dict[str, Any]], directory: str, name: str, skip_ids: set) -> int:
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, name)
    n = 0
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            if r["match_id"] in skip_ids:
                continue
            assert not any("account" in k for k in r), "linha de pub não pode ter campo de conta"
            skip_ids.add(r["match_id"])
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
            n += 1
    return n


def write_coverage(directory: str, path: str = COVERAGE_PATH, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    rows = load_pub_rows(directory, min_rank=0, min_duration=0)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pubs_dir": directory,
        "total_matches": len(rows),
        "by_patch": coverage_report(rows),
    }
    if extra:
        report.update(extra)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report


def _parse_date(value: str) -> int:
    return int(datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())


def main(argv: Optional[Sequence[str]] = None, client_factory: Optional[Callable[[], Any]] = None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=("explorer", "public_api"), default="explorer")
    ap.add_argument("--since", default="2025-06-01", help="AAAA-MM-DD (UTC)")
    ap.add_argument("--until", default=None, help="AAAA-MM-DD (UTC, exclusivo); padrão = hoje")
    ap.add_argument("--min-rank", type=int, default=80, help="avg_rank_tier mínimo (80 = Immortal)")
    ap.add_argument("--window-days", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=20000, help="LIMIT por janela do Explorer")
    ap.add_argument("--max-requests", type=int, default=1500, help="teto de chamadas nesta execução")
    ap.add_argument("--out-dir", default=DEFAULT_PUBS_DIR)
    ap.add_argument("--coverage", default=COVERAGE_PATH)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if client_factory is None:
        from src.opendota.client import OpenDotaClient

        client_factory = OpenDotaClient
    client = client_factory()
    since = _parse_date(args.since)
    until = _parse_date(args.until) if args.until else int(datetime.now(timezone.utc).timestamp())
    budget = RequestBudget(args.max_requests)
    patch_dates = load_patch_dates()

    if args.source == "explorer":
        rows = collect_explorer(client, since, until, budget, patch_dates, min_rank=args.min_rank,
                                window_days=args.window_days, limit=args.limit)
        name = f"pubs_explorer_{args.since}_{datetime.fromtimestamp(until, timezone.utc):%Y-%m-%d}.jsonl"
    else:
        rows = collect_public_api(client, budget, patch_dates, min_rank=args.min_rank, since=since)
        name = f"pubs_public_api_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}.jsonl"

    written = write_rows(rows, args.out_dir, name, existing_match_ids(args.out_dir))
    report = write_coverage(args.out_dir, args.coverage, extra={
        "last_run": {"source": args.source, "since": args.since, "until": until, "min_rank": args.min_rank,
                     "requests": budget.used, "collected": len(rows), "written_new": written},
    })
    logger.info(f"[pubs] {written} partidas novas gravadas; total {report['total_matches']} em {args.out_dir}")
    return report


if __name__ == "__main__":
    main()
