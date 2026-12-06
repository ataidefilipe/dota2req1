"""Roda os experimentos da fase Q (Q1–Q8) e o teste final congelado. Ver ``docs/PLANO_FASE_Q.md``.

Exemplos::

    # teste de fumaça com dados sintéticos (sem banco, sem rede)
    python scripts/run_q_experiments.py --synthetic --exp all

    # desenvolvimento no banco real (tudo antes de 2026-12-03), com a latência de parse medida em Q0a
    python scripts/run_q_experiments.py --exp Q1 Q2 Q3 --detail-lag-hours 6 --cache-dir data/research/q_cache

    # teste final, UMA vez, depois de 2027-02-28, com a configuração escolhida no desenvolvimento
    python scripts/run_q_experiments.py --final --config reports/q/final_config.json --detail-lag-hours 6

``final_config.json``: ``{"baseline": "baseline", "candidate": "Q3:player_mix20_roster"}`` ou, para combinar
opções de experimentos diferentes, ``{"candidate": {"name": "combo", "builder": {"horn_options": {...}},
"model": {"features": "all"}}}``. Saídas em ``reports/q/`` (``<exp>_dev.json``, ``final_q_final.json``,
``RESUMO_q.md``).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.features.draft_extras import load_patch_dates  # noqa: E402
from src.model.q_experiments import (  # noqa: E402
    DEFAULT_DETAIL_LAG_HOURS, FINAL_LOCK, Q_DEV_END, Q_EXPERIMENTS, REPORT_DIR, TOP_N, drop_from,
    make_cache, run_q_experiment, run_q_final, save_q_result, write_q_summary,
)

logger = logging.getLogger("q_experiments")

SYNTHETIC_START = int(datetime(2025, 9, 1, tzinfo=timezone.utc).timestamp())


def load_matches(args: argparse.Namespace) -> List[Dict[str, Any]]:
    if args.synthetic:
        from src.evaluation.synthetic import generate_pro_scene

        return generate_pro_scene(n_days=args.synthetic_days, matches_per_day=args.synthetic_per_day, seed=args.seed,
                                  start_ts=SYNTHETIC_START, with_details=True)
    from src.features.pro_dataset import load_pro_matches

    return load_pro_matches(args.db, with_details=True)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", nargs="+", default=["Q1"], help=f"experimentos ({', '.join(Q_EXPERIMENTS)}) ou 'all'")
    ap.add_argument("--only", nargs="+", default=None, help="roda só estas variantes")
    ap.add_argument("--final", action="store_true", help="teste final congelado (uma vez)")
    ap.add_argument("--config", default=None, help="JSON com baseline/candidate para --final")
    ap.add_argument("--force-final", action="store_true", help="ignora a trava do teste final (registre o motivo)")
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="roda o final antes de a janela fechar (só para teste; não vale para o protocolo)")
    ap.add_argument("--detail-lag-hours", type=float, default=DEFAULT_DETAIL_LAG_HOURS,
                    help="latência de parse pré-registrada (p90 de Q0a)")
    ap.add_argument("--top-n", type=int, default=TOP_N, help="tamanho do top para o corte tier 1 × tier 1")
    ap.add_argument("--synthetic", action="store_true", help="dados sintéticos (teste de fumaça)")
    ap.add_argument("--synthetic-days", type=int, default=360)
    ap.add_argument("--synthetic-per-day", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--db", default=None, help="caminho do SQLite (padrão: Config)")
    ap.add_argument("--min-train", type=int, default=500)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--cache-dir", default=None, help="cache em disco das features (não versionar)")
    ap.add_argument("--report-dir", default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    report_dir = args.report_dir or (os.path.join(REPORT_DIR, "synthetic") if args.synthetic else REPORT_DIR)
    matches = load_matches(args)
    patch_dates = {} if args.synthetic else load_patch_dates()
    common = dict(min_train=args.min_train, patch_dates=patch_dates, n_boot=args.n_boot, top_n=args.top_n)
    out: Dict[str, Any] = {}

    if args.final:
        if not args.config:
            ap.error("--final exige --config")
        with open(args.config, "r", encoding="utf-8") as f:
            config = json.load(f)
        lock = os.path.join(report_dir, os.path.basename(FINAL_LOCK))
        res = run_q_final(config, matches, args.detail_lag_hours, lock_path=lock, force=args.force_final,
                          allow_incomplete=args.allow_incomplete, cache_dir=args.cache_dir, **common)
        out["FINAL_Q"] = save_q_result(res, report_dir, suffix="final")
    else:
        names = list(Q_EXPERIMENTS) if args.exp == ["all"] else args.exp
        unknown = [n for n in names if n not in Q_EXPERIMENTS]
        if unknown:
            ap.error(f"experimentos desconhecidos: {unknown}")
        dev = drop_from(matches, Q_DEV_END)
        logger.info(f"{len(dev)} partidas no desenvolvimento (antes de 2026-12-03); teste final fora")
        cache = make_cache(dev, args.cache_dir)
        for name in names:
            res = run_q_experiment(name, dev, detail_lag_hours=args.detail_lag_hours, cache=cache, only=args.only,
                                   **common)
            out[name] = save_q_result(res, report_dir)
    out["summary"] = write_q_summary(report_dir)
    for k, v in out.items():
        logger.info(f"{k}: {v}")
    return out


if __name__ == "__main__":
    main()
