"""Roda os experimentos da fase P (D1–D9) e o teste final congelado. Ver ``docs/PLANO_PREDICAO_DRAFT.md``.

Exemplos::

    # teste de fumaça com dados sintéticos (sem banco, sem rede)
    python scripts/run_draft_experiments.py --synthetic --exp D1 D2

    # desenvolvimento no banco real (dobras até 2026-08), todos os experimentos
    python scripts/run_draft_experiments.py --exp all --cache-dir data/research/draft_cache

    # teste final, UMA vez, com a configuração escolhida no desenvolvimento
    python scripts/run_draft_experiments.py --final --config reports/draft/final_config.json

``final_config.json``: ``{"baseline": "baseline", "candidate": "D2:hl180"}`` ou, para combinar opções,
``{"candidate": {"name": "combo", "builder": {"draft_options": {...}}, "model": {...}}}``.
Saídas: ``reports/draft/<exp>_dev.json``, ``reports/draft/final_final.json`` e ``reports/draft/RESUMO_draft.md``.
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
from src.features.pub_stats import DEFAULT_PUBS_DIR, PubHeroStats  # noqa: E402
from src.model.draft_eval import drop_holdout  # noqa: E402
from src.model.draft_experiments import (  # noqa: E402
    EXPERIMENTS, FINAL_LOCK, REPORT_DIR, FeatureCache, run_experiment, run_final, save_result, write_summary,
)

logger = logging.getLogger("draft_experiments")

SYNTHETIC_START = int(datetime(2025, 9, 1, tzinfo=timezone.utc).timestamp())


def load_matches(args: argparse.Namespace) -> List[Dict[str, Any]]:
    if args.synthetic:
        from src.evaluation.synthetic import generate_pro_scene

        matches = generate_pro_scene(n_days=args.synthetic_days, matches_per_day=args.synthetic_per_day,
                                     seed=args.seed, start_ts=SYNTHETIC_START)
    else:
        from src.features.pro_dataset import load_pro_matches

        matches = load_pro_matches(args.db)
    matches = drop_holdout(matches)
    logger.info(f"{len(matches)} partidas carregadas (holdout de mercado removido)")
    return matches


def load_pubs(pubs_dir: str) -> Optional[PubHeroStats]:
    if not os.path.isdir(pubs_dir) or not any(f.endswith(".jsonl") for f in os.listdir(pubs_dir)):
        logger.warning(f"Sem pubs de rank alto em {pubs_dir}: variantes que precisam delas serão puladas.")
        return None
    stats = PubHeroStats.from_dir(pubs_dir)
    return stats if len(stats) else None


def polymarket_mask(matches, pairs_csv: Optional[str]):
    if not pairs_csv or not os.path.exists(pairs_csv):
        return None
    from src.model.walk_forward import eval_mask_from_pairs

    return eval_mask_from_pairs(matches, pairs_csv=pairs_csv, mode="both")


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", nargs="+", default=["D1"], help=f"experimentos ({', '.join(EXPERIMENTS)}) ou 'all'")
    ap.add_argument("--only", nargs="+", default=None, help="roda só estas variantes")
    ap.add_argument("--final", action="store_true", help="teste final congelado (uma vez)")
    ap.add_argument("--config", default=None, help="JSON com baseline/candidate para --final")
    ap.add_argument("--force-final", action="store_true", help="ignora a trava do teste final (registre o motivo)")
    ap.add_argument("--synthetic", action="store_true", help="dados sintéticos (teste de fumaça)")
    ap.add_argument("--synthetic-days", type=int, default=420)
    ap.add_argument("--synthetic-per-day", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--db", default=None, help="caminho do SQLite (padrão: Config)")
    ap.add_argument("--min-train", type=int, default=500)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--pubs-dir", default=DEFAULT_PUBS_DIR)
    ap.add_argument("--polymarket-pairs", default=os.path.join("reports", "market_model_pairs.csv"))
    ap.add_argument("--cache-dir", default=None, help="cache em disco das features (não versionar)")
    ap.add_argument("--report-dir", default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    report_dir = args.report_dir or (os.path.join(REPORT_DIR, "synthetic") if args.synthetic else REPORT_DIR)
    matches = load_matches(args)
    patch_dates = {} if args.synthetic else load_patch_dates()
    pubs = None if args.synthetic else load_pubs(args.pubs_dir)
    poly = None if args.synthetic else polymarket_mask(matches, args.polymarket_pairs)
    cache = FeatureCache(matches, pubs, cache_dir=args.cache_dir)
    common = dict(min_train=args.min_train, pub_stats=pubs, patch_dates=patch_dates, polymarket_mask=poly,
                  n_boot=args.n_boot, cache=cache)
    out: Dict[str, Any] = {}

    if args.final:
        if not args.config:
            ap.error("--final exige --config")
        with open(args.config, "r", encoding="utf-8") as f:
            config = json.load(f)
        lock = os.path.join(report_dir, os.path.basename(FINAL_LOCK))
        res = run_final(config, matches, lock_path=lock, force=args.force_final, **common)
        out["FINAL"] = save_result(res, report_dir, suffix="final")
    else:
        names = list(EXPERIMENTS) if args.exp == ["all"] else args.exp
        unknown = [n for n in names if n not in EXPERIMENTS]
        if unknown:
            ap.error(f"experimentos desconhecidos: {unknown}")
        for name in names:
            res = run_experiment(name, matches, phase="dev", only=args.only, **common)
            out[name] = save_result(res, report_dir)
    out["summary"] = write_summary(report_dir)
    for k, v in out.items():
        logger.info(f"{k}: {v}")
    return out


if __name__ == "__main__":
    main()
