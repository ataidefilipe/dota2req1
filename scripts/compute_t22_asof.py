"""T22: Adiciona previsões as-of (p_model_asof_{open,h24,h6}) ao market_model_pairs.csv."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.features.pro_dataset import load_pro_matches  # noqa: E402
from src.research.asof import compute_asof_predictions  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="T22: Previsões as-of sem vazamento para market_model_pairs.csv")
    parser.add_argument("--pairs", default="reports/market_model_pairs.csv")
    parser.add_argument("--meta", default="data/research/markets_metadata.parquet")
    parser.add_argument("--db", default=None)
    parser.add_argument("--min-train", type=int, default=500)
    args = parser.parse_args()

    pairs = pd.read_csv(args.pairs)
    open_map: Dict[str, int] = {}
    if args.meta and os.path.exists(args.meta):
        meta = pd.read_parquet(args.meta, columns=["market_id", "created_at", "accepting_orders_ts"])
        for _, r in meta.iterrows():
            ts = r.get("accepting_orders_ts") if pd.notna(r.get("accepting_orders_ts")) else r.get("created_at")
            if pd.notna(ts):
                open_map[str(r["market_id"])] = int(ts)

    pairs["open_ts"] = pairs["market_id"].astype(str).map(open_map)
    # Fallback se metadata não existir ou faltar: event_start - 48h
    fallback_open = pd.to_numeric(pairs["event_start"], errors="coerce") - 48 * 3600
    pairs["open_ts"] = pd.to_numeric(pairs["open_ts"], errors="coerce").fillna(fallback_open)

    queries: List[Dict[str, Any]] = []
    for _, row in pairs.iterrows():
        mid = row.get("match_id")
        t0 = row.get("event_start") if pd.notna(row.get("event_start")) else row.get("start_time")
        if pd.isna(mid) or pd.isna(t0):
            continue
        mid_i = int(mid)
        t0_i = int(t0)
        open_i = int(row["open_ts"]) if pd.notna(row["open_ts"]) else t0_i - 48 * 3600
        queries.append({"match_id": mid_i, "horizon": "open", "t_entry": min(open_i, t0_i)})
        queries.append({"match_id": mid_i, "horizon": "h24", "t_entry": t0_i - 24 * 3600})
        queries.append({"match_id": mid_i, "horizon": "h6", "t_entry": t0_i - 6 * 3600})

    matches = load_pro_matches(db_path=args.db)
    preds = compute_asof_predictions(matches, queries, min_train=args.min_train)

    for h in ("open", "h24", "h6"):
        col = f"p_model_asof_{h}"
        pairs[col] = [
            preds.get((int(m), h), np.nan) if pd.notna(m) else np.nan
            for m in pairs["match_id"]
        ]

    pairs.to_csv(args.pairs, index=False)
    g1 = pairs[pd.to_numeric(pairs["game_number"], errors="coerce") == 1]
    cov = {f"p_model_asof_{h}": round(float(g1[f"p_model_asof_{h}"].notna().mean()), 4) for h in ("open", "h24", "h6")}
    print(f"T22 concluído em {args.pairs}: G1 n={len(g1)}, cobertura={cov}")


if __name__ == "__main__":
    main()
