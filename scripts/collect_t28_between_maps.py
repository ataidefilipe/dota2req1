"""T28 + E11: Coleta históricos de preço (E11 pré-jogo e E13 1 min entre mapa 1 e mapa 2)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.backtest_polymarket_history import (  # noqa: E402
    fetch_price_history,
    fetch_price_history_window,
    price_at,
)
from src.polymarket.client import PolymarketClient  # noqa: E402
from src.polymarket.matcher import normalize_team_name, teams_match  # noqa: E402

CUTOFF_ISO = "2026-07-01T00:00:00Z"


def _orient_flip(outcome_0: str, target_team: str, other_team: str) -> Optional[bool]:
    if not outcome_0:
        return None
    if normalize_team_name(outcome_0) == normalize_team_name(target_team) or (
        teams_match(outcome_0, target_team) and not teams_match(outcome_0, other_team)
    ):
        return False
    if normalize_team_name(outcome_0) == normalize_team_name(other_team) or teams_match(outcome_0, other_team):
        return True
    return None


def collect_map_histories(
    client: PolymarketClient,
    pairs_df: pd.DataFrame,
    out_jsonl: str,
    cutoff_ts: int,
) -> int:
    sub = pairs_df[pd.to_numeric(pairs_df["event_start"], errors="coerce") >= cutoff_ts].copy()
    os.makedirs(os.path.dirname(out_jsonl), exist_ok=True)
    existing: set = set()
    if os.path.exists(out_jsonl):
        with open(out_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        existing.add(str(json.loads(line)["market_id"]))
                    except Exception:
                        pass

    written = 0
    with open(out_jsonl, "a", encoding="utf-8") as f:
        for i, (_, row) in enumerate(sub.iterrows()):
            mid = str(row["market_id"])
            if mid in existing:
                continue
            tok_a = str(row.get("token_a") or "")
            if not tok_a:
                continue
            t0 = int(row["event_start"])
            open_ts = int(row["open_ts"]) if pd.notna(row.get("open_ts")) else t0 - 48 * 3600
            horn_ts = int(row["horn_est"]) if pd.notna(row.get("horn_est")) else (int(row["start_time"]) + 600 if pd.notna(row.get("start_time")) else t0 + 1800)
            a_is_rad = bool(int(row["a_is_radiant"])) if pd.notna(row.get("a_is_radiant")) else True

            hist = fetch_price_history_window(
                client, tok_a,
                start_ts=min(open_ts, t0 - 3600),
                end_ts=horn_ts + 600,
                fine_from_ts=t0 - 3600,
            )
            pts = [[int(h["t"]), round(float(h["p"] if a_is_rad else 1.0 - h["p"]), 5)] for h in hist]
            f.write(json.dumps({"market_id": mid, "history": pts}) + "\n")
            written += 1
            if (i + 1) % 100 == 0:
                f.flush()
                print(f"[T28/E11] históricos de mapa {i + 1}/{len(sub)} (novos={written})", flush=True)
    return written


def collect_between_maps(
    client: PolymarketClient,
    pairs_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    out_csv: str,
    cutoff_ts: int,
) -> pd.DataFrame:
    sub = pairs_df[
        (pd.to_numeric(pairs_df["event_start"], errors="coerce") >= cutoff_ts)
        & (pd.to_numeric(pairs_df["best_of"], errors="coerce") == 3)
    ].copy()

    # Indexa metadados por event_id
    meta_by_ev: Dict[str, List[Dict[str, Any]]] = {}
    for _, r in meta_df.iterrows():
        meta_by_ev.setdefault(str(r["event_id"]), []).append(r.to_dict())

    rows_out: List[Dict[str, Any]] = []
    ev_groups = list(sub.groupby("event_id", sort=False))
    for i, (eid, grp) in enumerate(ev_groups):
        g1 = grp[pd.to_numeric(grp["game_number"], errors="coerce") == 1]
        g2 = grp[pd.to_numeric(grp["game_number"], errors="coerce") == 2]
        if g1.empty or g2.empty:
            continue
        r1, r2 = g1.iloc[0], g2.iloc[0]
        decided1 = r1.get("decided_ts_strict") if pd.notna(r1.get("decided_ts_strict")) else r1.get("decided_ts")
        horn2 = r2.get("horn_est")
        if pd.isna(decided1) or pd.isna(horn2) or pd.isna(r1.get("a_won")):
            continue
        t_start, t_end = int(decided1), int(horn2)
        if t_end <= t_start + 120 or (t_end - t_start) > 6 * 3600:
            continue

        # Orienta ao vencedor do mapa 1 (time A da série em 1-0)
        a_won_1 = bool(int(r1["a_won"]))
        win_team = str(r1["team_a"] if a_won_1 else r1["team_b"])
        lose_team = str(r1["team_b"] if a_won_1 else r1["team_a"])

        ev_mkts = meta_by_ev.get(str(eid), [])
        ser_mkt = next((m for m in ev_mkts if m.get("market_type") == "series_winner" and m.get("token_0")), None)
        m2_mkt = next((m for m in ev_mkts if m.get("market_type") == "map_winner" and m.get("game_number") == 2 and m.get("token_0")), None)
        m3_mkt = next((m for m in ev_mkts if m.get("market_type") == "map_winner" and m.get("game_number") == 3 and m.get("token_0")), None)
        if ser_mkt is None or m2_mkt is None:
            continue

        flip_s = _orient_flip(str(ser_mkt.get("outcome_0") or ""), win_team, lose_team)
        flip_2 = _orient_flip(str(m2_mkt.get("outcome_0") or ""), win_team, lose_team)
        if flip_s is None or flip_2 is None:
            continue

        hist_s = fetch_price_history(client, str(ser_mkt["token_0"]), t_start - 300, t_end + 60, fidelity=1)
        hist_2 = fetch_price_history(client, str(m2_mkt["token_0"]), t_start - 300, t_end + 60, fidelity=1)
        if not hist_s or not hist_2:
            continue

        hist_3: List[Dict[str, float]] = []
        flip_3: Optional[bool] = None
        if m3_mkt is not None:
            flip_3 = _orient_flip(str(m3_mkt.get("outcome_0") or ""), win_team, lose_team)
            if flip_3 is not None:
                hist_3 = fetch_price_history(client, str(m3_mkt["token_0"]), t_start - 300, t_end + 60, fidelity=1)

        for ts in range(t_start, t_end + 1, 60):
            ps = price_at(hist_s, ts)
            p2 = price_at(hist_2, ts)
            if ps is None or p2 is None:
                continue
            ps_o = 1.0 - ps if flip_s else ps
            p2_o = 1.0 - p2 if flip_2 else p2
            p3_o = None
            if hist_3 and flip_3 is not None:
                p3_raw = price_at(hist_3, ts)
                if p3_raw is not None:
                    p3_o = 1.0 - p3_raw if flip_3 else p3_raw
            rows_out.append({
                "event_id": str(eid),
                "event_start": int(r1["event_start"]),
                "ts": ts,
                "s_price": round(float(ps_o), 5),
                "p2": round(float(p2_o), 5),
                "p3": round(float(p3_o), 5) if p3_o is not None else np.nan,
            })

        if (i + 1) % 25 == 0:
            print(f"[T28/E13] eventos BO3 {i + 1}/{len(ev_groups)} | linhas={len(rows_out)}", flush=True)

    df_out = pd.DataFrame(rows_out)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df_out.to_csv(out_csv, index=False)
    return df_out


def main() -> None:
    parser = argparse.ArgumentParser(description="T28: Históricos de preço (E11 e E13 entre mapas)")
    parser.add_argument("--cutoff", default=CUTOFF_ISO)
    parser.add_argument("--pairs", default="reports/market_model_pairs.csv")
    parser.add_argument("--meta", default="data/research/markets_metadata.parquet")
    parser.add_argument("--histories-out", default="data/research/price_histories.jsonl")
    parser.add_argument("--between-out", default="reports/series_between_maps.csv")
    args = parser.parse_args()

    cutoff_ts = int(datetime.fromisoformat(args.cutoff.replace("Z", "+00:00")).astimezone(timezone.utc).timestamp())
    pairs_df = pd.read_csv(args.pairs)
    meta_df = pd.read_parquet(args.meta)
    client = PolymarketClient()

    n_hist = collect_map_histories(client, pairs_df, args.histories_out, cutoff_ts)
    df_bet = collect_between_maps(client, pairs_df, meta_df, args.between_out, cutoff_ts)
    print(f"T28 concluído: novos históricos de mapa={n_hist}, linhas entre mapas={len(df_bet)}")


if __name__ == "__main__":
    main()
