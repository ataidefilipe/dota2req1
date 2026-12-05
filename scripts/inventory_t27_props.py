"""T27: Inventário descritivo de mercados props (E12, etapa A) — sem olhar resultados."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import os
import re
from typing import Any, Dict, List

import numpy as np
import pandas as pd

PROP_CATEGORIES = (
    ("first_blood", ("first blood", "first-blood")),
    ("roshan", ("roshan", "aegis")),
    ("kills_ou", ("total kills", "kill", "kills")),
    ("duration_ou", ("duration", "minutes", "mins")),
    ("towers", ("tower", "towers", "barracks")),
    ("handicap", ("handicap",)),
    ("other_ou", ("over/under", "o/u", "total")),
)
_LINE_RE = re.compile(r"(\d+(?:\.\d+)?)")
_MAP_RE = re.compile(r"\b(?:game|map)\s+(\d+)\b", re.IGNORECASE)


def _classify_prop(question: str, slug: str) -> str:
    txt = f"{question} {slug}".lower()
    for name, kws in PROP_CATEGORIES:
        if any(kw in txt for kw in kws):
            return name
    return "other_prop"


def _extract_line(question: str) -> str:
    m = _LINE_RE.search(question or "")
    return m.group(1) if m else ""


def _extract_map(question: str, slug: str) -> str:
    m = _MAP_RE.search(f"{question} {slug}")
    return f"G{m.group(1)}" if m else "series"


def build_props_inventory(
    meta_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    pairs_df: pd.DataFrame,
) -> Dict[str, Any]:
    props = meta_df[meta_df["market_type"] == "other"].copy()
    if props.empty:
        return {"n_props": 0, "gate_passed": False, "by_type": {}, "by_type_month": []}

    props["market_id"] = props["market_id"].astype(str)
    props["prop_type"] = [
        _classify_prop(str(q), str(s)) for q, s in zip(props["question"], props["slug"])
    ]
    props["line"] = [_extract_line(str(q)) for q in props["question"]]
    props["map_scope"] = [_extract_map(str(q), str(s)) for q, s in zip(props["question"], props["slug"])]
    props["month"] = pd.to_datetime(props["event_start"], unit="s", utc=True).dt.strftime("%Y-%m")

    # Horn estimado por (event_id, game_number) a partir de pairs_df
    horn_by_ev_game: Dict[tuple, float] = {}
    horn_by_ev_g1: Dict[str, float] = {}
    if pairs_df is not None and not pairs_df.empty:
        for _, r in pairs_df.iterrows():
            h = r.get("horn_est")
            if pd.isna(h):
                h = r.get("start_time")
            if pd.isna(h):
                continue
            eid = str(r.get("event_id") or "")
            gn = r.get("game_number")
            if pd.notna(gn):
                horn_by_ev_game[(eid, int(gn))] = float(h)
                if int(gn) == 1:
                    horn_by_ev_g1[eid] = float(h)

    # Contagem de trades totais e pré-horn por market_id
    trades_total: Dict[str, int] = defaultdict(int)
    trades_pre_horn: Dict[str, int] = defaultdict(int)
    if trades_df is not None and not trades_df.empty:
        t_sub = trades_df[trades_df["market_id"].astype(str).isin(set(props["market_id"]))].copy()
        prop_cutoff: Dict[str, float] = {}
        for _, pr in props.iterrows():
            eid = str(pr["event_id"])
            ms = str(pr["map_scope"])
            gn = int(ms[1:]) if ms.startswith("G") and ms[1:].isdigit() else None
            cutoff = horn_by_ev_game.get((eid, gn)) if gn is not None else horn_by_ev_g1.get(eid)
            if cutoff is None and pd.notna(pr["event_start"]):
                cutoff = float(pr["event_start"])
            if cutoff is not None:
                prop_cutoff[str(pr["market_id"])] = cutoff

        for mid, grp in t_sub.groupby("market_id", sort=False):
            mids = str(mid)
            trades_total[mids] = int(len(grp))
            c = prop_cutoff.get(mids)
            if c is not None:
                trades_pre_horn[mids] = int((pd.to_numeric(grp["ts"], errors="coerce") < c).sum())
            else:
                trades_pre_horn[mids] = int(len(grp))

    props["n_trades"] = props["market_id"].map(trades_total).fillna(0).astype(int)
    props["n_trades_pre_horn"] = props["market_id"].map(trades_pre_horn).fillna(0).astype(int)
    props["has_trades"] = props["n_trades"] > 0

    n_months = max(1, int(props["month"].nunique()))
    by_type: Dict[str, Any] = {}
    qualifying_types: List[str] = []

    for ptype, grp in props.groupby("prop_type"):
        n_mkt = int(len(grp))
        mkts_per_month = n_mkt / n_months
        share_with_hist = float(grp["has_trades"].mean())
        med_pre_horn = float(grp["n_trades_pre_horn"].median())
        passed = bool(mkts_per_month >= 30.0 and share_with_hist >= 0.80 and med_pre_horn >= 10.0)
        if passed:
            qualifying_types.append(str(ptype))
        by_type[str(ptype)] = {
            "n_markets": n_mkt,
            "markets_per_month": round(mkts_per_month, 2),
            "share_with_trades": round(share_with_hist, 4),
            "median_trades_total": float(grp["n_trades"].median()),
            "median_trades_pre_horn": med_pre_horn,
            "median_volume_usd": round(float(grp["volume_usd"].median()), 2),
            "total_volume_usd": round(float(grp["volume_usd"].sum()), 2),
            "median_liquidity_usd": round(float(grp["liquidity_usd"].median()), 2),
            "gate_passed": passed,
        }

    by_type_month: List[Dict[str, Any]] = []
    for (ptype, mo), grp in props.groupby(["prop_type", "month"]):
        by_type_month.append({
            "prop_type": str(ptype),
            "month": str(mo),
            "n_markets": int(len(grp)),
            "share_with_trades": round(float(grp["has_trades"].mean()), 4),
            "median_trades_pre_horn": float(grp["n_trades_pre_horn"].median()),
            "total_volume_usd": round(float(grp["volume_usd"].sum()), 2),
        })

    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_props": int(len(props)),
        "n_months": n_months,
        "gate_criteria": {"min_markets_per_month": 30, "min_hist_share": 0.80, "min_median_pre_horn_trades": 10},
        "qualifying_types": qualifying_types,
        "gate_passed": bool(len(qualifying_types) > 0),
        "by_type": dict(sorted(by_type.items(), key=lambda kv: -kv[1]["n_markets"])),
        "by_type_month": sorted(by_type_month, key=lambda r: (r["prop_type"], r["month"])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="T27: Inventário descritivo de props (E12, etapa A)")
    parser.add_argument("--meta", default="data/research/markets_metadata.parquet")
    parser.add_argument("--trades", default="data/research/trades/trades.parquet")
    parser.add_argument("--pairs", default="reports/market_model_pairs.csv")
    parser.add_argument("--out", default="reports/research/props_inventory.json")
    args = parser.parse_args()

    meta_df = pd.read_parquet(args.meta)
    trades_df = pd.read_parquet(args.trades) if os.path.exists(args.trades) else pd.DataFrame()
    pairs_df = pd.read_csv(args.pairs) if os.path.exists(args.pairs) else pd.DataFrame()

    inv = build_props_inventory(meta_df, trades_df, pairs_df)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(inv, f, indent=2, ensure_ascii=False)
    print(f"T27 salvo em {args.out}: n_props={inv['n_props']}, gate_passed={inv['gate_passed']}, tipos={inv['qualifying_types']}")


if __name__ == "__main__":
    main()
