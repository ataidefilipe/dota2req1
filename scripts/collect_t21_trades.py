"""T21: Coletor de metadados e trades históricos públicos (Data API v2) de Dota 2 desde 2026-07-01."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.polymarket.client import (  # noqa: E402
    DOTA2_TAG_ID,
    PolymarketClient,
    _parse_json_list,
    _parse_market_type_and_game,
)

DATA_API_TRADES = "https://data-api.polymarket.com/v2/trades"
CUTOFF_ISO = "2026-07-01T00:00:00Z"


def _parse_iso_ts(ts: Optional[str]) -> Optional[int]:
    if not ts:
        return None
    try:
        return int(datetime.fromisoformat(str(ts).replace("Z", "+00:00")).astimezone(timezone.utc).timestamp())
    except ValueError:
        return None


def _fetch_events_since(client: PolymarketClient, cutoff_ts: int, max_pages: int = 120) -> List[Dict[str, Any]]:
    seen: Dict[str, Dict[str, Any]] = {}
    cursor: Optional[str] = None
    for _ in range(max_pages):
        params: Dict[str, Any] = {"tag_id": DOTA2_TAG_ID, "closed": "true", "limit": 100}
        if cursor:
            params["after_cursor"] = cursor
        resp = client.session.get(f"{client.gamma_url}/events/keyset", params=params, timeout=client.timeout)
        resp.raise_for_status()
        payload = resp.json() or {}
        batch = payload.get("events") or []
        for ev in batch:
            seen[str(ev.get("id"))] = ev
        cursor = payload.get("next_cursor")
        if not cursor or not batch:
            break

    for page in range(10):
        resp = client.session.get(
            f"{client.gamma_url}/events",
            params={"tag_id": DOTA2_TAG_ID, "closed": "false", "limit": 100, "offset": page * 100},
            timeout=client.timeout,
        )
        resp.raise_for_status()
        batch = resp.json() or []
        for ev in batch:
            seen[str(ev.get("id"))] = ev
        if len(batch) < 100:
            break

    out = []
    for ev in seen.values():
        ts = _parse_iso_ts(ev.get("startTime") or ev.get("startDate") or ev.get("createdAt"))
        if ts is not None and ts >= cutoff_ts:
            out.append(ev)
    out.sort(key=lambda e: str(e.get("startTime") or e.get("startDate") or ""))
    return out


def _build_markets_table(events: List[Dict[str, Any]]) -> Tuple[pd.DataFrame, Dict[str, Tuple[str, int]], Dict[str, str]]:
    rows: List[Dict[str, Any]] = []
    tok_map: Dict[str, Tuple[str, int]] = {}
    cond_map: Dict[str, str] = {}

    for ev in events:
        eid = str(ev.get("id") or "")
        etitle = str(ev.get("title") or "")
        eslug = str(ev.get("slug") or "")
        estart_iso = ev.get("startTime") or ev.get("startDate")
        estart_ts = _parse_iso_ts(estart_iso)

        for m in ev.get("markets") or []:
            mid = str(m.get("id") or "")
            q = str(m.get("question") or "")
            slug = str(m.get("slug") or "")
            mtype, gnum = _parse_market_type_and_game(q, slug)
            outcomes = [str(x) for x in _parse_json_list(m.get("outcomes"))]
            tokens = [str(x) for x in _parse_json_list(m.get("clobTokenIds"))]
            cond_id = str(m.get("conditionId") or "").lower()
            if cond_id:
                cond_map[cond_id] = mid
            for idx, tid in enumerate(tokens):
                tok_map[str(tid)] = (mid, idx)

            fee_sched = m.get("feeSchedule") or {}
            if isinstance(fee_sched, str):
                try:
                    fee_sched = json.loads(fee_sched)
                except Exception:
                    fee_sched = {}
            if not isinstance(fee_sched, dict):
                fee_sched = {}
            clob_rewards = m.get("clobRewards")

            rows.append({
                "market_id": mid,
                "event_id": eid,
                "event_title": etitle,
                "event_slug": eslug,
                "event_start": estart_ts,
                "condition_id": cond_id,
                "question": q,
                "slug": slug,
                "market_type": mtype,
                "game_number": gnum,
                "created_at": _parse_iso_ts(m.get("createdAt")),
                "accepting_orders": bool(m.get("acceptingOrders")),
                "accepting_orders_ts": _parse_iso_ts(m.get("acceptingOrdersTimestamp")),
                "closed_time": _parse_iso_ts(m.get("closedTime")),
                "end_date": _parse_iso_ts(m.get("endDate")),
                "volume_usd": float(m.get("volumeNum") or m.get("volume") or 0.0),
                "liquidity_usd": float(m.get("liquidityNum") or m.get("liquidity") or 0.0),
                "fee_rate": float(fee_sched.get("rate", 0.05)),
                "taker_only": bool(fee_sched.get("takerOnly", True)),
                "rebate_rate": float(fee_sched.get("rebateRate", 0.0)),
                "clob_rewards_count": len(clob_rewards) if isinstance(clob_rewards, list) else 0,
                "outcome_0": outcomes[0] if len(outcomes) > 0 else None,
                "outcome_1": outcomes[1] if len(outcomes) > 1 else None,
                "token_0": tokens[0] if len(tokens) > 0 else None,
                "token_1": tokens[1] if len(tokens) > 1 else None,
            })

    return pd.DataFrame(rows), tok_map, cond_map


def _get_with_backoff(session: requests.Session, params: Dict[str, Any], timeout: int = 25) -> Dict[str, Any]:
    for attempt in range(6):
        try:
            resp = session.get(DATA_API_TRADES, params=params, timeout=timeout)
            if resp.status_code in (429, 503):
                wait = float(resp.headers.get("Retry-After") or (2.0 * (attempt + 1)))
                time.sleep(min(wait, 20.0))
                continue
            resp.raise_for_status()
            return resp.json() or {}
        except requests.RequestException:
            if attempt == 5:
                return {"data": [], "pagination": {"has_more": False, "next_cursor": None}}
            time.sleep(1.5 * (attempt + 1))
    return {"data": [], "pagination": {"has_more": False, "next_cursor": None}}


def _fetch_trades_for_events(
    session: requests.Session,
    event_ids: List[str],
    tok_map: Dict[str, Tuple[str, int]],
    cond_map: Dict[str, str],
    mkt_to_event: Dict[str, str],
    mkt_to_type: Dict[str, str],
    pairs_orient: Dict[str, Tuple[str, int]],
    batch_size: int = 20,
    max_pages_per_batch: int = 200,
) -> List[Dict[str, Any]]:
    trades_out: List[Dict[str, Any]] = []
    for i in range(0, len(event_ids), batch_size):
        batch = event_ids[i:i + batch_size]
        eid_str = ",".join(batch)
        cursor: Optional[str] = None
        for _ in range(max_pages_per_batch):
            params: Dict[str, Any] = {"event_id": eid_str, "taker_only": "true", "limit": 1000}
            if cursor:
                params["cursor"] = cursor
            payload = _get_with_backoff(session, params)
            rows = payload.get("data") or []
            for r in rows:
                tid = str(r.get("token_id") or "")
                cid = str(r.get("condition_id") or "").lower()
                mid_idx = tok_map.get(tid)
                mid = mid_idx[0] if mid_idx else cond_map.get(cid)
                if not mid:
                    continue
                oidx = mid_idx[1] if mid_idx else r.get("outcome_index")
                price = r.get("price")
                size = r.get("size")
                ts = r.get("timestamp")
                if price is None or size is None or ts is None:
                    continue
                price_f = float(price)
                size_f = float(size)

                outcome_side = None
                if mid in pairs_orient:
                    token_a, a_is_rad = pairs_orient[mid]
                    if tid == token_a:
                        outcome_side = "radiant" if a_is_rad == 1 else "dire"
                    else:
                        outcome_side = "dire" if a_is_rad == 1 else "radiant"

                trades_out.append({
                    "market_id": mid,
                    "event_id": mkt_to_event.get(mid, ""),
                    "market_type": mkt_to_type.get(mid, "other"),
                    "token_id": tid,
                    "outcome_index": int(oidx) if oidx is not None else -1,
                    "outcome_side": outcome_side,
                    "side": str(r.get("side") or "").upper(),
                    "price": price_f,
                    "size": size_f,
                    "size_usd": price_f * size_f,
                    "ts": int(ts),
                })

            pag = payload.get("pagination") or {}
            cursor = pag.get("next_cursor")
            if not pag.get("has_more") or not cursor or not rows:
                break
        if (i // batch_size) % 10 == 0:
            print(f"[T21] lotes {i // batch_size + 1}/{(len(event_ids) + batch_size - 1) // batch_size} | trades={len(trades_out)}", flush=True)
    return trades_out


def main() -> None:
    parser = argparse.ArgumentParser(description="T21: Coletor de trades históricos de Dota 2 na Polymarket")
    parser.add_argument("--cutoff", default=CUTOFF_ISO)
    parser.add_argument("--pairs", default="reports/market_model_pairs.csv")
    parser.add_argument("--out-dir", default="data/research")
    parser.add_argument("--cov-out", default="reports/research/trades_coverage.json")
    args = parser.parse_args()

    cutoff_ts = _parse_iso_ts(args.cutoff)
    if cutoff_ts is None:
        raise ValueError(f"Cutoff inválido: {args.cutoff}")

    client = PolymarketClient()
    events = _fetch_events_since(client, cutoff_ts=cutoff_ts)
    mkt_df, tok_map, cond_map = _build_markets_table(events)

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "trades"), exist_ok=True)
    mkt_path = os.path.join(args.out_dir, "markets_metadata.parquet")
    mkt_df.to_parquet(mkt_path, index=False)

    pairs_orient: Dict[str, Tuple[str, int]] = {}
    pairs_since = pd.DataFrame()
    if os.path.exists(args.pairs):
        pairs_df = pd.read_csv(args.pairs)
        pairs_since = pairs_df[pd.to_numeric(pairs_df["event_start"], errors="coerce") >= cutoff_ts].copy()
        for _, row in pairs_df.iterrows():
            if pd.notna(row.get("token_a")) and pd.notna(row.get("a_is_radiant")):
                pairs_orient[str(row["market_id"])] = (str(row["token_a"]), int(row["a_is_radiant"]))

    mkt_to_event = dict(zip(mkt_df["market_id"], mkt_df["event_id"]))
    mkt_to_type = dict(zip(mkt_df["market_id"], mkt_df["market_type"]))
    event_ids = sorted(mkt_df["event_id"].dropna().astype(str).unique().tolist())

    trades = _fetch_trades_for_events(
        client.session, event_ids, tok_map, cond_map, mkt_to_event, mkt_to_type, pairs_orient
    )
    tdf = pd.DataFrame(trades)
    trades_path = os.path.join(args.out_dir, "trades", "trades.parquet")
    tdf.to_parquet(trades_path, index=False)

    # Cobertura por mês e contra market_model_pairs.csv
    mkt_with_trades = set(tdf["market_id"].astype(str).unique()) if not tdf.empty else set()
    n_pairs_since = int(len(pairs_since))
    n_pairs_cov = int(pairs_since["market_id"].astype(str).isin(mkt_with_trades).sum()) if n_pairs_since else 0

    by_month: Dict[str, Dict[str, Any]] = {}
    if not mkt_df.empty:
        tmp = mkt_df.copy()
        tmp["month"] = pd.to_datetime(tmp["event_start"], unit="s", utc=True).dt.strftime("%Y-%m")
        t_counts = tdf.groupby("market_id").size().to_dict() if not tdf.empty else {}
        tmp["n_trades"] = tmp["market_id"].map(t_counts).fillna(0).astype(int)
        for mo, grp in tmp.groupby("month"):
            by_month[str(mo)] = {
                "n_markets": int(len(grp)),
                "n_markets_with_trades": int((grp["n_trades"] > 0).sum()),
                "total_trades": int(grp["n_trades"].sum()),
                "median_trades_per_market": float(grp["n_trades"].median()),
            }

    coverage = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cutoff": args.cutoff,
        "n_events": int(len(event_ids)),
        "n_markets": int(len(mkt_df)),
        "n_markets_with_trades": int(len(mkt_with_trades)),
        "total_trades": int(len(tdf)),
        "pairs_since_cutoff": {
            "n_maps": n_pairs_since,
            "n_maps_with_trades": n_pairs_cov,
            "coverage_share": round(n_pairs_cov / n_pairs_since, 5) if n_pairs_since else None,
        },
        "by_month": by_month,
    }
    os.makedirs(os.path.dirname(args.cov_out), exist_ok=True)
    with open(args.cov_out, "w", encoding="utf-8") as f:
        json.dump(coverage, f, indent=2, ensure_ascii=False)
    print(f"T21 concluído: {len(tdf)} trades em {len(mkt_with_trades)}/{len(mkt_df)} mercados; pares={n_pairs_cov}/{n_pairs_since}")


if __name__ == "__main__":
    main()
