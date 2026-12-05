"""T29: Auditoria de taxas, rebates e recompensas de liquidez em mercados de Dota 2 na Polymarket."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.polymarket.client import DOTA2_TAG_ID, PolymarketClient, _parse_market_type_and_game


CUTOFF_ISO = "2026-07-01T00:00:00Z"


def _parse_iso_ts(ts: Optional[str]) -> Optional[int]:
    if not ts:
        return None
    try:
        return int(datetime.fromisoformat(str(ts).replace("Z", "+00:00")).astimezone(timezone.utc).timestamp())
    except ValueError:
        return None


def _fetch_all_dota_events(client: PolymarketClient, cutoff_ts: int, max_pages: int = 100) -> List[Dict[str, Any]]:
    seen: Dict[str, Dict[str, Any]] = {}
    # 1) Closed events via keyset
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

    # 2) Open events via /events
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

    filtered: List[Dict[str, Any]] = []
    for ev in seen.values():
        ts = _parse_iso_ts(ev.get("startTime") or ev.get("startDate") or ev.get("createdAt"))
        if ts is not None and ts >= cutoff_ts:
            filtered.append(ev)
    filtered.sort(key=lambda e: str(e.get("startTime") or e.get("startDate") or ""))
    return filtered


def _summarize_markets(events: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_type: Dict[str, Dict[str, Any]] = {}
    overall = {
        "n_events": len(events),
        "n_markets": 0,
        "fee_rate": Counter(),
        "taker_only": Counter(),
        "rebate_rate": Counter(),
        "fees_enabled": Counter(),
        "fee_type": Counter(),
        "taker_base_fee": Counter(),
        "maker_base_fee": Counter(),
        "has_clob_rewards": Counter(),
        "rewards_min_size": Counter(),
        "rewards_max_spread": Counter(),
        "clob_rewards_non_empty": 0,
    }

    for ev in events:
        for m in ev.get("markets") or []:
            q = str(m.get("question") or "")
            slug = str(m.get("slug") or "")
            mtype, _ = _parse_market_type_and_game(q, slug)

            fee_sched = m.get("feeSchedule") or {}
            if isinstance(fee_sched, str):
                try:
                    fee_sched = json.loads(fee_sched)
                except Exception:
                    fee_sched = {}
            if not isinstance(fee_sched, dict):
                fee_sched = {}

            rate = fee_sched.get("rate")
            taker_only = fee_sched.get("takerOnly")
            rebate_rate = fee_sched.get("rebateRate")
            fees_enabled = m.get("feesEnabled")
            fee_type = m.get("feeType")
            taker_base = m.get("takerBaseFee")
            maker_base = m.get("makerBaseFee")
            clob_rewards = m.get("clobRewards")
            r_min_size = m.get("rewardsMinSize")
            r_max_spread = m.get("rewardsMaxSpread")

            for bucket in (overall, by_type.setdefault(mtype, {
                "n_markets": 0,
                "fee_rate": Counter(),
                "taker_only": Counter(),
                "rebate_rate": Counter(),
                "fees_enabled": Counter(),
                "fee_type": Counter(),
                "taker_base_fee": Counter(),
                "maker_base_fee": Counter(),
                "has_clob_rewards": Counter(),
                "rewards_min_size": Counter(),
                "rewards_max_spread": Counter(),
                "clob_rewards_non_empty": 0,
            })):
                bucket["n_markets"] += 1
                bucket["fee_rate"][str(rate)] += 1
                bucket["taker_only"][str(taker_only)] += 1
                bucket["rebate_rate"][str(rebate_rate)] += 1
                bucket["fees_enabled"][str(fees_enabled)] += 1
                bucket["fee_type"][str(fee_type)] += 1
                bucket["taker_base_fee"][str(taker_base)] += 1
                bucket["maker_base_fee"][str(maker_base)] += 1
                bucket["has_clob_rewards"][str(clob_rewards is not None)] += 1
                bucket["rewards_min_size"][str(r_min_size)] += 1
                bucket["rewards_max_spread"][str(r_max_spread)] += 1
                if isinstance(clob_rewards, list) and len(clob_rewards) > 0:
                    bucket["clob_rewards_non_empty"] += 1

    def _freeze(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (dict(v) if isinstance(v, Counter) else v) for k, v in d.items()}

    return {
        "overall": _freeze(overall),
        "by_market_type": {k: _freeze(v) for k, v in sorted(by_type.items())},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="T29: Auditoria de taxas e recompensas Dota 2 na Polymarket")
    parser.add_argument("--cutoff", default=CUTOFF_ISO)
    parser.add_argument("--out", default="reports/research/fees_rewards.json")
    args = parser.parse_args()

    cutoff_ts = _parse_iso_ts(args.cutoff)
    if cutoff_ts is None:
        raise ValueError(f"Cutoff inválido: {args.cutoff}")

    client = PolymarketClient()
    events = _fetch_all_dota_events(client, cutoff_ts=cutoff_ts)
    summary = _summarize_markets(events)

    report = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cutoff": args.cutoff,
        "docs": {
            "fees": {
                "url": "https://docs.polymarket.com/trading/fees",
                "accessed_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                "formula": "fee = C * feeRate * p * (1 - p)",
                "sports_taker_fee_rate": 0.05,
                "maker_fee_rate": 0.0,
            },
            "maker_rebates": {
                "url": "https://docs.polymarket.com/programs/maker-rebates",
                "accessed_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                "min_30d_weighted_volume_usd": 200000,
                "tiers": {
                    "none_under_200k": 0.00,
                    "tier1_200k_1m": 0.03,
                    "tier2_1m_4m": 0.07,
                    "tier3_4m_10m": 0.10,
                    "tier4_10m_plus": 0.15,
                },
                "note": "rebateRate=0.15 in Gamma feeSchedule matches Tier 4 ceiling; small accounts (<$200k 30d weighted maker volume) earn 0%.",
            },
            "liquidity_rewards": {
                "url": "https://docs.polymarket.com/programs/liquidity-rewards",
                "accessed_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                "min_payout_usd": 1.0,
                "note": "Gamma exposes rewardsMinSize and rewardsMaxSpread; active daily reward pool requires non-empty clobRewards/rewardsConfig.",
            },
            "trades_api": {
                "url": "https://docs.polymarket.com/api-reference/feeds/list-trades",
                "endpoint": "https://data-api.polymarket.com/v2/trades",
                "taker_only_default": True,
                "side_semantics": "When taker_only=true (default), each fill is served once on its taker side (BUY or SELL).",
            },
        },
        "gamma_distribution": summary,
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"T29 salvo em {args.out} (eventos={len(events)}, mercados={summary['overall']['n_markets']})")


if __name__ == "__main__":
    main()
