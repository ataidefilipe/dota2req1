"""T25: Análise de custo de execução a partir do export somente-leitura do Railway."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
import os
from typing import Any, Dict, List, Optional


def _quantiles(vals: List[float]) -> Dict[str, Optional[float]]:
    if not vals:
        return {"n": 0, "mean": None, "p10": None, "p25": None, "p50": None, "p75": None, "p90": None}
    s = sorted(vals)
    n = len(s)

    def _q(p: float) -> float:
        idx = p * (n - 1)
        lo = int(math.floor(idx))
        hi = int(math.ceil(idx))
        if lo == hi:
            return float(s[lo])
        return float(s[lo] + (s[hi] - s[lo]) * (idx - lo))

    return {
        "n": n,
        "mean": round(sum(s) / n, 6),
        "p10": round(_q(0.10), 6),
        "p25": round(_q(0.25), 6),
        "p50": round(_q(0.50), 6),
        "p75": round(_q(0.75), 6),
        "p90": round(_q(0.90), 6),
    }


def _safe_float(v: Any) -> Optional[float]:
    if v is None:
        return None
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def analyze_railway_export(raw: Dict[str, Any]) -> Dict[str, Any]:
    paper_trades: List[Dict[str, Any]] = raw.get("paper_trades") or []
    snapshots: List[Dict[str, Any]] = raw.get("market_snapshots") or []
    heartbeats: List[Dict[str, Any]] = raw.get("watcher_heartbeats") or []

    # Verificação de segurança LGPD: nenhuma coluna de account_id deve existir
    for row in paper_trades:
        for k in row.keys():
            if "account_id" in k.lower():
                raise ValueError(f"Coluna sensível detectada no export: {k}")

    by_label: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for s in snapshots:
        lbl = str(s.get("label") or "unknown")
        rb = _safe_float(s.get("rad_best_bid"))
        ra = _safe_float(s.get("rad_best_ask"))
        db = _safe_float(s.get("dire_best_bid"))
        da = _safe_float(s.get("dire_best_ask"))
        pm = _safe_float(s.get("p_market_radiant"))

        if rb is not None and ra is not None and ra >= rb:
            sp_r = ra - rb
            by_label[lbl]["rad_spread"].append(sp_r)
            by_label[lbl]["side_spread"].append(sp_r)
            by_label[lbl]["half_spread"].append(sp_r / 2.0)
            p_ref = (rb + ra) / 2.0
            taker_fee = 0.05 * p_ref * (1.0 - p_ref)
            by_label[lbl]["taker_fee_at_mid"].append(taker_fee)
            by_label[lbl]["half_spread_plus_taker_fee"].append(sp_r / 2.0 + taker_fee)
        if db is not None and da is not None and da >= db:
            sp_d = da - db
            by_label[lbl]["dire_spread"].append(sp_d)
            by_label[lbl]["side_spread"].append(sp_d)
            by_label[lbl]["half_spread"].append(sp_d / 2.0)
            p_ref_d = (db + da) / 2.0
            taker_fee_d = 0.05 * p_ref_d * (1.0 - p_ref_d)
            by_label[lbl]["taker_fee_at_mid"].append(taker_fee_d)
            by_label[lbl]["half_spread_plus_taker_fee"].append(sp_d / 2.0 + taker_fee_d)
        if ra is not None and da is not None:
            by_label[lbl]["book_ask_sum_minus_1"].append(ra + da - 1.0)
        if rb is not None and db is not None:
            by_label[lbl]["book_bid_sum_minus_1"].append(rb + db - 1.0)
        if pm is not None:
            by_label[lbl]["p_market_radiant"].append(pm)

    snapshot_summary = {
        lbl: {metric: _quantiles(vals) for metric, vals in sorted(metrics.items())}
        for lbl, metrics in sorted(by_label.items())
    }

    # Resumo agregado de paper_trades
    status_counts = Counter(str(t.get("status") or "unknown") for t in paper_trades)
    mode_counts = Counter(str(t.get("preferred_mode") or "none") for t in paper_trades)
    source_counts = Counter(str(t.get("source") or "unknown") for t in paper_trades)
    spreads_entry = [x for t in paper_trades if (x := _safe_float(t.get("spread"))) is not None]
    edges_pp = [x for t in paper_trades if (x := _safe_float(t.get("edge_pp"))) is not None]
    detected_dates = sorted(str(t.get("detected_at")) for t in paper_trades if t.get("detected_at"))
    snap_dates = sorted(str(s.get("captured_at")) for s in snapshots if s.get("captured_at"))
    hb_dates = sorted(str(h.get("recorded_at")) for h in heartbeats if h.get("recorded_at"))

    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "counts": {
            "paper_trades": len(paper_trades),
            "market_snapshots": len(snapshots),
            "watcher_heartbeats": len(heartbeats),
        },
        "time_ranges": {
            "paper_trades": {"min": detected_dates[0] if detected_dates else None, "max": detected_dates[-1] if detected_dates else None},
            "market_snapshots": {"min": snap_dates[0] if snap_dates else None, "max": snap_dates[-1] if snap_dates else None},
            "watcher_heartbeats": {"min": hb_dates[0] if hb_dates else None, "max": hb_dates[-1] if hb_dates else None},
        },
        "snapshots_by_label": snapshot_summary,
        "paper_trades_summary": {
            "by_status": dict(status_counts),
            "by_preferred_mode": dict(mode_counts),
            "by_source": dict(source_counts),
            "spread": _quantiles(spreads_entry),
            "edge_pp": _quantiles(edges_pp),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="T25: Análise agregada do export do Railway")
    parser.add_argument("--in-file", default="data/railway_export/railway_raw.json")
    parser.add_argument("--out", default="reports/research/railway_execution.json")
    args = parser.parse_args()

    with open(args.in_file, "r", encoding="utf-8") as f:
        raw = json.load(f)

    report = analyze_railway_export(raw)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"T25 salvo em {args.out}")


if __name__ == "__main__":
    main()
