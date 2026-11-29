"""
Auditoria estatística pós-amostra (Go / No-Go) do Paper Trading no Polymarket (T09).

Uso:
    python scripts/eval_paper_trading.py
"""
import json
import os
import sys
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.polymarket.storage import PaperTradeStorage

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def _max_drawdown(pnl_series: pd.Series, initial_bankroll: float = 1000.0) -> float:
    if pnl_series.empty:
        return 0.0
    equity = initial_bankroll + pnl_series.cumsum().values
    equity = np.insert(equity, 0, initial_bankroll)
    peaks = np.maximum.accumulate(equity)
    dd = np.where(peaks > 0, (peaks - equity) / peaks, 0.0)
    return float(np.max(dd) * 100.0)


def evaluate_paper_trading(min_settled: int = 50, bankroll: float = 1000.0) -> dict:
    storage = PaperTradeStorage()
    trades = storage.list_all_trades(limit=5000)
    hb = storage.get_latest_heartbeat()

    print("=================================================================")
    print("📊 AUDITORIA DE PAPER TRADING — POLYMARKET x AEGIS DRAFT (T09)")
    print("=================================================================")
    if hb:
        print(f"Último heartbeat: {hb.get('recorded_at')} | status={hb.get('status_note')}")

    if not trades:
        print("Nenhum trade registrado ainda em paper_trades.")
        print("Veredito: AGUARDANDO AMOSTRA (0 mapas liquidados).")
        return {"status": "AGUARDANDO AMOSTRA", "total": 0, "settled": 0}

    df = pd.DataFrame(trades)
    settled = df[df["status"] == "settled"].sort_values("settled_at", ascending=True).copy()
    open_cnt = int((df["status"] == "open").sum())
    neutral_cnt = int((df["is_neutral_entry"] == 1).sum())

    print(f"Total monitorado: {len(df)} | Abertos: {open_cnt} | Liquidados: {len(settled)} | Neutros: {neutral_cnt}")

    if settled.empty:
        print("Veredito: AGUARDANDO AMOSTRA (0 mapas liquidados).")
        return {"status": "AGUARDANDO AMOSTRA", "total": len(df), "settled": 0}

    pnl_maker = float(settled["pnl_maker_usd"].fillna(0.0).sum())
    pnl_taker = float(settled["pnl_taker_usd"].fillna(0.0).sum())
    staked_maker = float(settled.loc[settled["is_actionable_maker"] == 1, "stake_maker_usd"].fillna(0.0).sum())
    staked_taker = float(settled.loc[settled["is_actionable_taker"] == 1, "stake_taker_usd"].fillna(0.0).sum())
    roi_maker = (pnl_maker / staked_maker * 100.0) if staked_maker > 0 else 0.0
    roi_taker = (pnl_taker / staked_taker * 100.0) if staked_taker > 0 else 0.0
    dd_maker = _max_drawdown(settled["pnl_maker_usd"].fillna(0.0), initial_bankroll=bankroll)
    dd_taker = _max_drawdown(settled["pnl_taker_usd"].fillna(0.0), initial_bankroll=bankroll)

    print(f"\n--- DESEMPENHO FINANCEIRO (Banca ref: ${bankroll:,.2f}) ---")
    print(f"Maker (0% taxa): PnL=${pnl_maker:+.2f} | Apostado=${staked_maker:,.2f} | ROI={roi_maker:+.2f}% | MaxDD={dd_maker:.1f}%")
    print(f"Taker (c/ taxa): PnL=${pnl_taker:+.2f} | Apostado=${staked_taker:,.2f} | ROI={roi_taker:+.2f}% | MaxDD={dd_taker:.1f}%")

    # Brier Score
    y = (settled["winner_side"] == "radiant").astype(float)
    brier_ens = float(((settled["p_ensemble"].astype(float) - y) ** 2).mean())
    brier_lr = float(((settled["p_lr"].astype(float) - y) ** 2).mean())
    brier_nn = float(((settled["p_nn"].astype(float) - y) ** 2).mean())
    valid_mkt = settled.dropna(subset=["market_prob_radiant"])
    brier_mkt = float(((valid_mkt["market_prob_radiant"].astype(float) - (valid_mkt["winner_side"] == "radiant").astype(float)) ** 2).mean()) if not valid_mkt.empty else None

    print("\n--- CALIBRAÇÃO (BRIER SCORE — MENOR É MELHOR) ---")
    print(f"Ensemble (LR+NN): {brier_ens:.4f} | LR: {brier_lr:.4f} | NN: {brier_nn:.4f}")
    print(f"Mercado Polymarket: {brier_mkt:.4f}" if brier_mkt is not None else "Mercado Polymarket: N/A")

    # Quebra por delay e neutralidade
    settled["faixa_delay"] = pd.cut(
        settled["game_time"].fillna(0),
        bins=[-1, 120, 240, 100000],
        labels=["<= 120s", "120s - 240s", "> 240s"],
    )
    print("\n--- QUEBRA POR DELAY E NEUTRALIDADE ---")
    grp = settled.groupby(["faixa_delay", "is_neutral_entry"], observed=False).agg(
        mapas=("market_id", "count"),
        pnl_maker=("pnl_maker_usd", "sum"),
        pnl_taker=("pnl_taker_usd", "sum"),
    )
    print(grp.to_string())

    # Decisão Go / No-Go
    neutral_settled = settled[settled["is_neutral_entry"] == 1]
    neutral_maker_pnl = float(neutral_settled["pnl_maker_usd"].fillna(0.0).sum()) if not neutral_settled.empty else 0.0
    beats_market = brier_mkt is not None and brier_ens < brier_mkt

    if len(settled) < min_settled:
        verdict = f"AGUARDANDO AMOSTRA ({len(settled)}/{min_settled} mapas liquidados)"
    elif neutral_maker_pnl > 0 and beats_market and dd_maker < 25.0:
        verdict = "GO (Maker Post-Only) — Edge positivo sustentado e Brier melhor que o mercado"
    elif beats_market and neutral_maker_pnl <= 0:
        verdict = "AJUSTAR LATÊNCIA — Modelo calibra bem, mas delay DotaTV pode estar comendo o edge (avaliar OCR/VLM)"
    else:
        verdict = "NO-GO — Revisar seleção de ligas/filtros antes de operar capital real"

    print(f"\nVEREDITO FINAL: {verdict}")
    report = {
        "total": int(len(df)),
        "settled": int(len(settled)),
        "pnl_maker_usd": round(pnl_maker, 2),
        "pnl_taker_usd": round(pnl_taker, 2),
        "roi_maker_pct": round(roi_maker, 2),
        "roi_taker_pct": round(roi_taker, 2),
        "max_dd_maker_pct": round(dd_maker, 2),
        "brier_ensemble": round(brier_ens, 4),
        "brier_market": round(brier_mkt, 4) if brier_mkt is not None else None,
        "verdict": verdict,
    }
    with open("reports/paper_trading_audit.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report


if __name__ == "__main__":
    evaluate_paper_trading()
