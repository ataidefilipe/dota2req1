"""
Auditoria estatística (Go / No-Go) do Paper Trading no Polymarket — Fase 1.

Mede o que importa com amostra pequena:
- Brier/log-loss pareados contra o mercado nos MESMOS mapas, com IC por bootstrap;
- CLV (preço de entrada vs meio do livro na buzina e em +60/+180/+300 s);
- fill maker simulado (ordem passiva só conta se um vendedor cruzou o preço);
- ROI com IC 95% e número de apostas necessário para detectar o edge;
- replay da política nova (Fase 0) sobre os trades antigos, comparado à lógica antiga.

Uso:
    python scripts/eval_paper_trading.py                       # lê DATABASE_URL ou SQLITE_PATH
    python scripts/eval_paper_trading.py --trades-csv data/paper_trades.csv [--snapshots-csv ...]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.betting.policy import TradingPolicy  # noqa: E402
from src.evaluation.paper_metrics import (  # noqa: E402
    compute_clv,
    flag_contaminated,
    legacy_policy,
    paired_market_comparison,
    replay_policy,
    roi_summary,
    bootstrap_ci,
)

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


def load_frames(trades_csv=None, snapshots_csv=None):
    if trades_csv:
        trades = pd.read_csv(trades_csv)
        snapshots = pd.read_csv(snapshots_csv) if snapshots_csv else pd.DataFrame()
        return trades, snapshots, None
    from src.polymarket.storage import PaperTradeStorage

    storage = PaperTradeStorage()
    trades = pd.DataFrame(storage.list_all_trades(limit=100000))
    snapshots = pd.DataFrame(storage.list_snapshots())
    return trades, snapshots, storage.get_latest_heartbeat()


def _stake_used(row: pd.Series) -> float:
    if row.get("preferred_mode") == "taker" and row.get("is_actionable_taker"):
        return float(row.get("stake_taker_usd") or 0.0)
    if row.get("preferred_mode") == "maker" and row.get("is_actionable_maker"):
        return float(row.get("stake_maker_usd") or 0.0)
    return 0.0


def evaluate_paper_trading(
    trades: pd.DataFrame,
    snapshots: pd.DataFrame,
    min_settled: int = 50,
    bankroll: float = 1000.0,
    heartbeat=None,
) -> dict:
    print("=================================================================")
    print("📊 AUDITORIA DE PAPER TRADING — POLYMARKET x AEGIS DRAFT (Fase 1)")
    print("=================================================================")
    if heartbeat:
        print(f"Último heartbeat: {heartbeat.get('recorded_at')} | status={heartbeat.get('status_note')}")
    if trades.empty:
        print("Nenhum trade registrado ainda em paper_trades.")
        return {"status": "AGUARDANDO AMOSTRA", "total": 0, "settled": 0}

    df = trades.copy()
    for col in ("is_actionable_maker", "is_actionable_taker", "is_neutral_entry"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    settled = df[df["status"] == "settled"].sort_values("settled_at").copy()
    contaminated = flag_contaminated(df)
    print(
        f"Total monitorado: {len(df)} | Abertos: {int((df['status'] == 'open').sum())} | "
        f"Liquidados: {len(settled)} | Contaminados (mercado decidido/sem livro): {int(contaminated.sum())}"
    )
    report: dict = {"total": int(len(df)), "settled": int(len(settled)), "contaminated": int(contaminated.sum())}
    if settled.empty:
        report["status"] = "AGUARDANDO AMOSTRA"
        return report

    # 1) PnL realizado (Maker e Taker) com IC
    print(f"\n--- DESEMPENHO FINANCEIRO (Banca ref: ${bankroll:,.2f}) ---")
    for mode in ("maker", "taker"):
        act = settled[settled[f"is_actionable_{mode}"] == 1]
        summary = roi_summary(act[f"pnl_{mode}_usd"].fillna(0.0), act[f"stake_{mode}_usd"].fillna(0.0))
        dd = _max_drawdown(settled[f"pnl_{mode}_usd"].fillna(0.0), initial_bankroll=bankroll)
        summary["max_drawdown_pct"] = round(dd, 2)
        report[f"roi_{mode}"] = summary
        if summary.get("n_bets"):
            print(
                f"{mode.capitalize():5s}: n={summary['n_bets']} | PnL=${summary['pnl_usd']:+.2f} | "
                f"Apostado=${summary['staked_usd']:,.2f} | ROI={summary['roi']*100:+.1f}% "
                f"(IC95 {summary['roi_ci95'][0]*100:+.0f}% a {summary['roi_ci95'][1]*100:+.0f}%) | MaxDD={dd:.1f}% | "
                f"apostas p/ detectar +10%: {summary['bets_needed_for_10pct_roi']}"
            )

    # 2) Comparação pareada com o mercado
    comp = paired_market_comparison(df)
    report["vs_market"] = comp
    print(f"\n--- CALIBRAÇÃO PAREADA vs MERCADO (n={comp.get('n_maps', 0)} mapas não contaminados) ---")
    if "market" in comp:
        print(f"Mercado: Brier={comp['market']['brier']:.4f} | LogLoss={comp['market']['log_loss']:.4f}")
        for col in ("p_star", "p_model", "p_lr", "p_nn", "p_ensemble"):
            if col in comp:
                d = comp[col]["delta_brier_vs_market"]
                print(
                    f"{col:10s}: Brier={comp[col]['brier']:.4f} | ΔBrier vs mercado={d['estimate']:+.4f} "
                    f"(IC95 {d['low']:+.4f} a {d['high']:+.4f})"
                )

    # 3) CLV e fill maker simulado
    actionable = df[(df["is_actionable_maker"] == 1) | (df["is_actionable_taker"] == 1)]
    clv = compute_clv(actionable, snapshots)
    report["clv"] = {}
    print("\n--- CLV (meio do livro do lado comprado − preço de entrada) ---")
    if clv.empty or clv["clv_close"].isna().all():
        print("Sem snapshots de acompanhamento ainda (worker Fase 1 grava horn/g60/g180/g300).")
    else:
        for col in ("clv_horn", "clv_g60", "clv_g180", "clv_g300", "clv_close"):
            ci = bootstrap_ci(clv[col].astype(float).to_numpy())
            report["clv"][col] = ci
            if ci["n"]:
                print(f"{col:9s}: média={ci['estimate']*100:+.2f}pp (IC95 {ci['low']*100:+.2f} a {ci['high']*100:+.2f}) n={ci['n']}")
        fills = clv["maker_filled_sim"].dropna()
        if not fills.empty:
            report["maker_fill_rate_sim"] = round(float(fills.mean()), 3)
            print(f"Fill maker simulado: {fills.mean()*100:.0f}% de {len(fills)} ordens")
            filled_ids = set(clv.loc[clv["maker_filled_sim"] == True, "market_id"].astype(str))  # noqa: E712
            mk = settled[settled["is_actionable_maker"] == 1].copy()
            mk = mk[mk["market_id"].astype(str).isin(filled_ids)]
            report["roi_maker_fill_adjusted"] = roi_summary(mk["pnl_maker_usd"].fillna(0.0), mk["stake_maker_usd"].fillna(0.0))

    # 4) Quebras: preço de entrada e game_time (bins incluem negativos)
    settled["stake_used"] = settled.apply(_stake_used, axis=1)
    settled["entry"] = np.where(settled["preferred_mode"] == "taker", settled["effective_taker_price"], settled["maker_price"])
    settled["faixa_preco"] = pd.cut(pd.to_numeric(settled["entry"], errors="coerce"), bins=[0, 0.25, 0.45, 0.55, 0.75, 1.0])
    settled["faixa_tempo"] = pd.cut(
        pd.to_numeric(settled["game_time"], errors="coerce").fillna(0),
        bins=[-100000, 0, 120, 240, 100000],
        labels=["<= 0s (pré-buzina)", "1-120s", "121-240s", "> 240s"],
    )
    print("\n--- QUEBRA POR FAIXA DE PREÇO DE ENTRADA ---")
    print(settled.groupby("faixa_preco", observed=False).agg(
        mapas=("market_id", "count"), apostado=("stake_used", "sum"),
        pnl_maker=("pnl_maker_usd", "sum"), pnl_taker=("pnl_taker_usd", "sum"),
    ).to_string())
    print("\n--- QUEBRA POR GAME_TIME NA ENTRADA ---")
    print(settled.groupby("faixa_tempo", observed=False).agg(
        mapas=("market_id", "count"), pnl_maker=("pnl_maker_usd", "sum"), pnl_taker=("pnl_taker_usd", "sum"),
    ).to_string())

    # 5) Replay: política antiga vs Fase 0 nos mesmos mapas
    print("\n--- REPLAY OFFLINE: LÓGICA ANTIGA vs POLÍTICA FASE 0 ---")
    report["replay"] = {}
    for name, pol in (("legacy", legacy_policy()), ("phase0", TradingPolicy.from_env())):
        rep = replay_policy(df, pol, bankroll=bankroll)
        bets = rep[rep["stake"] > 0] if not rep.empty else rep
        summ = roi_summary(bets["pnl"], bets["stake"]) if not bets.empty else {"n_bets": 0}
        report["replay"][name] = summ
        if summ.get("n_bets"):
            print(f"{name:7s}: apostas={summ['n_bets']} | PnL=${summ['pnl_usd']:+.2f} | ROI={summ['roi']*100:+.1f}% | apostado=${summ['staked_usd']:.2f}")
        else:
            print(f"{name:7s}: nenhuma aposta passaria nas travas")

    # 6) Veredito
    p_star_delta = (comp.get("p_star") or comp.get("p_model") or comp.get("p_ensemble") or {}).get("delta_logloss_vs_market", {})
    clv_close = report["clv"].get("clv_close", {})
    if len(settled) < min_settled:
        verdict = f"AGUARDANDO AMOSTRA ({len(settled)}/{min_settled} mapas liquidados)"
    elif clv_close.get("low") is not None and clv_close["low"] > 0 and (p_star_delta.get("high") or 1) < 0:
        verdict = "GO (capital pequeno) — CLV positivo e log-loss melhor que o mercado com IC fora de zero"
    elif clv_close.get("estimate") is not None and clv_close["estimate"] > 0:
        verdict = "CONTINUAR PAPER — CLV positivo, mas sem significância"
    else:
        verdict = "NO-GO — sem CLV positivo nem ganho de calibração sobre o mercado"
    report["verdict"] = verdict
    print(f"\nVEREDITO FINAL: {verdict}")
    return report


def main():
    parser = argparse.ArgumentParser(description="Auditoria de paper trading (Fase 1)")
    parser.add_argument("--trades-csv", default=None)
    parser.add_argument("--snapshots-csv", default=None)
    parser.add_argument("--min-settled", type=int, default=50)
    parser.add_argument("--bankroll", type=float, default=1000.0)
    parser.add_argument("--out", default=os.path.join("reports", "paper_trading_audit.json"))
    args = parser.parse_args()

    trades, snapshots, hb = load_frames(args.trades_csv, args.snapshots_csv)
    report = evaluate_paper_trading(trades, snapshots, min_settled=args.min_settled, bankroll=args.bankroll, heartbeat=hb)
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
    print(f"\nRelatório salvo em {args.out}")


if __name__ == "__main__":
    main()
