"""Testes da Fase 1: métricas pareadas vs mercado, CLV, fill maker simulado e replay da política."""

import numpy as np
import pandas as pd
import pytest

from src.betting.policy import TradingPolicy
from src.evaluation.paper_metrics import (
    compute_clv,
    flag_contaminated,
    legacy_policy,
    paired_market_comparison,
    replay_policy,
    required_bets,
    roi_summary,
)


def _trade(market_id, p_lr, p_ens, p_mkt, winner, event="e1", game_time=-30, spread=0.01, **kw):
    base = {
        "market_id": market_id,
        "event_id": event,
        "status": "settled",
        "winner_side": winner,
        "p_lr": p_lr,
        "p_nn": None,
        "p_ensemble": p_ens,
        "market_prob_radiant": p_mkt,
        "game_time": game_time,
        "spread": spread,
        "detected_at": f"2026-12-01T00:00:{market_id[-2:]}Z",
        "settled_at": f"2026-12-01T01:00:{market_id[-2:]}Z",
        "is_actionable_maker": 0,
        "is_actionable_taker": 0,
        "preferred_mode": None,
        "chosen_side": None,
    }
    base.update(kw)
    return base


def _diagnosis_like_trades():
    """Mapas no estilo do diagnóstico T09: favoritos fortes vencem e o ensemble comprimido aposta na zebra."""
    rows = []
    for i in range(12):  # mismatches Tier-1 vs Tier-2/3: mercado ~0.88, modelo ~0.76
        rows.append(_trade(f"mm{i:02d}", 0.83, 0.76, 0.885, "radiant" if i < 11 else "dire", event=f"mm{i//2}"))
    for i in range(6):  # jogos equilibrados
        rows.append(_trade(f"bl{i:02d}", 0.55, 0.53, 0.50, "radiant" if i % 2 == 0 else "dire", event=f"bl{i//2}"))
    rows.append(_trade("dc00", 0.60, 0.60, 0.999, "radiant"))  # mercado já decidido (bug de matching)
    return pd.DataFrame(rows)


def test_flag_contaminated_and_paired_comparison():
    df = _diagnosis_like_trades()
    flags = flag_contaminated(df)
    assert flags.sum() == 1 and flags.iloc[-1]

    comp = paired_market_comparison(df, n_boot=300)
    assert comp["n_maps"] == 18  # contaminado excluído
    assert comp["market"]["brier"] < comp["p_ensemble"]["brier"]
    d = comp["p_ensemble"]["delta_brier_vs_market"]
    assert d["estimate"] > 0 and d["low"] <= d["estimate"] <= d["high"]


def test_replay_legacy_bets_longshots_but_phase0_does_not():
    df = _diagnosis_like_trades()
    legacy = replay_policy(df, legacy_policy())
    phase0 = replay_policy(df, TradingPolicy())

    legacy_bets = legacy[legacy["stake"] > 0]
    assert len(legacy_bets) >= 10
    assert (legacy_bets["price"] < 0.25).sum() >= 10  # apostas em zebras extremas
    assert legacy_bets["pnl"].sum() < 0

    phase0_bets = phase0[phase0["stake"] > 0]
    assert (phase0_bets["price"] < 0.25).sum() == 0 if not phase0_bets.empty else True
    assert phase0_bets["stake"].sum() < legacy_bets["stake"].sum() * 0.25 if not phase0_bets.empty else True


def test_clv_and_maker_fill_simulation():
    trades = pd.DataFrame([
        _trade("t01", 0.7, 0.7, 0.5, "radiant", preferred_mode="maker", chosen_side="radiant",
               maker_price=0.50, is_actionable_maker=1),
        _trade("t02", 0.3, 0.3, 0.5, "radiant", preferred_mode="maker", chosen_side="dire",
               maker_price=0.48, is_actionable_maker=1),
    ])
    snaps = pd.DataFrame([
        {"market_id": "t01", "label": "horn", "p_market_radiant": 0.56, "rad_best_ask": 0.57, "dire_best_ask": 0.45},
        {"market_id": "t01", "label": "g60", "p_market_radiant": 0.60, "rad_best_ask": 0.61, "dire_best_ask": 0.41},
        {"market_id": "t02", "label": "horn", "p_market_radiant": 0.55, "rad_best_ask": 0.56, "dire_best_ask": 0.46},
    ])
    clv = compute_clv(trades, snaps).set_index("market_id")
    assert clv.loc["t01", "clv_horn"] == pytest.approx(0.06)
    assert clv.loc["t01", "clv_close"] == pytest.approx(0.06)
    # Mercado andou A FAVOR do radiant: comprador passivo de radiant a 0.50 não foi executado
    assert clv.loc["t01", "maker_filled_sim"] is False or clv.loc["t01", "maker_filled_sim"] == False  # noqa: E712
    # Lado dire piorou (ask caiu para 0.46 <= 0.48): ordem passiva executada (seleção adversa)
    assert clv.loc["t02", "maker_filled_sim"] == True  # noqa: E712
    assert clv.loc["t02", "clv_horn"] == pytest.approx(0.45 - 0.48)


def test_roi_summary_and_required_sample():
    rng = np.random.default_rng(0)
    pnl = np.where(rng.random(400) < 0.55, 10.0, -10.0)
    summ = roi_summary(pnl, np.full(400, 10.0))
    assert summ["n_bets"] == 400 and summ["roi_ci95"][0] < summ["roi"] < summ["roi_ci95"][1]
    assert required_bets(0.10, 1.0) == 385
    assert required_bets(0.05, 1.0) == 1537
