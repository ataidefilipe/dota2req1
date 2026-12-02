"""Avaliação de todas as fases num cenário pro SINTÉTICO (sem rede).

Não mede o desempenho real — mede se cada mudança faz o que deveria quando o processo gerador é
conhecido. Gera ``reports/synthetic_eval.json`` e imprime um resumo.

    python scripts/eval_synthetic_phases.py [--days 540] [--seed 7] [--mc 300]
"""

import argparse
from dataclasses import replace
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
warnings.filterwarnings("ignore")

from src.betting.policy import TradingPolicy  # noqa: E402
from src.evaluation.paper_metrics import legacy_policy, replay_policy  # noqa: E402
from src.evaluation.synthetic import generate_pro_scene  # noqa: E402
from src.features.elo_features import EloTracker  # noqa: E402
from src.features.ratings import GlickoTracker  # noqa: E402
from src.model.market_residual import fit_market_blend  # noqa: E402
from src.model.walk_forward import log_loss, metric_summary, oos_predictions, run_walk_forward, tune_glicko  # noqa: E402


def _arr(matches, key):
    return np.array([m[key] for m in matches], dtype=np.float64)


def eval_duration_filter(matches, split=0.6, min_duration=1800):
    """Fase 2: treinar só com jogos >= 30 min comprime as previsões nos jogos que realmente acontecem."""
    y = _arr(matches, "radiant_win")
    dur = _arr(matches, "duration")
    pro = np.array([m["dataset"] == "pro" for m in matches])
    n_tr = int(len(matches) * split)
    out = {}
    for name, keep in (("filtro_30min", dur >= min_duration), ("sem_filtro_10min", dur >= 600)):
        # O estado do rating também só "vê" os jogos que passam no filtro (como no pipeline antigo)
        elo = EloTracker()
        X = np.zeros((len(matches), 6), dtype=np.float32)
        elo.reset()
        for i, m in enumerate(matches):
            X[i] = elo.transform(radiant_team_id=m["radiant_team_id"], dire_team_id=m["dire_team_id"],
                                 rad_account_ids=m["rad_account_ids"], dire_account_ids=m["dire_account_ids"],
                                 current_ts=m["start_time"])
            if keep[i]:
                elo.update_match(m)
        tr = np.arange(n_tr)[keep[:n_tr]]
        te = np.arange(n_tr, len(matches))[pro[n_tr:]]  # ao vivo não se sabe a duração: avalia TODOS
        sc = StandardScaler().fit(X[tr])
        lr = LogisticRegression(max_iter=2000).fit(sc.transform(X[tr]), y[tr])
        p = lr.predict_proba(sc.transform(X[te]))[:, 1]
        s = metric_summary(y[te], p)
        out[name] = {k: s[k] for k in ("n", "log_loss", "brier", "auc", "ece", "pred_std", "tails")}
        out[name]["n_train"] = int(len(tr))
    return out


def eval_glicko_vs_elo(matches, burn_in=1000):
    y = _arr(matches, "radiant_win")
    mask = np.array([m["dataset"] == "pro" for m in matches]) & (np.arange(len(matches)) >= burn_in)
    tuning = tune_glicko(matches, grid={"rd_growth_per_day": [5.0, 15.0, 30.0], "default_prior": [1400.0, 1450.0]}, burn_in=burn_in)
    best = tuning["best"]["params"]
    p_g = GlickoTracker(**best).prequential_probabilities(matches)
    elo_feats = EloTracker().compute_expanding_features(matches)
    p_e = np.clip(0.5 + elo_feats[:, 1], 1e-3, 1 - 1e-3)
    return {
        "glicko_best_params": best,
        "glicko_grid": tuning["results"],
        "prequential_log_loss": {
            "glicko": round(log_loss(y[mask], p_g[mask]), 5),
            "elo_legacy_win_prob": round(log_loss(y[mask], p_e[mask]), 5),
            "constant": round(log_loss(y[mask], np.full(mask.sum(), y[mask].mean())), 5),
        },
    }, best


def eval_market_residual(matches, p_model, label, p_mkt=None):
    y = _arr(matches, "radiant_win")
    p_mkt = _arr(matches, "p_market") if p_mkt is None else p_mkt
    ok = np.isfinite(p_model)
    res = fit_market_blend(p_mkt[ok], p_model[ok], y[ok], n_boot=300)
    res["label"] = label
    return res


def market_prices(matches, noise_sd, seed=3):
    """Preço de mercado = prob. verdadeira + ruído no logit (sd menor = mercado mais eficiente)."""
    rng = np.random.default_rng(seed)
    z = np.log(_arr(matches, "true_prob") / (1 - _arr(matches, "true_prob")))
    return np.clip(1 / (1 + np.exp(-(z + rng.normal(0, noise_sd, len(z))))), 0.02, 0.98)


def policy_monte_carlo(matches, p_mkt, p_legacy, p_pro, blend, n_mc=300, seed=11, execution="maker", fee_rate=0.0):
    """Fase 0/4: ROI das políticas, com bootstrap por série (mesmos mapas para todas as políticas)."""
    rng = np.random.default_rng(seed)
    ok = np.isfinite(p_legacy) & np.isfinite(p_pro) & np.array([m["dataset"] == "pro" for m in matches])
    idx = np.where(ok)[0]
    base = pd.DataFrame({
        "status": "settled",
        "market_id": [str(matches[i]["match_id"]) for i in idx],
        "event_id": [str(matches[i]["series_id"]) for i in idx],
        "detected_at": [matches[i]["start_time"] for i in idx],
        "winner_side": ["radiant" if matches[i]["radiant_win"] else "dire" for i in idx],
        "p_market": p_mkt[idx],
        "spread": rng.choice([0.01, 0.02, 0.03, 0.05], len(idx), p=[0.3, 0.35, 0.2, 0.15]),
        "tick_size": 0.01,
        "game_time": 0,
    })
    # Modelo legado "real": treinado só com jogos >= 30 min fica comprimido (desvio ~0.36x, ver
    # phase2_duration_filter) e passa a "ver valor" em azarões — o padrão de long-shot observado.
    z = np.log(np.clip(p_legacy, 1e-4, 1 - 1e-4) / (1 - np.clip(p_legacy, 1e-4, 1 - 1e-4)))
    p_compressed = 1 / (1 + np.exp(-0.36 * z))
    variants = {
        "legacy_policy+compressed": (legacy_policy(), p_compressed),
        "phase0_policy+compressed": (TradingPolicy(), p_compressed),
        "legacy_policy+legacy_model": (legacy_policy(), p_legacy),
        "phase0_policy+legacy_model": (TradingPolicy(), p_legacy),
        "phase0_policy+pro_model": (TradingPolicy(), p_pro),
    }
    if blend.get("use_for_trading"):
        tuned = replace(TradingPolicy(), model_weight=blend["model_coef"], blend_market_coef=blend["market_coef"],
                        blend_intercept=blend["intercept"])
        variants["phase4_blend+pro_model"] = (tuned, p_pro)

    out = {}
    for name, (policy, p) in variants.items():
        df = base.copy()
        df["p_lr"] = p[idx]
        df["p_ensemble"] = p[idx]
        r = replay_policy(df, policy, bankroll=1000.0, execution=execution, taker_fee_rate=fee_rate)
        bets = r[r["stake"] > 0].copy()
        if bets.empty:
            out[name] = {"bets": 0, "roi": None}
            continue
        series = bets["event_id"].unique()
        rois = []
        grouped = {s: g for s, g in bets.groupby("event_id")}
        for _ in range(n_mc):
            pick = rng.choice(series, len(series), replace=True)
            sample = pd.concat([grouped[s] for s in pick])
            rois.append(sample["pnl"].sum() / sample["stake"].sum())
        out[name] = {
            "bets": int(len(bets)),
            "staked": round(float(bets["stake"].sum()), 2),
            "pnl": round(float(bets["pnl"].sum()), 2),
            "roi": round(float(bets["pnl"].sum() / bets["stake"].sum()), 4),
            "roi_ci95": [round(float(np.percentile(rois, 2.5)), 4), round(float(np.percentile(rois, 97.5)), 4)],
            "p_roi_positive": round(float(np.mean(np.array(rois) > 0)), 3),
            "avg_price": round(float(bets["price"].mean()), 4),
            "share_longshot_lt_0.30": round(float((bets["price"] < 0.30).mean()), 3),
        }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=540)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--mc", type=int, default=300)
    parser.add_argument("--out", default=os.path.join("reports", "synthetic_eval.json"))
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    matches = generate_pro_scene(n_days=args.days, seed=args.seed)
    y = _arr(matches, "radiant_win")
    pro = np.array([m["dataset"] == "pro" for m in matches])
    report = {
        "scene": {
            "n_matches": len(matches),
            "n_pro": int(pro.sum()),
            "share_ge_30min": round(float((_arr(matches, "duration") >= 1800).mean()), 3),
            "oracle_log_loss_pro": round(log_loss(y[pro], _arr(matches, "true_prob")[pro]), 5),
            "market_log_loss_pro": round(log_loss(y[pro], _arr(matches, "p_market")[pro]), 5),
        }
    }
    print("Cena:", report["scene"])

    report["phase2_duration_filter"] = eval_duration_filter(matches)
    print("Fase 2 / filtro de duração:", {k: (v["log_loss"], v["pred_std"]) for k, v in report["phase2_duration_filter"].items()})

    report["phase2_glicko_vs_elo"], glicko_params = eval_glicko_vs_elo(matches)
    print("Fase 2 / Glicko vs Elo:", report["phase2_glicko_vs_elo"]["prequential_log_loss"])

    wf = run_walk_forward(matches, min_train=1000, glicko_params=glicko_params)
    report["phase2_3_walk_forward"] = {k: wf[k] for k in ("n_folds", "n_eval", "base_rate", "best_model")}
    report["phase2_3_walk_forward"]["summary"] = {
        k: {m: v[m] for m in ("log_loss", "brier", "auc", "ece", "pred_std", "delta_log_loss_vs_elo", "tails")}
        for k, v in wf["summary"].items()
    }
    print("Fases 2-3 / walk-forward:")
    for k, v in report["phase2_3_walk_forward"]["summary"].items():
        print(f"   {k:15s} ll={v['log_loss']:.4f} brier={v['brier']:.4f} auc={v['auc']} ece={v['ece']:.4f} Δvs_elo={v['delta_log_loss_vs_elo']}")

    p_pro = oos_predictions(matches, model="pro_lr_full", min_train=1000, glicko_params=glicko_params)
    p_legacy = oos_predictions(matches, model="elo_legacy_lr", min_train=1000, glicko_params=glicko_params)
    # Fase 4 + Monte Carlo em dois regimes de mercado. O regime "afiado" é o mais próximo do real
    # (no paper trading o Polymarket teve Brier 0.163 contra 0.218 do modelo).
    report["phase4_and_policy"] = {}
    for regime, sd in (("mercado_ruidoso_sd0.30", 0.30), ("mercado_afiado_sd0.10", 0.10)):
        p_mkt = market_prices(matches, sd)
        res = {
            "market_log_loss_pro": round(log_loss(y[pro], p_mkt[pro]), 5),
            "residual_pro_model": eval_market_residual(matches, p_pro, "pro_lr_full", p_mkt),
            "residual_legacy_model": eval_market_residual(matches, p_legacy, "elo_legacy_lr", p_mkt),
        }
        print(f"[{regime}] log-loss do mercado (pro) = {res['market_log_loss_pro']}")
        for k in ("residual_pro_model", "residual_legacy_model"):
            v = res[k]
            print(f"   Fase 4 / {k}: a={v.get('market_coef')} b={v.get('model_coef')} IC_b={v.get('model_coef_ci95')} "
                  f"ΔLL_oos={v.get('oos_delta_log_loss_vs_market')} IC={v.get('oos_delta_ci95')} usar={v['use_for_trading']}")
        for execution, fee in (("maker", 0.0), ("taker", 0.05)):
            mc = policy_monte_carlo(matches, p_mkt, p_legacy, p_pro, res["residual_pro_model"], n_mc=args.mc,
                                    execution=execution, fee_rate=fee)
            res[f"policy_mc_{execution}"] = mc
            print(f"   Monte Carlo ({execution}):")
            for k, v in mc.items():
                print(f"      {k:26s} bets={v['bets']} roi={v.get('roi')} IC={v.get('roi_ci95')} longshot={v.get('share_longshot_lt_0.30')}")
        report["phase4_and_policy"][regime] = res

    report["elapsed_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
    print(f"Relatório: {args.out} ({report['elapsed_s']}s)")


if __name__ == "__main__":
    main()
