"""Checagens de robustez PÓS-HOC (não pré-registradas) das candidatas H1b e H4 da exploração.

Avaliação: ``docs/AVALIACAO_EXPLORACAO_E1_E9.md``. Usa só a fase de exploração (``start_time`` < corte
do holdout): o holdout nunca é lido aqui, para não contaminar a confirmação.

O que roda:
* H4: controles (logit do modelo pré-draft e do preço pré-draft), preço parado no draft, γ por trimestre,
  por regime × volume, e uma simulação de trade honesta (γ ajustado na 1ª metade, aplicado na 2ª);
* H1b/E1: CLV líquido de placebo por horizonte de entrada × regime, fração de preços "placeholder"
  (≈ 0,50) por horizonte, e um proxy de vazamento (time jogou outro mapa listado na janela de entrada);
* poder estatístico da confirmação pré-registrada (≥ 300 mapas) com o efeito observado;
* premissas (``premises``): viés de time popular, favorito-zebra por faixa, log-loss por tercil de volume
  (mostra que o volume está contaminado pelo resultado), taxa de taker vs. CLV em T−6h, regra seletiva
  "modelo mais extremo do mesmo lado" vs. "modelo na zebra", e β do mercado no draft por regime.
  Ver ``docs/HANDOFF_EXECUCAO_E10_E13.md``.

ATENÇÃO: ``volume_usd`` é o volume total do mercado, inclusive in-play, e depende do desenrolar do jogo.
Os cortes por volume (``by_regime_volume``) estão contaminados pelo resultado e são só descritivos;
o corte que vale é por data (``--regime-cut``).

Uso:
    python scripts/research_robustness.py [--pairs reports/market_model_pairs.csv]
        [--out reports/research/robustness_exploration.json] [--regime-cut 2026-07-01] [--n-boot 400]
"""

import argparse
import json
import os
import sys
from typing import Any, Dict, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.research.clv import clv_entries, h1b_statistic  # noqa: E402
from src.research.draft_reaction import draft_frame  # noqa: E402
from src.research.preregistration import split_exploration_holdout  # noqa: E402
from src.research.stats import cluster_bootstrap, logit, row_log_loss  # noqa: E402

Z_POWER = 1.645 + 0.84  # α = 0,05 unilateral, poder 80%
TAKER_FEE_RATE = 0.05  # taxa parabólica de taker por share: rate·p·(1−p) (src/betting/engine.py)
SELECTIVE_LOGIT_GAP = 0.2  # distância mínima em logit entre modelo e mercado para a regra seletiva


def _coef(X: np.ndarray, y: np.ndarray, j: int) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(LogisticRegression(C=1e4, max_iter=2000).fit(X, y).coef_[0][j])


def _ci(fn, n: int, groups, n_boot: int, seed: int = 7) -> Dict[str, Any]:
    b = np.asarray(cluster_bootstrap(fn, n, groups, n_boot, seed), dtype=float)
    b = b[np.isfinite(b)]
    if not len(b):
        return {"ci95": None, "p_le_0": None}
    return {"ci95": [round(float(np.percentile(b, 2.5)), 3), round(float(np.percentile(b, 97.5)), 3)],
            "p_le_0": round(float(np.mean(b <= 0)), 4)}


def _gamma_block(sub: pd.DataFrame, n_boot: int, extra: Sequence[np.ndarray] = ()) -> Dict[str, Any]:
    z, d, y, g = sub["z_horn"].values, sub["d_model"].values, sub["_y"].values, sub["event_id"].values
    cols = [z, d] + [e for e in extra]

    def fn(idx):
        return _coef(np.column_stack([c[idx] for c in cols]), y[idx], 1)

    out = {"n": int(len(sub)), "gamma": round(fn(np.arange(len(y))), 3)}
    if n_boot and len(sub) >= 60:
        out.update(_ci(fn, len(y), g, n_boot))
    return out


def h4_checks(df: pd.DataFrame, regime_cut: float, n_boot: int) -> Dict[str, Any]:
    sub = draft_frame(df)
    sub["quarter"] = pd.to_datetime(sub["event_start"], unit="s").dt.to_period("Q").astype(str)
    out: Dict[str, Any] = {"n": int(len(sub))}
    out["draft_window_s_quantiles"] = dict(zip(["p5", "p25", "p50", "p75", "p95"],
                                               np.percentile(sub["draft_window_s"], [5, 25, 50, 75, 95]).round(0).tolist()))
    out["controls"] = {
        "base": _gamma_block(sub, n_boot),
        "plus_logit_model_predraft": _gamma_block(sub, n_boot, [logit(sub["p_model_predraft"].values)]),
        "plus_logit_price_predraft": _gamma_block(sub, n_boot, [logit(sub["pr_pre_draft"].values)]),
    }
    still = (np.abs(sub["pr_horn"].values - sub["pr_pre_draft"].values) < 0.005)
    out["stale_price"] = {"share_still_lt_0_5pp": round(float(still.mean()), 4),
                          "moved": _gamma_block(sub[~still], 0), "still": _gamma_block(sub[still], 0)}
    out["by_quarter"] = {q: _gamma_block(s, n_boot) for q, s in sub.groupby("quarter")}
    regimes = {}
    for name, s in {"before_cut": sub[sub["event_start"] < regime_cut], "since_cut": sub[sub["event_start"] >= regime_cut]}.items():
        med = float(s["volume_usd"].median()) if len(s) else float("nan")
        regimes[name] = {"volume_median_usd": round(med, 0), "all": _gamma_block(s, n_boot),
                         "vol_le_median": _gamma_block(s[s["volume_usd"] <= med], 0),
                         "vol_gt_median": _gamma_block(s[s["volume_usd"] > med], 0)}
    out["by_regime_volume"] = regimes
    out["trade_sim_half_split"] = _trade_sim(sub)
    return out


def _trade_sim(sub: pd.DataFrame, thresholds=(0.02, 0.03, 0.05, 0.08), costs=(0.0, 0.01, 0.02)) -> Dict[str, Any]:
    """γ ajustado na 1ª metade (tempo), aplicado na 2ª; entra no preço histórico do horn + custo por lado."""
    order = np.argsort(sub["start_time"].values)
    half = len(order) // 2
    tr, te = order[:half], order[half:]
    z, d, y = sub["z_horn"].values, sub["d_model"].values, sub["_y"].values
    m = LogisticRegression(C=1e4, max_iter=2000).fit(np.column_stack([z[tr], d[tr]]), y[tr])
    fair = m.predict_proba(np.column_stack([z[te], d[te]]))[:, 1]
    px, yt = sub["pr_horn"].values[te], y[te]
    res: Dict[str, Any] = {"gamma_train": round(float(m.coef_[0][1]), 3), "n_test": int(len(te))}
    for thr in thresholds:
        rad, dire = fair - px >= thr, px - fair >= thr
        row: Dict[str, Any] = {"n": int(rad.sum() + dire.sum())}
        for c in costs:
            pr, pd_ = px + c, (1 - px) + c
            pnl = np.concatenate([(yt[rad] - pr[rad]) / pr[rad], ((1 - yt[dire]) - pd_[dire]) / pd_[dire]])
            if len(pnl) > 1:
                row[f"roi_cost_{int(c * 100)}pp"] = round(float(pnl.mean()), 4)
                if c == 0:
                    row["roi_ci95_halfwidth"] = round(float(1.96 * pnl.std(ddof=1) / np.sqrt(len(pnl))), 4)
        res[f"edge_ge_{thr:.2f}"] = row
    return res


def _leak_flags(df: pd.DataFrame, g1: pd.DataFrame, hours: float) -> pd.Series:
    """Proxy de vazamento: algum dos times tem outro mapa LISTADO terminando entre a entrada e T0.

    Só enxerga mapas da Polymarket (o banco tem todos); é um limite inferior do vazamento real.
    """
    end = df["start_time"] + df["draft_window_s"].fillna(900) + df["duration"]
    ends = pd.concat([pd.DataFrame({"team": df["team_a"], "end": end, "event_id": df["event_id"]}),
                      pd.DataFrame({"team": df["team_b"], "end": end, "event_id": df["event_id"]})]).dropna()
    by_team = {t: s for t, s in ends.groupby("team")}

    def flag(r) -> bool:
        lo = r["event_start"] - hours * 3600
        for t in (r["team_a"], r["team_b"]):
            s = by_team.get(t)
            if s is not None and ((s["event_id"] != r["event_id"]) & (s["end"] > lo) & (s["end"] < r["event_start"])).any():
                return True
        return False

    return g1.apply(flag, axis=1)


def clv_checks(df: pd.DataFrame, regime_cut: float, n_boot: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    parts = {"before_cut": df[df["event_start"] < regime_cut], "since_cut": df[df["event_start"] >= regime_cut]}
    out["placebo_net_clv"] = {
        name: {entry: _slim_h1b(h1b_statistic(part, entry=entry, n_boot=n_boot, n_perm=200))
               for entry in ("open", "h24", "h6", "h1")}
        for name, part in parts.items()
    }
    g1 = df[df["game_number"] == 1].copy()
    place = {}
    for name, part in {"before_cut": g1[g1["event_start"] < regime_cut], "since_cut": g1[g1["event_start"] >= regime_cut]}.items():
        place[name] = {c: {"n": int(part[c].notna().sum()),
                           "share_within_0_5pp_of_50": round(float((np.abs(part[c].dropna() - 0.5) <= 0.005).mean()), 3),
                           "share_within_2pp_of_50": round(float((np.abs(part[c].dropna() - 0.5) <= 0.02).mean()), 3)}
                       for c in ("p_open", "p_h24", "p_h6", "p_h1", "p_t0") if c in part.columns}
    out["placeholder_prices"] = place
    leak = {}
    for entry, hours in (("open", 48), ("h24", 24), ("h6", 6)):
        g1["leak_proxy"] = _leak_flags(df, g1, hours)
        ent = clv_entries(g1, entry=entry).merge(g1[["event_id", "leak_proxy", "event_start"]], on="event_id", how="left")
        ent["regime"] = np.where(ent["event_start"] >= regime_cut, "since_cut", "before_cut")
        leak[entry] = {"share_g1_flagged": round(float(g1["leak_proxy"].mean()), 3),
                       "groups": {f"{rg}|leak={lk}": {"n": int(len(s)), "clv": round(float(s["clv"].mean()), 4),
                                                       "roi": round(float(s["roi"].mean()), 4)}
                                  for (rg, lk), s in ent.groupby(["regime", "leak_proxy"])}}
    out["leak_proxy"] = leak
    g1["quarter"] = pd.to_datetime(g1["event_start"], unit="s").dt.to_period("Q").astype(str)
    ent = clv_entries(g1).merge(g1[["event_id", "quarter"]], on="event_id", how="left")
    out["h6_raw_clv_by_quarter"] = {q: {"n": int(len(s)), "clv": round(float(s["clv"].mean()), 4),
                                        "roi": round(float(s["roi"].mean()), 4)} for q, s in ent.groupby("quarter")}
    return out


def _slim_h1b(r: Dict[str, Any]) -> Dict[str, Any]:
    if r.get("estimate") is None:
        return {"n": r.get("n", 0), "estimate": None}
    raw = r.get("raw_clv") or {}
    return {"n": r["n"], "raw_clv": raw.get("estimate"), "placebo_clv": r.get("placebo_mean_clv"),
            "net_clv": r["estimate"], "ci95": r["ci95"], "p_value": r["p_value"], "roi_at_entry": raw.get("roi_at_entry")}


def power_checks(df: pd.DataFrame, research: Dict[str, Any], h4: Dict[str, Any]) -> Dict[str, Any]:
    months = max((df["event_start"].max() - df["event_start"].min()) / (30.44 * 86400), 1.0)
    per_month = len(df) / months
    out: Dict[str, Any] = {"maps_per_month": round(per_month, 1)}
    prim = research.get("primary", {})
    h4p, h1b = prim.get("H4", {}), prim.get("H1b", {})
    if h4p.get("ci95") and h4p.get("n"):
        se_full = (h4p["ci95"][1] - h4p["ci95"][0]) / 3.92
        recent = h4["by_regime_volume"]["since_cut"]["all"]["gamma"]
        out["H4"] = {}
        for label, eff in (("exploration_estimate", h4p["estimate"]), ("second_half_like", 0.35), ("since_cut", recent)):
            if eff is None or not np.isfinite(eff) or eff <= 0:
                out["H4"][label] = {"effect": eff, "maps_needed": None, "power_at_300": None}
                continue
            n_need = h4p["n"] * (se_full / (eff / Z_POWER)) ** 2
            se300 = se_full * np.sqrt(h4p["n"] / 300)
            out["H4"][label] = {"effect": round(float(eff), 3), "maps_needed": int(n_need),
                                "months_needed": round(n_need / per_month, 1),
                                "power_at_300": round(float(1 - norm.cdf(1.645 - eff / se300)), 2)}
    if h1b.get("ci95") and h1b.get("n"):
        se = (h1b["ci95"][1] - h1b["ci95"][0]) / 3.92
        sd_entry = se * np.sqrt(h1b["n"])
        entry_rate = h1b["n"] / max(len(df), 1)
        out["H1b"] = {"entries_per_map": round(entry_rate, 3)}
        for label, eff in (("exploration_estimate", h1b["estimate"]), ("since_cut_net", 0.0129), ("liquid_recent", 0.0035)):
            n_ent = (Z_POWER * sd_entry / eff) ** 2
            se300 = sd_entry / np.sqrt(300 * entry_rate)
            out["H1b"][label] = {"effect": eff, "entries_needed": int(n_ent), "maps_needed": int(n_ent / entry_rate),
                                 "months_needed": round(n_ent / entry_rate / per_month, 1),
                                 "power_at_300": round(float(1 - norm.cdf(1.645 - eff / se300)), 2)}
    return out


def _mean_ci(x, groups, n_boot: int, seed: int = 5) -> Dict[str, Any]:
    x = np.asarray(x, dtype=float)
    out: Dict[str, Any] = {"n": int(len(x)), "mean": round(float(np.mean(x)), 4) if len(x) else None}
    if n_boot and len(x) >= 30:
        b = np.asarray(cluster_bootstrap(lambda i: float(np.mean(x[i])), len(x), groups, n_boot, seed), dtype=float)
        out["ci95"] = [round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)]
    return out


def _team_popularity(df: pd.DataFrame, min_events: int = 3) -> Dict[str, np.ndarray]:
    """Popularidade = volume mediano do time em OUTROS eventos (evita usar o próprio resultado)."""
    rows = pd.concat([df[["event_id", "team_a", "volume_usd"]].rename(columns={"team_a": "team"}),
                      df[["event_id", "team_b", "volume_usd"]].rename(columns={"team_b": "team"})])
    per_event = rows.groupby(["team", "event_id"])["volume_usd"].median()
    by_team = {t: s.droplevel(0) for t, s in per_event.groupby(level=0)}

    def pop(team, event):
        s = by_team.get(team)
        if s is None:
            return np.nan
        s = s[s.index != event]
        return float(s.median()) if len(s) >= min_events else np.nan

    return {"a": np.array([pop(t, e) for t, e in zip(df["team_a"], df["event_id"])]),
            "b": np.array([pop(t, e) for t, e in zip(df["team_b"], df["event_id"])])}


def premise_checks(df: pd.DataFrame, regime_cut: float, n_boot: int) -> Dict[str, Any]:
    """Premissas do raciocínio, testáveis com o CSV de exploração (pós-hoc, só descritivas)."""
    out: Dict[str, Any] = {}
    recent = (df["event_start"] >= regime_cut).values
    regimes = {"before_cut": ~recent, "since_cut": recent}

    # (a) viés de time popular: resultado − preço T0 do time mais popular
    pop = _team_popularity(df)
    ok = np.isfinite(pop["a"]) & np.isfinite(pop["b"]) & df["p_t0"].notna().values
    a_pop = pop["a"] > pop["b"]
    resid = np.where(a_pop, df["a_won"] - df["p_t0"], (1 - df["a_won"]) - (1 - df["p_t0"]))
    out["popular_team_bias"] = {name: _mean_ci(resid[ok & m], df["event_id"].values[ok & m], n_boot)
                                for name, m in {"all": np.ones(len(df), bool), **regimes}.items()}

    # (b) favorito-zebra: resultado − preço T0 do favorito, por faixa de preço
    fav_lb: Dict[str, Any] = {}
    for name, m in regimes.items():
        s = df[m & df["p_t0"].notna().values]
        fav = np.where(s["p_t0"] >= 0.5, s["a_won"] - s["p_t0"], (1 - s["a_won"]) - (1 - s["p_t0"]))
        pf = np.maximum(s["p_t0"], 1 - s["p_t0"]).values
        fav_lb[name] = {f"{lo:.2f}-{hi:.2f}": _mean_ci(fav[(pf >= lo) & (pf < hi)],
                                                       s["event_id"].values[(pf >= lo) & (pf < hi)], n_boot)
                        for lo, hi in ((0.5, 0.65), (0.65, 0.8), (0.8, 1.0))}
    out["favorite_longshot"] = fav_lb

    # (c) log-loss por tercil de volume no regime atual: volume_usd inclui in-play e depende do resultado
    r = df[recent & df["p_market"].notna().values & df["p_model"].notna().values]
    vol_ll: Dict[str, Any] = {}
    if len(r) >= 30:
        q = r["volume_usd"].quantile([1 / 3, 2 / 3]).values
        for name, m in {"low": r["volume_usd"] <= q[0], "mid": (r["volume_usd"] > q[0]) & (r["volume_usd"] <= q[1]),
                        "high": r["volume_usd"] > q[1]}.items():
            s = r[m]
            vol_ll[name] = {"n": int(len(s)), "volume_max_usd": round(float(s["volume_usd"].max()), 0),
                            "ll_market": round(float(row_log_loss(s["y"].values, s["p_market"].values).mean()), 4),
                            "ll_model": round(float(row_log_loss(s["y"].values, s["p_model"].values).mean()), 4)}
        vol_ll["n_below_100k_usd"] = int((r["volume_usd"] < 1e5).sum())
    out["since_cut_ll_by_volume_tercile"] = vol_ll

    # (d) taxa de taker vs. CLV bruto em T−6h (entradas do H1b)
    g1 = df[df["game_number"] == 1]
    ent = clv_entries(g1).merge(g1[["event_id", "event_start"]], on="event_id", how="left")
    ent["fee"] = TAKER_FEE_RATE * ent["entry_price"] * (1 - ent["entry_price"])
    out["taker_fee_vs_clv_h6"] = {
        name: {"n": int(len(s)), "raw_clv_pp": round(float(s["clv"].mean() * 100), 2),
               "mean_taker_fee_pp": round(float(s["fee"].mean() * 100), 2),
               "clv_minus_fee_pp": round(float((s["clv"] - s["fee"]).mean() * 100), 2)}
        for name, s in {"before_cut": ent[ent["event_start"] < regime_cut],
                        "since_cut": ent[ent["event_start"] >= regime_cut]}.items() if len(s)
    }

    # (e) regra seletiva: modelo mais extremo que o mercado no mesmo lado vs. modelo na zebra
    lm, lp = logit(df["p_model"].values), logit(df["p_market"].values)
    same = np.sign(lm) == np.sign(lp)
    rules = {"model_more_extreme_same_side": same & (np.abs(lm) > np.abs(lp) + SELECTIVE_LOGIT_GAP),
             "model_on_underdog": ~same & (np.abs(lm - lp) > SELECTIVE_LOGIT_GAP)}
    sel: Dict[str, Any] = {}
    for rule, mask in rules.items():
        for name, m in regimes.items():
            k = mask & m & np.isfinite(lm) & np.isfinite(lp)
            side = lm[k] > 0
            won = np.where(side, df["y"].values[k], 1 - df["y"].values[k])
            price = np.where(side, df["p_market"].values[k], 1 - df["p_market"].values[k])
            sel[f"{rule}|{name}"] = _mean_ci(won - price, df["event_id"].values[k], n_boot)
    out["selective_rule_outcome_minus_price"] = sel

    # (f) quanto o mercado acompanha o movimento de draft do modelo, por regime
    sub = draft_frame(df)
    rec = (sub["event_start"] >= regime_cut).values
    beta: Dict[str, Any] = {}
    for name, m in {"before_cut": ~rec, "since_cut": rec}.items():
        x, d = sub["d_model"].values[m], sub["d_market"].values[m]
        if len(x) >= 30:
            xc = x - x.mean()
            beta[name] = {"n": int(len(x)), "beta_market_on_model": round(float(np.dot(xc, d - d.mean()) / np.dot(xc, xc)), 3),
                          "sd_market_move_logit": round(float(d.std()), 3), "corr": round(float(np.corrcoef(x, d)[0, 1]), 3)}
    out["draft_beta"] = beta
    return out


def main(argv=None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser(description="Robustez pós-hoc das candidatas H1b/H4 (só exploração)")
    ap.add_argument("--pairs", default=os.path.join("reports", "market_model_pairs.csv"))
    ap.add_argument("--research", default=os.path.join("reports", "research", "research_exploration.json"))
    ap.add_argument("--out", default=os.path.join("reports", "research", "robustness_exploration.json"))
    ap.add_argument("--regime-cut", default="2026-07-01", help="data (UTC) que separa os regimes de liquidez")
    ap.add_argument("--n-boot", type=int, default=400)
    args = ap.parse_args(argv)

    df = pd.read_csv(args.pairs)
    df, holdout = split_exploration_holdout(df, ts_col="start_time")
    research = {}
    if os.path.exists(args.research):
        with open(args.research, "r", encoding="utf-8") as f:
            research = json.load(f)
    cut = pd.Timestamp(args.regime_cut, tz="UTC").timestamp()
    df["quarter"] = pd.to_datetime(df["event_start"], unit="s").dt.to_period("Q").astype(str)
    result: Dict[str, Any] = {
        "note": "pós-hoc, NÃO pré-registrado: serve para decidir o próximo passo, não para confirmar hipóteses",
        "n_maps": int(len(df)), "n_holdout_rows_ignored": int(len(holdout)), "regime_cut": args.regime_cut,
        "maps_and_volume_by_quarter": {q: {"n": int(len(s)), "volume_median_usd": round(float(s["volume_usd"].median()), 0)}
                                       for q, s in df.groupby("quarter")},
    }
    result["h4"] = h4_checks(df, cut, args.n_boot)
    result["clv"] = clv_checks(df, cut, args.n_boot)
    result["power"] = power_checks(df, research, result["h4"])
    result["premises"] = premise_checks(df, cut, args.n_boot)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=1, ensure_ascii=False))
    return result


if __name__ == "__main__":
    main()
