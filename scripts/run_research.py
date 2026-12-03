"""Orquestrador da pesquisa E1–E9 (T20) — roda as hipóteses pré-registradas e os diagnósticos.

Plano e hipóteses: ``docs/PLANO_PESQUISA_E1_E9.md`` · passo a passo: ``docs/RUNBOOK_VALIDACAO_PESQUISA.md``.

Fases:
* ``exploration`` (padrão): dados com ``start_time`` < 2026-12-03; roda as 7 hipóteses primárias,
  aplica Holm e marca as candidatas. Grava ``research_exploration.json`` e ``RESUMO_exploration.md``.
* ``confirmation``: só dados ≥ 2026-12-03 e só as candidatas da exploração (lidas do JSON acima);
  confirma se mesma direção e p < 0,05.
* ``all``: tudo junto (apenas descritivo — nunca usar para decidir).

Uso:
    python scripts/run_research.py [--pairs reports/market_model_pairs.csv] [--series reports/series_pairs.csv]
        [--phase exploration|confirmation|all] [--out-dir reports/research] [--n-boot 2000] [--db data/x.db]
    python scripts/run_research.py --synthetic      # smoke test sem rede e sem banco
"""

import argparse
from datetime import datetime, timezone
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.model.market_residual import confidence_from_rd, fit_market_blend  # noqa: E402
from src.research import clv, diagnostics, draft_reaction, roster_patch, series_coherence  # noqa: E402
from src.research.match_context import attach_context, build_match_context, standin_indicator  # noqa: E402
from src.research.preregistration import (  # noqa: E402
    HOLDOUT_START, PRIMARY_HYPOTHESES, apply_holm, candidate_ids, confirmation_verdict, phase_frame,
)
from src.research.stats import logit  # noqa: E402


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


# ------------------------------------------------------------------------ dados

def load_inputs(args) -> Tuple[pd.DataFrame, pd.DataFrame, List[Dict[str, Any]]]:
    if args.synthetic:
        from src.evaluation.synthetic import generate_pro_scene
        from src.model.walk_forward import oos_predictions_multi
        from src.research.synthetic_pairs import build_synthetic_pairs

        matches = generate_pro_scene(n_days=args.synthetic_days, matches_per_day=10, seed=11)
        preds = oos_predictions_multi(matches, models=("pro_lr_full", "pro_lr_predraft"), min_train=300)
        pairs, series = build_synthetic_pairs(matches, preds)
        return pairs, series, matches

    from src.features.pro_dataset import load_pro_matches

    pairs = pd.read_csv(args.pairs)
    series = pd.read_csv(args.series) if args.series and os.path.exists(args.series) else pd.DataFrame()
    matches = load_pro_matches(db_path=args.db) if not args.no_context else []
    return pairs, series, matches


def with_context(pairs: pd.DataFrame, matches: List[Dict[str, Any]]) -> pd.DataFrame:
    if not matches:
        return pairs
    return attach_context(pairs, build_match_context(matches))


# ------------------------------------------------------------------ hipóteses

def h6_blend(df: pd.DataFrame, n_boot: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    need = {"p_market", "p_model", "y", "max_rd"}
    if not need.issubset(df.columns):
        return {"estimate": None, "p_value": None, "reason": "sem contexto (max_rd)"}, {}
    conf = confidence_from_rd(pd.to_numeric(df["max_rd"], errors="coerce").values)
    # Confiança padronizada (z-score na amostra): sem isso a interação é quase colinear com
    # logit(p_model) — a maioria dos times com mercado é bem conhecida e a confiança varia pouco — e o
    # IC do coeficiente explode. O coeficiente lê-se como "peso extra do modelo por 1 desvio de
    # confiança". Pré-registrado assim (docs/PLANO_PESQUISA_E1_E9.md, H6).
    sd = float(np.nanstd(conf))
    conf_z = (conf - np.nanmean(conf)) / sd if sd > 0 else np.zeros_like(conf)
    extra = {
        "model_x_conf": logit(df["p_model"].values) * conf_z,
        "standin": standin_indicator(df),
    }
    res = fit_market_blend(df["p_market"].values, df["p_model"].values, df["y"].values, n_boot=n_boot,
                           extra=extra, groups=df["event_id"].values if "event_id" in df.columns else None)
    coef = (res.get("extra_coefs") or {}).get("model_x_conf")
    if not coef:
        return {"estimate": None, "p_value": None, "reason": res.get("reason"), "n": res.get("n")}, res
    return {"estimate": coef["coef"], "ci95": coef["ci95"], "p_value": coef["p_greater"],
            "alternative": "greater", "n": res.get("n")}, res


def run_primary(df: pd.DataFrame, series: pd.DataFrame, n_boot: int,
                only: Optional[List[str]] = None) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    extras: Dict[str, Any] = {}
    out: Dict[str, Dict[str, Any]] = {}

    def want(hid: str) -> bool:
        return only is None or hid in only

    if want("H1"):
        out["H1"] = clv.h1_statistic(df, n_boot=n_boot)
    if want("H1b"):
        out["H1b"] = clv.h1b_statistic(df, n_boot=n_boot)
    if want("H3"):
        out["H3"] = roster_patch.h3_standin_test(df, price_col="p_market", n_boot=n_boot)
    if want("H4"):
        out["H4"] = draft_reaction.h4_draft_test(df, n_boot=min(n_boot, 1000))
    if want("H6"):
        out["H6"], extras["blend_extended"] = h6_blend(df, min(n_boot, 1000))
    if want("H7"):
        out["H7"] = series_coherence.h7_series_test(series, n_boot=min(n_boot, 1000))
    if want("H8"):
        out["H8"] = roster_patch.h8_patch_window_test(df, n_boot=n_boot)
    return out, extras


def run_secondary(df: pd.DataFrame, n_boot: int) -> Dict[str, Any]:
    sec: Dict[str, Any] = {}
    sec["diagnostics"] = diagnostics.run_all(df, n_boot=min(n_boot, 1000))
    sec["e1_horizons"] = clv.horizon_table(df, n_boot=min(n_boot, 1000))
    sec["e1_clv_grid"] = clv.clv_grid(df, n_boot=300)
    sec["e3_recent_core_change"] = roster_patch.recent_core_change(df)
    sec["e3_standin_at_h6"] = roster_patch.h3_standin_test(df, price_col="pr_h6", n_boot=500) if "pr_h6" in df.columns else None
    sec["e4_sensitivity"] = draft_reaction.h4_sensitivity(df, n_boot=300)
    if {"p_market", "p_model", "y"}.issubset(df.columns) and len(df) >= 100:
        sec["blend_base"] = fit_market_blend(df["p_market"].values, df["p_model"].values, df["y"].values,
                                             n_boot=min(n_boot, 1000),
                                             groups=df["event_id"].values if "event_id" in df.columns else None)
        if "p_model_pairs" in df.columns and df["p_model_pairs"].notna().sum() >= 100:
            sub = df[df["p_model_pairs"].notna()]
            sec["e9_blend_pairs"] = fit_market_blend(sub["p_market"].values, sub["p_model_pairs"].values,
                                                     sub["y"].values, n_boot=min(n_boot, 1000),
                                                     groups=sub["event_id"].values)
    return sec


# ---------------------------------------------------------------------- resumo

def _fmt(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:+.4f}" if abs(v) < 10 else f"{v:.1f}"
    if isinstance(v, list):
        return "[" + "; ".join(_fmt(x) for x in v) + "]"
    return str(v)


def summary_markdown(phase: str, report: Dict[str, Any]) -> str:
    lines = [f"# Pesquisa E1–E9 — resumo da fase `{phase}`", "",
             f"Gerado em {report['generated_at']} · mapas: {report['n_maps']} · séries: {report['n_series']} · "
             f"corte do holdout: {HOLDOUT_START}", ""]
    if report.get("synthetic"):
        lines += ["> **Dados sintéticos** — smoke test do pipeline; não é evidência sobre o mercado real.", ""]
    lines += ["## Hipóteses primárias", "",
              "| ID | Estatística | IC95 | p | p Holm | n | Status |", "|---|---|---|---|---|---|---|"]
    for h in PRIMARY_HYPOTHESES:
        r = report["primary"].get(h.hid)
        if r is None:
            continue
        lines.append(f"| {h.hid} | {_fmt(r.get('estimate'))} | {_fmt(r.get('ci95'))} | {_fmt(r.get('p_value'))} | "
                     f"{_fmt(r.get('p_holm'))} | {r.get('n', '—')} | {r.get('status') or r.get('reason') or ''} |")
    if report.get("verdict"):
        lines += ["", "## Confirmação", "", "| ID | Exploração | Confirmação | p | Confirmada |", "|---|---|---|---|---|"]
        for hid, v in report["verdict"].items():
            lines.append(f"| {hid} | {_fmt(v['exploration_estimate'])} | {_fmt(v['confirmation_estimate'])} | "
                         f"{_fmt(v['confirmation_p'])} | {'sim' if v['confirmed'] else 'não'} |")
    sec = report.get("secondary") or {}
    ov = (sec.get("diagnostics") or {}).get("overall") or {}
    if ov.get("market"):
        lines += ["", "## Diagnóstico geral", "",
                  f"* Log-loss mercado {ov['market']['log_loss']} vs modelo {ov['model']['log_loss']}; "
                  f"ΔLL {_fmt(ov['delta_ll_model_minus_market'].get('estimate'))} "
                  f"IC {_fmt(ov['delta_ll_model_minus_market'].get('ci95'))}"]
    hz = (sec.get("e1_horizons") or {}).get("horizons") or {}
    if hz:
        lines += ["", "## E1 — log-loss por horizonte (G1, modelo pré-draft)", "",
                  "| Horizonte | n | LL preço | LL modelo | ΔLL | IC95 |", "|---|---|---|---|---|---|"]
        for h, r in hz.items():
            lines.append(f"| {h} | {r.get('n')} | {_fmt(r.get('ll_price'))} | {_fmt(r.get('ll_model'))} | "
                         f"{_fmt(r.get('estimate'))} | {_fmt(r.get('ci95'))} |")
    lines += ["", "Detalhes completos no JSON da mesma fase.", ""]
    return "\n".join(lines)


# ------------------------------------------------------------------------ main

def main(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    parser = argparse.ArgumentParser(description="Pesquisa E1–E9: hipóteses pré-registradas + diagnósticos")
    parser.add_argument("--pairs", default=os.path.join("reports", "market_model_pairs.csv"))
    parser.add_argument("--series", default=os.path.join("reports", "series_pairs.csv"))
    parser.add_argument("--phase", choices=["exploration", "confirmation", "all"], default="exploration")
    parser.add_argument("--out-dir", default=os.path.join("reports", "research"))
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--db", default=None, help="Caminho do SQLite (default: Config.SQLITE_PATH)")
    parser.add_argument("--no-context", action="store_true", help="Não carrega o banco (pula E3/E6/E8)")
    parser.add_argument("--synthetic", action="store_true", help="Smoke test com cenário sintético")
    parser.add_argument("--synthetic-days", type=int, default=200)
    args = parser.parse_args(argv)

    pairs, series, matches = load_inputs(args)
    pairs = with_context(pairs, matches)
    if "start_time" in pairs.columns:
        pairs = pairs.sort_values("start_time").reset_index(drop=True)
    phase = "all" if args.synthetic else args.phase
    df = phase_frame(pairs, phase, "start_time")
    sdf = phase_frame(series, phase, "event_start") if not series.empty else series

    report: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "phase": phase, "synthetic": bool(args.synthetic), "holdout_start": HOLDOUT_START,
        "n_maps": int(len(df)), "n_series": int(len(sdf)),
    }
    os.makedirs(args.out_dir, exist_ok=True)

    if phase == "confirmation":
        exp_path = os.path.join(args.out_dir, "research_exploration.json")
        if not os.path.exists(exp_path):
            raise SystemExit("Rode a fase exploration antes (falta research_exploration.json).")
        with open(exp_path, "r", encoding="utf-8") as f:
            exploration = json.load(f)["primary"]
        cands = candidate_ids(exploration)
        report["candidates"] = cands
        primary, extras = run_primary(df, sdf, args.n_boot, only=cands) if cands else ({}, {})
        report["primary"] = primary
        report["verdict"] = confirmation_verdict(exploration, primary)
    else:
        primary, extras = run_primary(df, sdf, args.n_boot)
        report["primary"] = apply_holm(primary)
        report["secondary"] = run_secondary(df, args.n_boot)
    report["extras"] = extras

    report = _jsonable(report)
    tag = "synthetic" if args.synthetic else phase
    with open(os.path.join(args.out_dir, f"research_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    with open(os.path.join(args.out_dir, f"RESUMO_{tag}.md"), "w", encoding="utf-8") as f:
        f.write(summary_markdown(tag, report))
    print(summary_markdown(tag, report))
    return report


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
