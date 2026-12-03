"""Avaliação walk-forward pro-only (Fase 2) e tuning do Glicko por log-loss prequencial.

Por que walk-forward: o split antigo (um único corte por patch) mede uma janela pequena e
mistura pubs na avaliação. Aqui cada dobra mensal treina com TODO o passado (pro+community) e
avalia só partidas ``pro`` do mês seguinte, como o modelo é usado em produção. As features são
past-only (expanding), então podem ser calculadas uma vez para a série inteira.

Modelos comparados:
* ``glicko_only``   — probabilidade do Glicko (time+roster), sem treino;
* ``elo_legacy_lr`` — LR sobre as 6 features do Elo antigo (baseline do modelo atual);
* ``pro_lr_dense``  — LR sobre as features densas pro;
* ``pro_lr_full``   — densas + heróis simétricos;
* ``pro_hgb``       — HistGradientBoosting sobre as densas;
* ``pro_lr_predraft`` — só features conhecidas antes do draft (E1/E4: comparar com preços de abertura);
* ``pro_lr_pairs``  — densas + sinergias/counters de heróis + heróis (E9, opcional).

Pesquisa E5 (``docs/TASKS_PESQUISA_T10_T20.md``, T15): ``--eval-teams-from`` e ``--eval-tier`` restringem a
avaliação ao subconjunto "tipo Polymarket"; ``--premium-weight`` aumenta o peso de treino das ligas premium.

Uso:
    python -m src.model.walk_forward [--min-train 500] [--tune-glicko] [--glicko-grid extended]
        [--eval-teams-from reports/market_model_pairs.csv] [--eval-tier premium] [--premium-weight 2]
        [--with-hero-pairs] [--out reports/walk_forward.json]
"""

import argparse
from datetime import datetime, timezone
import itertools
import json
import logging
import os
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from ..features.elo_features import EloTracker
from ..features.pro_dataset import load_pro_matches
from ..features.pro_features import BASE_DENSE_FEATURES, PREDRAFT_FEATURE_IDX, ProFeatureBuilder
from ..features.ratings import GlickoTracker
from .pro_model import ProWinModel, sample_weights

logger = logging.getLogger(__name__)

EPS = 1e-6


# ----------------------------------------------------------------------- métricas

def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            total += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return float(total)


def reliability(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> List[Dict[str, float]]:
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    out = []
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            out.append({"bin": f"{bins[b]:.1f}-{bins[b + 1]:.1f}", "n": int(mask.sum()),
                        "pred": round(float(p[mask].mean()), 4), "obs": round(float(y[mask].mean()), 4)})
    return out


def tail_calibration(y: np.ndarray, p: np.ndarray, threshold: float = 0.3) -> Dict[str, Any]:
    """Calibração nas caudas (onde as apostas long-shot aconteciam)."""
    out: Dict[str, Any] = {}
    for name, mask in (("low", p < threshold), ("high", p > 1 - threshold)):
        out[name] = {
            "n": int(mask.sum()),
            "pred": round(float(p[mask].mean()), 4) if mask.any() else None,
            "obs": round(float(y[mask].mean()), 4) if mask.any() else None,
        }
    return out


def metric_summary(y: np.ndarray, p: np.ndarray) -> Dict[str, Any]:
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    res: Dict[str, Any] = {
        "n": int(len(y)),
        "log_loss": round(log_loss(y, p), 5),
        "brier": round(brier(y, p), 5),
        "ece": round(ece(y, p), 5),
        "tails": tail_calibration(y, p),
        "pred_std": round(float(np.std(p)), 4),
    }
    res["auc"] = round(float(roc_auc_score(y, p)), 5) if len(np.unique(y)) > 1 else None
    return res


# ------------------------------------------------------------------------ dobras

def month_key(ts: Optional[int]) -> str:
    return datetime.fromtimestamp(int(ts or 0), tz=timezone.utc).strftime("%Y-%m")


def monthly_folds(
    matches: Sequence[Dict[str, Any]],
    min_train: int = 500,
    eval_datasets: Sequence[str] = ("pro",),
    min_test: int = 20,
    eval_mask: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    """Lista de dobras {month, train_idx (tudo antes do mês), test_idx (pro do mês)}.

    ``eval_mask`` (opcional, E5) restringe as partidas avaliadas; o treino continua com todo o passado.
    """
    months: Dict[str, List[int]] = {}
    for i, m in enumerate(matches):
        months.setdefault(month_key(m.get("start_time")), []).append(i)
    folds = []
    for month in sorted(months):
        idx = months[month]
        first = idx[0]
        if first < min_train:
            continue
        test = [i for i in idx if matches[i].get("dataset") in eval_datasets
                and (eval_mask is None or bool(eval_mask[i]))]
        if len(test) < min_test:
            continue
        folds.append({"month": month, "train_idx": np.arange(first), "test_idx": np.array(test)})
    return folds


# ------------------------------------------------------------------------ modelos

def _lr_factory(X: np.ndarray):
    def fit_predict(tr, te, y, w):
        sc = StandardScaler().fit(X[tr])
        lr = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X[tr]), y[tr], sample_weight=w[tr])
        return lr.predict_proba(sc.transform(X[te]))[:, 1]
    return fit_predict


def _pro_factory(X_dense: np.ndarray, X_hero: Optional[np.ndarray], **cfg):
    def fit_predict(tr, te, y, w):
        model = ProWinModel(**cfg).fit(X_dense[tr], None if X_hero is None else X_hero[tr], y[tr], sample_weight=w[tr])
        return model.predict_proba(X_dense[te], None if X_hero is None else X_hero[te])
    return fit_predict


def build_model_suite(
    matches: Sequence[Dict[str, Any]],
    glicko_params: Optional[Dict[str, Any]] = None,
    include_hgb: bool = True,
    include_pairs: bool = False,
    include_elo: bool = True,
) -> Dict[str, Callable]:
    """Calcula as features expanding uma vez e devolve fábricas ``fit_predict(tr, te, y, w)``."""
    glicko_params = dict(glicko_params or {})
    builder = ProFeatureBuilder(glicko=GlickoTracker(**glicko_params), use_hero_pairs=include_pairs)
    X_all, X_hero = builder.compute_expanding(matches)
    n_base = len(BASE_DENSE_FEATURES)
    X_dense = X_all[:, :n_base]
    X_pre = X_dense[:, list(PREDRAFT_FEATURE_IDX)]
    glicko_prob = 1.0 / (1.0 + np.exp(-(0.5 * X_dense[:, 1] + 0.5 * X_dense[:, 3])))

    suite: Dict[str, Callable] = {
        "glicko_only": lambda tr, te, y, w: glicko_prob[te],
        "pro_lr_dense": _pro_factory(X_dense, None, model_type="lr", use_heroes=False),
        "pro_lr_full": _pro_factory(X_dense, X_hero, model_type="lr", use_heroes=True),
        "pro_lr_predraft": _pro_factory(X_pre, None, model_type="lr", use_heroes=False),
    }
    if include_elo:
        suite["elo_legacy_lr"] = _lr_factory(EloTracker().compute_expanding_features(matches))
    if include_hgb:
        suite["pro_hgb"] = _pro_factory(X_dense, None, model_type="hgb", use_heroes=False)
    if include_pairs:
        suite["pro_lr_pairs"] = _pro_factory(X_all, X_hero, model_type="lr", use_heroes=True)
    return suite


def run_walk_forward(
    matches: Sequence[Dict[str, Any]],
    min_train: int = 500,
    glicko_params: Optional[Dict[str, Any]] = None,
    include_hgb: bool = True,
    models: Optional[Sequence[str]] = None,
    eval_mask: Optional[np.ndarray] = None,
    premium_weight: float = 1.0,
    include_pairs: bool = False,
) -> Dict[str, Any]:
    matches = list(matches)
    y = np.array([1 if m["radiant_win"] else 0 for m in matches], dtype=np.float64)
    w = sample_weights(matches, premium_weight=premium_weight)
    folds = monthly_folds(matches, min_train=min_train, eval_mask=eval_mask)
    if not folds:
        raise ValueError("Nenhuma dobra válida (dados insuficientes para walk-forward).")
    suite = build_model_suite(matches, glicko_params, include_hgb=include_hgb, include_pairs=include_pairs)
    if models:
        suite = {k: v for k, v in suite.items() if k in models}

    preds: Dict[str, List[np.ndarray]] = {k: [] for k in suite}
    ys: List[np.ndarray] = []
    per_fold: List[Dict[str, Any]] = []
    for fold in folds:
        tr, te = fold["train_idx"], fold["test_idx"]
        ys.append(y[te])
        row: Dict[str, Any] = {"month": fold["month"], "n_train": int(len(tr)), "n_test": int(len(te))}
        for name, fit_predict in suite.items():
            p = np.asarray(fit_predict(tr, te, y, w), dtype=np.float64)
            preds[name].append(p)
            row[name] = round(log_loss(y[te], p), 4)
        per_fold.append(row)

    y_all = np.concatenate(ys)
    summary = {}
    for name in suite:
        p_all = np.concatenate(preds[name])
        summary[name] = metric_summary(y_all, p_all)
        summary[name]["reliability"] = reliability(y_all, p_all)
    baseline = "elo_legacy_lr" if "elo_legacy_lr" in summary else None
    if baseline:
        for name in summary:
            summary[name]["delta_log_loss_vs_elo"] = round(summary[name]["log_loss"] - summary[baseline]["log_loss"], 5)
    best = min(summary, key=lambda k: summary[k]["log_loss"])
    return {
        "n_matches": len(matches),
        "n_folds": len(folds),
        "n_eval": int(len(y_all)),
        "base_rate": round(float(y_all.mean()), 4),
        "eval_filtered": eval_mask is not None,
        "premium_weight": premium_weight,
        "summary": summary,
        "per_fold": per_fold,
        "best_model": best,
    }


def oos_predictions_multi(
    matches: Sequence[Dict[str, Any]],
    models: Sequence[str] = ("pro_lr_full",),
    min_train: int = 500,
    glicko_params: Optional[Dict[str, Any]] = None,
    premium_weight: float = 1.0,
) -> Dict[str, np.ndarray]:
    """Previsões estritamente fora da amostra de vários modelos, com as features calculadas uma vez.

    Avalia todas as partidas do mês (não só ``pro``), para casar com mercados de qualquer liga.
    """
    matches = list(matches)
    y = np.array([1 if m["radiant_win"] else 0 for m in matches], dtype=np.float64)
    w = sample_weights(matches, premium_weight=premium_weight)
    suite = build_model_suite(
        matches, glicko_params,
        include_hgb="pro_hgb" in models,
        include_pairs="pro_lr_pairs" in models,
        include_elo="elo_legacy_lr" in models,
    )
    missing = [m for m in models if m not in suite]
    if missing:
        raise ValueError(f"Modelos desconhecidos: {missing}")
    out = {name: np.full(len(matches), np.nan) for name in models}
    for fold in monthly_folds(matches, min_train=min_train, eval_datasets=("pro", "community"), min_test=1):
        te = fold["test_idx"]
        for name in models:
            out[name][te] = suite[name](fold["train_idx"], te, y, w)
    return out


def oos_predictions(
    matches: Sequence[Dict[str, Any]],
    model: str = "pro_lr_full",
    min_train: int = 500,
    glicko_params: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """Previsão estritamente fora da amostra para cada partida (NaN antes da primeira dobra)."""
    return oos_predictions_multi(matches, models=(model,), min_train=min_train, glicko_params=glicko_params)[model]


def eval_mask_from_pairs(
    matches: Sequence[Dict[str, Any]],
    pairs_csv: Optional[str] = None,
    tier: Optional[str] = None,
    mode: str = "both",
) -> Optional[np.ndarray]:
    """Máscara E5: partidas entre times que aparecem em mercados (``mode='both'|'any'``) e/ou de um tier."""
    if not pairs_csv and not tier:
        return None
    mask = np.ones(len(matches), dtype=bool)
    if pairs_csv:
        import pandas as pd

        ids = set(pd.read_csv(pairs_csv, usecols=["match_id"])["match_id"].astype(int))
        teams = set()
        for m in matches:
            if int(m["match_id"]) in ids:
                teams.update(t for t in (m.get("radiant_team_id"), m.get("dire_team_id")) if t)
        both = np.array([(m.get("radiant_team_id") in teams) and (m.get("dire_team_id") in teams) for m in matches])
        anyt = np.array([(m.get("radiant_team_id") in teams) or (m.get("dire_team_id") in teams) for m in matches])
        mask &= both if mode == "both" else anyt
    if tier:
        mask &= np.array([str(m.get("league_tier") or "").lower() == tier.lower() for m in matches])
    return mask


# ------------------------------------------------------------------- tuning Glicko

DEFAULT_GLICKO_GRID = {
    "rd_growth_per_day": [5.0, 15.0, 30.0],
    "init_rd": [250.0, 350.0],
    "default_prior": [1400.0, 1450.0, 1500.0],
}

# E8: inclui o salto de incerteza na troca de patch (prior default_prior foi indiferente no real)
EXTENDED_GLICKO_GRID = {
    "rd_growth_per_day": [3.0, 5.0, 8.0, 15.0],
    "init_rd": [250.0, 350.0],
    "patch_rd_bump": [0.0, 50.0, 100.0],
}


def tune_glicko(
    matches: Sequence[Dict[str, Any]],
    grid: Optional[Dict[str, Sequence[float]]] = None,
    eval_datasets: Sequence[str] = ("pro",),
    burn_in: int = 300,
) -> Dict[str, Any]:
    """Grid search por log-loss prequencial (cada partida prevista só com o passado)."""
    grid = grid or DEFAULT_GLICKO_GRID
    matches = list(matches)
    y = np.array([1 if m["radiant_win"] else 0 for m in matches], dtype=np.float64)
    mask = np.array([m.get("dataset") in eval_datasets for m in matches]) & (np.arange(len(matches)) >= burn_in)
    keys = list(grid.keys())
    results = []
    for values in itertools.product(*(grid[k] for k in keys)):
        params = dict(zip(keys, values))
        p = GlickoTracker(**params).prequential_probabilities(matches)
        results.append({"params": params, "log_loss": round(log_loss(y[mask], p[mask]), 5)})
    results.sort(key=lambda r: r["log_loss"])
    return {"best": results[0], "results": results, "n_eval": int(mask.sum())}


def main():
    from ..logger import setup_logging

    setup_logging()
    parser = argparse.ArgumentParser(description="Walk-forward pro-only (Fase 2 + pesquisa E5/E8/E9)")
    parser.add_argument("--min-train", type=int, default=500)
    parser.add_argument("--tune-glicko", action="store_true")
    parser.add_argument("--glicko-grid", choices=["default", "extended"], default="default")
    parser.add_argument("--no-hgb", action="store_true")
    parser.add_argument("--with-hero-pairs", action="store_true", help="Inclui pro_lr_pairs (E9)")
    parser.add_argument("--eval-teams-from", default=None, help="CSV de pares (match_id) — avalia só times da Polymarket (E5)")
    parser.add_argument("--eval-teams-mode", choices=["both", "any"], default="both")
    parser.add_argument("--eval-tier", default=None, help="Avalia só este league_tier (ex.: premium)")
    parser.add_argument("--premium-weight", type=float, default=1.0, help="Peso de treino das ligas premium (E5)")
    parser.add_argument("--models", default=None, help="Lista separada por vírgula (default: todos)")
    parser.add_argument("--out", default=os.path.join("reports", "walk_forward.json"))
    args = parser.parse_args()

    matches = load_pro_matches()
    report: Dict[str, Any] = {}
    glicko_params = None
    if args.tune_glicko:
        grid = EXTENDED_GLICKO_GRID if args.glicko_grid == "extended" else DEFAULT_GLICKO_GRID
        report["glicko_tuning"] = tune_glicko(matches, grid=grid)
        glicko_params = report["glicko_tuning"]["best"]["params"]
    mask = eval_mask_from_pairs(matches, args.eval_teams_from, args.eval_tier, args.eval_teams_mode)
    report["eval_filter"] = {"teams_from": args.eval_teams_from, "teams_mode": args.eval_teams_mode,
                             "tier": args.eval_tier, "n_eligible": None if mask is None else int(mask.sum())}
    report["walk_forward"] = run_walk_forward(
        matches, min_train=args.min_train, glicko_params=glicko_params, include_hgb=not args.no_hgb,
        models=args.models.split(",") if args.models else None, eval_mask=mask,
        premium_weight=args.premium_weight, include_pairs=args.with_hero_pairs,
    )
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    wf = report["walk_forward"]
    print(f"Dobras: {wf['n_folds']} | avaliadas: {wf['n_eval']} | melhor: {wf['best_model']}")
    for name, s in wf["summary"].items():
        print(f"  {name:15s} logloss={s['log_loss']:.4f} brier={s['brier']:.4f} auc={s['auc']} ece={s['ece']:.4f}")


if __name__ == "__main__":
    main()
