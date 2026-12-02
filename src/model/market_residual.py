"""Modelo residual sobre o mercado (Fase 4).

Em vez de apostar quando o modelo discorda do mercado, estima-se quanto o modelo ADICIONA ao
preço: ``logit P(y=1) = a·logit(p_mkt) + b·logit(p_model) + c``.

* ``b ≈ 0``  → o modelo não traz informação além do preço: não operar.
* ``a < 1``  → o mercado é sobre-confiante (ou o contrário, ``a > 1``).
* O blend só vai para produção (``use_for_trading=true`` em ``models/market_blend.json``) se:
  1. o IC 95% (bootstrap) de ``b`` exclui 0, e
  2. a melhora de log-loss FORA DA AMOSTRA (dobras cronológicas) vs o mercado puro tem IC 95%
     inteiramente abaixo de 0.

Dados de entrada: snapshots pré-jogo do paper trading (``p_market`` + ``p_model`` + resultado)
ou o backtest histórico (``scripts/backtest_polymarket_history.py``).

Uso:
    python -m src.model.market_residual --csv data/market_model_pairs.csv [--out models/market_blend.json]
"""

import argparse
from datetime import datetime, timezone
import json
import logging
import os
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

logger = logging.getLogger(__name__)

EPS = 1e-4
DEFAULT_BLEND_PATH = os.path.join("models", "market_blend.json")


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _ll(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _fit(Z: np.ndarray, y: np.ndarray, w: Optional[np.ndarray] = None) -> LogisticRegression:
    # C alto ≈ sem regularização: queremos os coeficientes "crus" da calibração.
    return LogisticRegression(C=1e4, max_iter=1000).fit(Z, y, sample_weight=w)


def out_of_sample_blend(Z: np.ndarray, y: np.ndarray, n_folds: int = 5, min_train: int = 50) -> np.ndarray:
    """Previsões do blend em dobras cronológicas expanding (NaN onde não há treino suficiente)."""
    n = len(y)
    out = np.full(n, np.nan)
    edges = np.linspace(0, n, n_folds + 1).astype(int)
    for k in range(1, n_folds):
        tr_end, te_end = edges[k], edges[k + 1]
        if tr_end < min_train or len(np.unique(y[:tr_end])) < 2:
            continue
        model = _fit(Z[:tr_end], y[:tr_end])
        out[tr_end:te_end] = model.predict_proba(Z[tr_end:te_end])[:, 1]
    return out


def fit_market_blend(
    p_market,
    p_model,
    y,
    n_boot: int = 1000,
    n_folds: int = 5,
    seed: int = 42,
    min_rows: int = 100,
) -> Dict[str, Any]:
    """Ajusta o blend e decide se ele é confiável para operar. Linhas devem estar em ordem cronológica."""
    p_market = np.asarray(p_market, dtype=np.float64)
    p_model = np.asarray(p_model, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(p_market) & np.isfinite(p_model) & np.isin(y, (0.0, 1.0))
    p_market, p_model, y = p_market[ok], p_model[ok], y[ok]
    n = len(y)
    result: Dict[str, Any] = {
        "fitted_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n": int(n),
        "use_for_trading": False,
    }
    if n < min_rows or len(np.unique(y)) < 2:
        result["reason"] = f"amostra insuficiente (n={n} < {min_rows})"
        return result

    Z = np.column_stack([_logit(p_market), _logit(p_model)])
    model = _fit(Z, y)
    a, b = (float(c) for c in model.coef_[0])
    c = float(model.intercept_[0])

    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        m = _fit(Z[idx], y[idx])
        boots.append([m.coef_[0][0], m.coef_[0][1], m.intercept_[0]])
    boots = np.asarray(boots)
    ci = lambda col: [round(float(np.percentile(boots[:, col], 2.5)), 4), round(float(np.percentile(boots[:, col], 97.5)), 4)]

    p_oos = out_of_sample_blend(Z, y, n_folds=n_folds)
    mask = np.isfinite(p_oos)
    delta = _ll(y[mask], p_oos[mask]) - _ll(y[mask], p_market[mask])
    d_boot = [delta[rng.integers(0, len(delta), len(delta))].mean() for _ in range(n_boot)] if len(delta) else [np.nan]
    model_only = _ll(y, p_model).mean()
    market_only = _ll(y, p_market).mean()

    result.update({
        "market_coef": round(a, 4),
        "model_coef": round(b, 4),
        "intercept": round(c, 4),
        "market_coef_ci95": ci(0),
        "model_coef_ci95": ci(1),
        "intercept_ci95": ci(2),
        "log_loss_market": round(float(market_only), 5),
        "log_loss_model": round(float(model_only), 5),
        "oos_n": int(mask.sum()),
        "oos_delta_log_loss_vs_market": round(float(delta.mean()), 5) if len(delta) else None,
        "oos_delta_ci95": [round(float(np.nanpercentile(d_boot, 2.5)), 5), round(float(np.nanpercentile(d_boot, 97.5)), 5)],
    })
    b_significant = result["model_coef_ci95"][0] > 0
    oos_better = result["oos_delta_ci95"][1] < 0
    result["use_for_trading"] = bool(b_significant and oos_better)
    if not b_significant:
        result["reason"] = "IC do coeficiente do modelo inclui 0: o modelo não adiciona informação ao preço"
    elif not oos_better:
        result["reason"] = "blend não melhora o log-loss do mercado fora da amostra com 95% de confiança"
    else:
        result["reason"] = "modelo adiciona informação ao preço (b>0 e melhora OOS significativa)"
    return result


def fit_from_dataframe(df: pd.DataFrame, **kwargs) -> Dict[str, Any]:
    """Aceita colunas ``p_market``/``p_model``/``y`` (ou ``winner_side``) e ordena por tempo se houver."""
    df = df.copy()
    for col in ("captured_at", "detected_at", "start_time"):
        if col in df.columns:
            df = df.sort_values(col)
            break
    if "y" not in df.columns and "winner_side" in df.columns:
        df["y"] = df["winner_side"].map({"radiant": 1.0, "dire": 0.0})
    return fit_market_blend(df["p_market"], df["p_model"], df["y"], **kwargs)


def save_blend(result: Dict[str, Any], path: str = DEFAULT_BLEND_PATH) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser(description="Modelo residual sobre o mercado (Fase 4)")
    parser.add_argument("--csv", required=True, help="CSV com p_market, p_model e y/winner_side")
    parser.add_argument("--out", default=DEFAULT_BLEND_PATH)
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()
    result = fit_from_dataframe(pd.read_csv(args.csv), n_boot=args.n_boot)
    save_blend(result, args.out)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
