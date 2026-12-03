"""Modelo residual sobre o mercado (Fase 4) e blend estendido da pesquisa E6.

Em vez de apostar quando o modelo discorda do mercado, estima-se quanto o modelo ADICIONA ao
preço: ``logit P(y=1) = a·logit(p_mkt) + b·logit(p_model) + c``.

* ``b ≈ 0``  → o modelo não traz informação além do preço: não operar.
* ``a < 1``  → o mercado é sobre-confiante (ou o contrário, ``a > 1``).
* O blend só vai para produção (``use_for_trading=true`` em ``models/market_blend.json``) se:
  1. o IC 95% (bootstrap) de ``b`` exclui 0, e
  2. a melhora de log-loss FORA DA AMOSTRA (dobras cronológicas) vs o mercado puro tem IC 95%
     inteiramente abaixo de 0.

Pesquisa E6 (T16): ``extra`` acrescenta termos pré-registrados (ex.: ``logit p_model × confiança``,
stand-in) e ``groups`` faz o bootstrap por evento — mapas da mesma série não são independentes.
O blend estendido é só para pesquisa: é gravado em ``reports/research/``, nunca em
``models/market_blend.json`` (a política em produção lê apenas a, b e c).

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
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

logger = logging.getLogger(__name__)

EPS = 1e-4
DEFAULT_BLEND_PATH = os.path.join("models", "market_blend.json")
INIT_RD = 350.0


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _ll(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _fit(Z: np.ndarray, y: np.ndarray, w: Optional[np.ndarray] = None) -> LogisticRegression:
    # C alto ≈ sem regularização: queremos os coeficientes "crus" da calibração.
    return LogisticRegression(C=1e4, max_iter=1000).fit(Z, y, sample_weight=w)


def _members(groups: Optional[Sequence], n: int):
    if groups is None:
        return [np.array([i]) for i in range(n)]
    g = np.asarray(groups).astype(str)
    uniq, inv = np.unique(g, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[order], np.arange(len(uniq) + 1))
    return [order[bounds[k]:bounds[k + 1]] for k in range(len(uniq))]


def _resample(members, rng) -> np.ndarray:
    pick = rng.integers(0, len(members), len(members))
    return np.concatenate([members[k] for k in pick])


def confidence_from_rd(max_rd, init_rd: float = INIT_RD) -> np.ndarray:
    """Confiança do modelo nos dois times: 0 = time desconhecido (RD inicial), →1 = muito conhecido."""
    rd = np.asarray(max_rd, dtype=np.float64)
    return np.clip(1.0 - rd / float(init_rd), 0.0, 1.0)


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


def _ci(values: np.ndarray) -> list:
    return [round(float(np.percentile(values, 2.5)), 4), round(float(np.percentile(values, 97.5)), 4)]


def fit_market_blend(
    p_market,
    p_model,
    y,
    n_boot: int = 1000,
    n_folds: int = 5,
    seed: int = 42,
    min_rows: int = 100,
    extra: Optional[Mapping[str, Sequence[float]]] = None,
    groups: Optional[Sequence] = None,
) -> Dict[str, Any]:
    """Ajusta o blend e decide se ele é confiável para operar. Linhas devem estar em ordem cronológica.

    ``extra``: termos adicionais já numéricos (mesmo comprimento), um coeficiente cada.
    ``groups``: identificador de evento por linha para o bootstrap agrupado (default: por linha).
    """
    p_market = np.asarray(p_market, dtype=np.float64)
    p_model = np.asarray(p_model, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    extra_names = list(extra.keys()) if extra else []
    X_extra = np.column_stack([np.asarray(extra[k], dtype=np.float64) for k in extra_names]) if extra_names else None
    ok = np.isfinite(p_market) & np.isfinite(p_model) & np.isin(y, (0.0, 1.0))
    if X_extra is not None:
        ok &= np.all(np.isfinite(X_extra), axis=1)
    p_market, p_model, y = p_market[ok], p_model[ok], y[ok]
    if X_extra is not None:
        X_extra = X_extra[ok]
    g = None if groups is None else np.asarray(groups)[ok]
    n = len(y)
    result: Dict[str, Any] = {
        "fitted_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n": int(n),
        "bootstrap": "cluster" if groups is not None else "row",
        "use_for_trading": False,
    }
    if n < min_rows or len(np.unique(y)) < 2:
        result["reason"] = f"amostra insuficiente (n={n} < {min_rows})"
        return result

    Z = np.column_stack([_logit(p_market), _logit(p_model)] + ([X_extra] if X_extra is not None else []))
    model = _fit(Z, y)
    coefs = [float(c) for c in model.coef_[0]]
    a, b = coefs[0], coefs[1]
    c = float(model.intercept_[0])

    rng = np.random.default_rng(seed)
    members = _members(g, n)
    boots = []
    for _ in range(n_boot):
        idx = _resample(members, rng)
        if len(np.unique(y[idx])) < 2:
            continue
        m = _fit(Z[idx], y[idx])
        boots.append(list(m.coef_[0]) + [m.intercept_[0]])
    boots = np.asarray(boots)
    n_coef = Z.shape[1]

    p_oos = out_of_sample_blend(Z, y, n_folds=n_folds)
    mask = np.isfinite(p_oos)
    delta = _ll(y[mask], p_oos[mask]) - _ll(y[mask], p_market[mask])
    if len(delta):
        d_members = _members(None if g is None else g[mask], len(delta))
        d_boot = [delta[_resample(d_members, rng)].mean() for _ in range(n_boot)]
    else:
        d_boot = [np.nan]
    model_only = _ll(y, p_model).mean()
    market_only = _ll(y, p_market).mean()

    result.update({
        "market_coef": round(a, 4),
        "model_coef": round(b, 4),
        "intercept": round(c, 4),
        "market_coef_ci95": _ci(boots[:, 0]),
        "model_coef_ci95": _ci(boots[:, 1]),
        "intercept_ci95": _ci(boots[:, n_coef]),
        "log_loss_market": round(float(market_only), 5),
        "log_loss_model": round(float(model_only), 5),
        "oos_n": int(mask.sum()),
        "oos_delta_log_loss_vs_market": round(float(delta.mean()), 5) if len(delta) else None,
        "oos_delta_ci95": [round(float(np.nanpercentile(d_boot, 2.5)), 5), round(float(np.nanpercentile(d_boot, 97.5)), 5)],
    })
    if extra_names:
        result["extra_coefs"] = {}
        for j, name in enumerate(extra_names):
            col = boots[:, 2 + j]
            result["extra_coefs"][name] = {
                "coef": round(coefs[2 + j], 4),
                "ci95": _ci(col),
                "p_greater": round(float((np.sum(col <= 0) + 1) / (len(col) + 1)), 5),
                "p_less": round(float((np.sum(col >= 0) + 1) / (len(col) + 1)), 5),
                "estimate_boot": [round(float(v), 5) for v in np.percentile(col, [2.5, 50, 97.5])],
            }
    b_significant = result["model_coef_ci95"][0] > 0
    oos_better = result["oos_delta_ci95"][1] < 0
    result["use_for_trading"] = bool(b_significant and oos_better and not extra_names)
    if extra_names:
        result["reason"] = "blend estendido (pesquisa E6): não é usado pela política de produção"
    elif not b_significant:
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
    if "groups" not in kwargs and "event_id" in df.columns:
        kwargs["groups"] = df["event_id"].values
    return fit_market_blend(df["p_market"], df["p_model"], df["y"], **kwargs)


def save_blend(result: Dict[str, Any], path: str = DEFAULT_BLEND_PATH) -> None:
    if result.get("extra_coefs") and os.path.normpath(path) == os.path.normpath(DEFAULT_BLEND_PATH):
        raise ValueError("Blend estendido (E6) não pode ser gravado como blend de produção")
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
