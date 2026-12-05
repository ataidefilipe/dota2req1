"""Protocolo de avaliação da fase P (``docs/PLANO_PREDICAO_DRAFT.md`` §4).

* Janelas: desenvolvimento = dobras mensais até ``DEV_END`` (exclusivo); teste final congelado =
  ``DEV_END`` ≤ t < ``HOLDOUT_START``, rodado uma vez; holdout de mercado (≥ ``HOLDOUT_START``) nunca entra.
* Comparação pareada contra a linha de base, com bootstrap por ``series_id`` (jogos da mesma série caem
  juntos). Usa bootstrap de Poisson sobre somas por série: rápido para dezenas de milhares de partidas.
* Recortes: tier da liga, idade do patch (0–14, 15–45, >45 dias), jogo da série (1, 2, 3+) e subconjunto
  tipo Polymarket (opcional).
* Regra de manter: ΔLL ≤ −0,001 com IC95 < 0; ECE não piora mais que 0,002; premium não piora mais que 0,003.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..research.stats import row_log_loss
from .walk_forward import ece, log_loss, metric_summary

DEV_END = int(datetime(2026, 9, 1, tzinfo=timezone.utc).timestamp())
HOLDOUT_START = int(datetime(2026, 12, 3, tzinfo=timezone.utc).timestamp())
DAY = 86400

KEEP_MAX_DELTA_LL = -0.001
KEEP_MAX_DELTA_ECE = 0.002
KEEP_MAX_PREMIUM_DELTA_LL = 0.003

PATCH_AGE_BUCKETS = ((0, 14, "0-14d"), (15, 45, "15-45d"), (46, 10 ** 6, ">45d"))


# --------------------------------------------------------------------- janelas

def drop_holdout(matches: Sequence[Dict[str, Any]], holdout_start: int = HOLDOUT_START) -> List[Dict[str, Any]]:
    """Remove o holdout de mercado: nada a partir de ``holdout_start`` entra em features, treino ou teste."""
    return [m for m in matches if int(m.get("start_time") or 0) < holdout_start]


def window_mask(matches: Sequence[Dict[str, Any]], phase: str, dev_end: int = DEV_END,
                holdout_start: int = HOLDOUT_START) -> np.ndarray:
    ts = np.array([int(m.get("start_time") or 0) for m in matches])
    if phase == "dev":
        return ts < dev_end
    if phase == "final":
        return (ts >= dev_end) & (ts < holdout_start)
    raise ValueError(f"fase desconhecida: {phase}")


# --------------------------------------------------------------------- recortes

def series_groups(matches: Sequence[Dict[str, Any]]) -> np.ndarray:
    """Grupo do bootstrap: ``series_id`` (ou a própria partida, se não houver série)."""
    return np.array([f"s{m['series_id']}" if m.get("series_id") else f"m{m.get('match_id', i)}"
                     for i, m in enumerate(matches)])


def series_game_numbers(matches: Sequence[Dict[str, Any]]) -> np.ndarray:
    """Número do jogo na série pela ordem cronológica (1 = primeiro mapa)."""
    seen: Dict[Any, int] = {}
    out = np.ones(len(matches), dtype=np.int64)
    for i, m in enumerate(matches):
        sid = m.get("series_id")
        if not sid:
            continue
        seen[sid] = seen.get(sid, 0) + 1
        out[i] = seen[sid]
    return out


def patch_age_days(matches: Sequence[Dict[str, Any]], patch_dates: Optional[Dict[int, float]] = None) -> np.ndarray:
    """Dias desde o lançamento do patch (patch.json; senão, desde a 1ª partida do patch nos dados)."""
    first_seen: Dict[int, float] = {}
    out = np.full(len(matches), np.nan)
    for i, m in enumerate(matches):
        p, ts = m.get("patch_id"), m.get("start_time")
        if p is None or ts is None:
            continue
        p = int(p)
        first_seen.setdefault(p, float(ts))
        start = (patch_dates or {}).get(p, first_seen[p])
        out[i] = max(0.0, (float(ts) - start) / DAY)
    return out


def cut_masks(matches: Sequence[Dict[str, Any]], patch_dates: Optional[Dict[int, float]] = None,
              polymarket_mask: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    tiers = np.array([str(m.get("league_tier") or "").lower() for m in matches])
    age = patch_age_days(matches, patch_dates)
    game = series_game_numbers(matches)
    cuts = {
        "tier=premium": tiers == "premium",
        "tier=professional": tiers == "professional",
        "tier=other": ~np.isin(tiers, ["premium", "professional"]),
        "game=1": game == 1,
        "game=2": game == 2,
        "game=3+": game >= 3,
    }
    for lo, hi, name in PATCH_AGE_BUCKETS:
        cuts[f"patch_age={name}"] = (age >= lo) & (age <= hi + 0.999)
    if polymarket_mask is not None:
        cuts["polymarket"] = np.asarray(polymarket_mask, dtype=bool)
    return cuts


# --------------------------------------------------------------------- bootstrap

def paired_bootstrap(diff: np.ndarray, groups: np.ndarray, n_boot: int = 2000, seed: int = 0,
                     chunk: int = 200) -> Dict[str, Any]:
    """Média da diferença por partida com IC95 por bootstrap de Poisson sobre clusters (séries)."""
    diff = np.asarray(diff, dtype=np.float64)
    if len(diff) == 0:
        return {"n": 0, "mean": None, "ci_low": None, "ci_high": None, "p_less": None, "n_groups": 0}
    _, inv = np.unique(groups, return_inverse=True)
    sums = np.bincount(inv, weights=diff)
    counts = np.bincount(inv).astype(np.float64)
    rng = np.random.default_rng(seed)
    boots = []
    for start in range(0, n_boot, chunk):
        w = rng.poisson(1.0, size=(min(chunk, n_boot - start), len(sums))).astype(np.float64)
        den = w @ counts
        den[den == 0] = np.nan
        boots.append((w @ sums) / den)
    b = np.concatenate(boots)
    b = b[np.isfinite(b)]
    return {
        "n": int(len(diff)),
        "n_groups": int(len(sums)),
        "mean": round(float(diff.mean()), 6),
        "ci_low": round(float(np.percentile(b, 2.5)), 6),
        "ci_high": round(float(np.percentile(b, 97.5)), 6),
        "p_less": round(float((np.sum(b >= 0) + 1) / (len(b) + 1)), 4),
    }


# --------------------------------------------------------------------- comparação

def compare_predictions(y: np.ndarray, p_base: np.ndarray, p_var: np.ndarray, groups: np.ndarray,
                        cuts: Optional[Dict[str, np.ndarray]] = None, n_boot: int = 2000,
                        seed: int = 0, min_cut: int = 30) -> Dict[str, Any]:
    """ΔLL (variante − base) global e por recorte, ΔECE e a decisão da regra de manter."""
    y = np.asarray(y, dtype=np.float64)
    p_base, p_var = np.asarray(p_base, dtype=np.float64), np.asarray(p_var, dtype=np.float64)
    diff = row_log_loss(y, p_var) - row_log_loss(y, p_base)
    overall = paired_bootstrap(diff, groups, n_boot=n_boot, seed=seed)
    d_ece = ece(y, p_var) - ece(y, p_base)
    by_cut: Dict[str, Any] = {}
    for name, m in (cuts or {}).items():
        m = np.asarray(m, dtype=bool)
        if m.sum() < min_cut:
            by_cut[name] = {"n": int(m.sum()), "mean": None}
            continue
        by_cut[name] = paired_bootstrap(diff[m], groups[m], n_boot=max(500, n_boot // 4), seed=seed)
        by_cut[name]["base_log_loss"] = round(log_loss(y[m], p_base[m]), 5)
    out = {"delta_log_loss": overall, "delta_ece": round(float(d_ece), 5), "by_cut": by_cut}
    out["keep"] = keep_decision(out)
    return out


def keep_decision(cmp: Dict[str, Any]) -> Dict[str, Any]:
    d = cmp["delta_log_loss"]
    reasons = []
    ok_ll = d["mean"] is not None and d["mean"] <= KEEP_MAX_DELTA_LL and d["ci_high"] < 0
    if not ok_ll:
        reasons.append(f"ΔLL {d['mean']} (IC95 até {d['ci_high']}) não atinge ≤ {KEEP_MAX_DELTA_LL} com IC < 0")
    ok_ece = cmp["delta_ece"] <= KEEP_MAX_DELTA_ECE
    if not ok_ece:
        reasons.append(f"ECE piora {cmp['delta_ece']} (> {KEEP_MAX_DELTA_ECE})")
    prem = (cmp.get("by_cut") or {}).get("tier=premium") or {}
    ok_prem = prem.get("mean") is None or prem["mean"] <= KEEP_MAX_PREMIUM_DELTA_LL
    if not ok_prem:
        reasons.append(f"premium piora {prem['mean']} (> {KEEP_MAX_PREMIUM_DELTA_LL})")
    return {"keep": bool(ok_ll and ok_ece and ok_prem), "reasons": reasons}


def summarize(y: np.ndarray, p: np.ndarray) -> Dict[str, Any]:
    s = metric_summary(y, p)
    s.pop("tails", None)
    return s
