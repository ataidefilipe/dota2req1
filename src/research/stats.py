"""Ferramentas estatísticas da pesquisa (T10).

* Bootstrap agrupado por evento: mapas da mesma série não são independentes (mesmos times, mesmo
  dia, preço do G2 depende do G1), então reamostramos **eventos**, não linhas.
* p-valores por bootstrap (percentil), uni ou bilaterais.
* Correção de Holm para a família de hipóteses primárias.
* Tamanho amostral necessário para detectar um efeito médio.
"""

from math import ceil
from typing import Callable, Dict, Optional, Sequence

import numpy as np

EPS = 1e-6


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def sigmoid(z) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))


def row_log_loss(y, p) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def group_members(groups: Optional[Sequence], n: int):
    """Lista de vetores de índices, um por grupo (cada linha é seu próprio grupo se ``groups`` for None)."""
    if groups is None:
        return [np.array([i]) for i in range(n)]
    groups = np.asarray(groups).astype(str)
    uniq, inv = np.unique(groups, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[order], np.arange(len(uniq) + 1))
    return [order[bounds[g]:bounds[g + 1]] for g in range(len(uniq))]


def resample_indices(members, rng: np.random.Generator) -> np.ndarray:
    k = len(members)
    if k == 0:
        return np.array([], dtype=int)
    pick = rng.integers(0, k, k)
    return np.concatenate([members[g] for g in pick])


_group_index = group_members


def cluster_bootstrap(
    stat_fn: Callable[[np.ndarray], float],
    n: int,
    groups: Optional[Sequence] = None,
    n_boot: int = 2000,
    seed: int = 42,
) -> np.ndarray:
    """Distribuição bootstrap de ``stat_fn(idx)`` reamostrando grupos (eventos) com reposição.

    ``stat_fn`` recebe um vetor de índices de linhas e devolve um escalar (pode ser NaN, ignorado).
    """
    members = group_members(groups, n)
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for b in range(n_boot):
        idx = resample_indices(members, rng)
        try:
            out[b] = float(stat_fn(idx))
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            out[b] = np.nan
    return out[np.isfinite(out)]


def bootstrap_p_value(boot: np.ndarray, alternative: str = "less", null: float = 0.0) -> float:
    """p-valor percentil: fração de reamostras do lado "errado" do nulo.

    ``alternative``: ``"less"`` (H1: estatística < null), ``"greater"`` ou ``"two-sided"``.
    """
    boot = np.asarray(boot, dtype=np.float64)
    boot = boot[np.isfinite(boot)]
    if len(boot) == 0:
        return float("nan")
    # +1 no numerador e denominador evita p = 0 exato com reamostragem finita
    ge = (np.sum(boot >= null) + 1) / (len(boot) + 1)
    le = (np.sum(boot <= null) + 1) / (len(boot) + 1)
    if alternative == "less":
        return float(ge)
    if alternative == "greater":
        return float(le)
    return float(min(1.0, 2 * min(ge, le)))


def summarize_bootstrap(
    estimate: float,
    boot: np.ndarray,
    alternative: str = "two-sided",
    null: float = 0.0,
    digits: int = 5,
) -> Dict[str, object]:
    boot = np.asarray(boot, dtype=np.float64)
    boot = boot[np.isfinite(boot)]
    ci = [float("nan"), float("nan")] if len(boot) == 0 else [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
    return {
        "estimate": round(float(estimate), digits) if np.isfinite(estimate) else None,
        "ci95": [round(c, digits) if np.isfinite(c) else None for c in ci],
        "p_value": round(bootstrap_p_value(boot, alternative, null), 5),
        "alternative": alternative,
        "n_boot": int(len(boot)),
    }


def holm_adjust(p_values: Sequence[float]) -> np.ndarray:
    """p-valores ajustados por Holm–Bonferroni (controle do erro família-wise)."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    adj = np.full(m, np.nan)
    valid = np.where(np.isfinite(p))[0]
    if len(valid) == 0:
        return adj
    order = valid[np.argsort(p[valid])]
    mv = len(valid)
    running = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (mv - rank) * p[i])
        running = max(running, val)
        adj[i] = running
    return adj


def required_sample_size(sd: float, effect: float, z_alpha: float = 1.645, z_power: float = 0.84) -> int:
    """n para detectar uma média ``effect`` com desvio ``sd`` (teste unilateral α=5%, poder 80%)."""
    if effect == 0:
        raise ValueError("effect deve ser diferente de 0")
    return int(ceil(((z_alpha + z_power) * sd / abs(effect)) ** 2))
