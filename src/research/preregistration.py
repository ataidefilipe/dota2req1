"""Pré-registro das hipóteses primárias e separação exploração × confirmação (T10).

O texto canônico das hipóteses está em ``docs/PLANO_PESQUISA_E1_E9.md`` (seção 4). Este módulo é a
versão executável: o orquestrador (``scripts/run_research.py``) preenche a estatística de cada
hipótese e ``apply_holm`` decide quais sobrevivem à correção para comparações múltiplas.

Regra: dados com ``start_time >= HOLDOUT_START_TS`` são de **confirmação**. Ninguém analisa esse
período até a exploração terminar e os candidatos estarem definidos.
"""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .stats import holm_adjust

HOLDOUT_START = "2026-12-03T00:00:00Z"
HOLDOUT_START_TS = int(datetime(2026, 12, 3, tzinfo=timezone.utc).timestamp())
FAMILY_ALPHA = 0.05
CONFIRM_ALPHA = 0.05


@dataclass(frozen=True)
class Hypothesis:
    hid: str
    experiment: str
    statement: str
    statistic: str
    alternative: str  # "less" | "greater" | "two-sided"


PRIMARY_HYPOTHESES: Tuple[Hypothesis, ...] = (
    Hypothesis("H1", "E1", "Em G1, o modelo pré-draft tem log-loss menor que o preço em T−6h",
               "média de LL_modelo − LL_preço_h6", "less"),
    Hypothesis("H1b", "E1", "Entradas em T−6h (edge ≥ 3 pp, modelo favorece o lado) têm CLV até T0 maior que "
               "o de modelos placebo (previsões embaralhadas)",
               "CLV médio do modelo − CLV médio do placebo (p de permutação)", "greater"),
    Hypothesis("H3", "E3", "Para o lado com ≥1 jogador fora do núcleo, resultado − preço em T0 é negativo",
               "resíduo médio orientado ao lado com stand-in", "less"),
    Hypothesis("H4", "E4", "O efeito de draft do modelo prevê o resultado além do preço no horn",
               "γ em y ~ logit p_horn + γ·Δdraft", "greater"),
    Hypothesis("H6", "E6", "O coeficiente de logit p_model × confiança no blend é positivo",
               "coeficiente model_x_conf", "greater"),
    Hypothesis("H7", "E7", "O implícito pelo mapa 1 adiciona informação ao preço da série",
               "coeficiente do logit implícito", "two-sided"),
    Hypothesis("H8", "E8", "ΔLL (modelo − mercado) é menor nos 14 primeiros dias de patch",
               "média(ΔLL cedo) − média(ΔLL tarde)", "less"),
)

HYPOTHESES_BY_ID: Dict[str, Hypothesis] = {h.hid: h for h in PRIMARY_HYPOTHESES}


def split_exploration_holdout(
    df: pd.DataFrame,
    ts_col: str = "start_time",
    holdout_start_ts: int = HOLDOUT_START_TS,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """(exploração, confirmação) pelo corte temporal pré-registrado."""
    if df.empty or ts_col not in df.columns:
        return df, df.iloc[0:0]
    ts = pd.to_numeric(df[ts_col], errors="coerce")
    return df[ts < holdout_start_ts].copy(), df[ts >= holdout_start_ts].copy()


def phase_frame(df: pd.DataFrame, phase: str, ts_col: str = "start_time") -> pd.DataFrame:
    explore, confirm = split_exploration_holdout(df, ts_col)
    if phase == "exploration":
        return explore
    if phase == "confirmation":
        return confirm
    if phase == "all":
        return df
    raise ValueError(f"fase desconhecida: {phase}")


def apply_holm(results: Dict[str, Dict[str, Any]], alpha: float = FAMILY_ALPHA) -> Dict[str, Dict[str, Any]]:
    """Adiciona ``p_holm`` e ``survives`` a cada hipótese primária com p-valor.

    ``results``: {hid: {"p_value": float, ...}}. Hipóteses sem dados (p NaN/None) ficam de fora da
    família e recebem ``survives=False`` com ``status='sem dados'``.
    """
    hids = [h.hid for h in PRIMARY_HYPOTHESES if h.hid in results]
    pvals = []
    for hid in hids:
        p = results[hid].get("p_value")
        pvals.append(float(p) if p is not None else float("nan"))
    adj = holm_adjust(pvals)
    out: Dict[str, Dict[str, Any]] = {}
    for hid, p, pa in zip(hids, pvals, adj):
        rec = dict(results[hid])
        rec.update(asdict(HYPOTHESES_BY_ID[hid]))
        if not np.isfinite(p):
            rec.update({"p_holm": None, "survives": False, "status": "sem dados"})
        else:
            survives = bool(pa <= alpha)
            rec.update({"p_holm": round(float(pa), 5), "survives": survives,
                        "status": "candidata" if survives else "não significativa"})
        out[hid] = rec
    return out


def confirmation_verdict(
    exploration: Dict[str, Dict[str, Any]],
    confirmation: Dict[str, Dict[str, Any]],
    alpha: float = CONFIRM_ALPHA,
) -> Dict[str, Dict[str, Any]]:
    """Confirma só candidatas da exploração: mesma direção e p unilateral < alpha no holdout."""
    out: Dict[str, Dict[str, Any]] = {}
    for hid, exp in exploration.items():
        if not exp.get("survives"):
            continue
        conf = confirmation.get(hid) or {}
        p = conf.get("p_value")
        same_sign = None
        e_est, c_est = exp.get("estimate"), conf.get("estimate")
        if e_est is not None and c_est is not None:
            same_sign = bool(np.sign(e_est) == np.sign(c_est))
        confirmed = bool(p is not None and np.isfinite(p) and p < alpha and same_sign)
        out[hid] = {"exploration_estimate": e_est, "confirmation_estimate": c_est,
                    "confirmation_p": p, "same_sign": same_sign, "confirmed": confirmed}
    return out


def candidate_ids(exploration: Dict[str, Dict[str, Any]]) -> List[str]:
    return [hid for hid, r in exploration.items() if r.get("survives")]


def describe(hid: str) -> Optional[str]:
    h = HYPOTHESES_BY_ID.get(hid)
    return None if h is None else f"{h.hid} ({h.experiment}): {h.statement}"
