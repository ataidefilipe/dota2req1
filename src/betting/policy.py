"""Política de negociação (Fase 0): combina modelo e mercado e aplica travas de risco.

O preço do Polymarket é tratado como prior forte. A probabilidade final ``p*`` é um
*logit pooling* entre o mercado e o modelo:

    logit(p*) = (1 - w) * logit(p_mkt) + w * logit(p_model)

com ``w`` (peso do modelo) pequeno até que dados de paper trading mostrem que o modelo
adiciona informação ao preço (ver ``src/model/market_residual.py``).
"""

from dataclasses import asdict, dataclass, replace
import json
import math
import os
from typing import Any, Dict, Optional, Tuple

POLICY_VERSION = "phase0-v1"

_EPS = 1e-6


def _clip_prob(p: float) -> float:
    return min(1.0 - _EPS, max(_EPS, float(p)))


def logit(p: float) -> float:
    p = _clip_prob(p)
    return math.log(p / (1.0 - p))


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def logit_pool(
    p_model: float,
    p_market: float,
    model_weight: float,
    intercept: float = 0.0,
    market_coef: Optional[float] = None,
) -> float:
    """Combina probabilidade do modelo e do mercado no espaço logit.

    Com ``market_coef=None`` usa pesos convexos ``(1-w, w)``. Quando um modelo residual foi
    ajustado (Fase 4), ``market_coef`` e ``intercept`` vêm da regressão
    ``y ~ a*logit(p_mkt) + b*logit(p_model) + c``.
    """
    w = float(model_weight)
    a = (1.0 - w) if market_coef is None else float(market_coef)
    return sigmoid(intercept + a * logit(p_market) + w * logit(p_model))


def book_midpoint(best_bid: Optional[float], best_ask: Optional[float]) -> Optional[float]:
    """Midpoint apenas para livros com os dois lados (livro de um lado só não é preço justo)."""
    if best_bid is None or best_ask is None:
        return None
    if not (0.0 < best_bid < 1.0 and 0.0 < best_ask <= 1.0) or best_ask < best_bid:
        return None
    return 0.5 * (best_bid + best_ask)


def market_prob_from_books(
    rad_best_bid: Optional[float],
    rad_best_ask: Optional[float],
    dire_best_bid: Optional[float],
    dire_best_ask: Optional[float],
) -> Optional[float]:
    """Probabilidade implícita do Radiant combinando os dois livros (Radiant e Dire)."""
    rad_mid = book_midpoint(rad_best_bid, rad_best_ask)
    dire_mid = book_midpoint(dire_best_bid, dire_best_ask)
    estimates = []
    if rad_mid is not None:
        estimates.append(rad_mid)
    if dire_mid is not None:
        estimates.append(1.0 - dire_mid)
    if not estimates:
        return None
    return round(sum(estimates) / len(estimates), 4)


@dataclass(frozen=True)
class TradingPolicy:
    """Parâmetros de risco e de combinação modelo x mercado."""

    model_weight: float = 0.25
    blend_intercept: float = 0.0
    blend_market_coef: Optional[float] = None
    min_edge_pp: float = 0.04
    min_ev: float = 0.03
    min_price: float = 0.25
    max_price: float = 0.75
    kelly_multiplier: float = 0.12
    max_stake_pct_map: float = 0.02
    max_stake_pct_series: float = 0.04
    max_open_exposure_pct: float = 0.10
    max_spread: float = 0.03
    min_liquidity_usd: float = 5000.0
    min_depth_usd: float = 50.0
    max_game_time: int = 0
    max_effective_game_time: Optional[int] = None
    decided_low: float = 0.03
    decided_high: float = 0.97
    min_order_usd: float = 1.0
    use_nn: bool = False
    nn_weight: float = 0.0
    # Só aposta num lado se o PRÓPRIO modelo o considera favorito (p_model_lado >= 0.5). Um modelo
    # comprimido em direção a 0.5, combinado com o mercado, "vê" edge em todo azarão; essa trava
    # elimina esse long-shot estrutural. Pode ser desligada quando o blend da Fase 4 for confiável.
    require_model_favors_side: bool = True

    def side_allowed(self, p_model_radiant: float, side: str) -> bool:
        if not self.require_model_favors_side:
            return True
        p_side = p_model_radiant if side == "radiant" else 1.0 - p_model_radiant
        return p_side >= 0.5

    def allowed_sides(self, p_model_radiant: float) -> Tuple[str, ...]:
        return tuple(s for s in ("radiant", "dire") if self.side_allowed(p_model_radiant, s))

    def combine(self, p_model: float, p_market: float) -> float:
        return logit_pool(
            p_model,
            p_market,
            self.model_weight,
            intercept=self.blend_intercept,
            market_coef=self.blend_market_coef,
        )

    def is_decided(self, p_market: Optional[float]) -> bool:
        if p_market is None:
            return True
        return p_market <= self.decided_low or p_market >= self.decided_high

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["version"] = POLICY_VERSION
        return data

    @classmethod
    def from_env(cls, env: Optional[Dict[str, str]] = None, blend_path: Optional[str] = None) -> "TradingPolicy":
        """Lê overrides de variáveis ``TRADING_<CAMPO>`` e do blend ajustado (Fase 4), se existir."""
        env = env if env is not None else dict(os.environ)
        policy = cls()
        blend_path = blend_path if blend_path is not None else env.get("TRADING_BLEND_PATH", "models/market_blend.json")
        if blend_path and os.path.exists(blend_path):
            policy = policy.with_blend_file(blend_path)

        overrides: Dict[str, Any] = {}
        for field_name, default in asdict(cls()).items():
            raw = env.get(f"TRADING_{field_name.upper()}")
            if raw is None or raw == "":
                continue
            if isinstance(default, bool):
                overrides[field_name] = raw.strip().lower() in ("1", "true", "yes", "on")
            elif isinstance(default, int) and not isinstance(default, bool):
                overrides[field_name] = int(raw)
            elif default is None:
                overrides[field_name] = None if raw.strip().lower() in ("none", "null") else float(raw)
            else:
                overrides[field_name] = float(raw)
        return replace(policy, **overrides) if overrides else policy

    def with_blend_file(self, path: str) -> "TradingPolicy":
        """Aplica coeficientes de um blend ajustado (models/market_blend.json) se ele for confiável."""
        with open(path, "r", encoding="utf-8") as f:
            blend = json.load(f)
        if not blend.get("use_for_trading", False):
            return self
        return replace(
            self,
            model_weight=float(blend.get("model_coef", self.model_weight)),
            blend_market_coef=float(blend["market_coef"]) if blend.get("market_coef") is not None else None,
            blend_intercept=float(blend.get("intercept", 0.0)),
        )


def entry_timing_ok(
    game_time: int,
    delay: int,
    policy: TradingPolicy,
) -> Tuple[bool, str]:
    """Entrada só entre o fim do draft e a buzina (opcionalmente corrigindo pelo delay do stream)."""
    if game_time > policy.max_game_time:
        return False, f"game_time={game_time}s > {policy.max_game_time}s"
    if policy.max_effective_game_time is not None and (game_time + max(0, delay)) > policy.max_effective_game_time:
        return False, f"game_time+delay={game_time + max(0, delay)}s > {policy.max_effective_game_time}s"
    return True, "ok"


def available_stake_usd(
    bankroll_usd: float,
    policy: TradingPolicy,
    series_exposure_usd: float = 0.0,
    open_exposure_usd: float = 0.0,
) -> float:
    """Teto de stake para a próxima entrada respeitando limites por mapa, série e exposição aberta."""
    cap_map = bankroll_usd * policy.max_stake_pct_map
    cap_series = bankroll_usd * policy.max_stake_pct_series - max(0.0, series_exposure_usd)
    cap_open = bankroll_usd * policy.max_open_exposure_pct - max(0.0, open_exposure_usd)
    return max(0.0, min(cap_map, cap_series, cap_open))
