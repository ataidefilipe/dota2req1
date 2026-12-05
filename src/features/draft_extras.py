"""Features de draft experimentais da fase P (``docs/PLANO_PREDICAO_DRAFT.md``), todas past-only.

Usadas por ``ProFeatureBuilder`` quando ``DraftOptions`` liga cada grupo; com as opções padrão nada muda
no modelo de produção. Grupos:

* **D2 — familiaridade v2:** contagens jogador × herói com meia-vida, peso extra no patch atual e
  ``ban_denial_diff`` (familiaridade que os bans do adversário tiraram de cada time);
* **D3 — meta hierárquica:** o win rate do herói num patch novo parte do patch anterior (e, se houver,
  de pubs de rank alto) em vez de 50%;
* **D6 — composição e tempo:** contagens de funções (iniciação, disable, BKB-pierce, dispel, save, push,
  durabilidade, carries, ranged), curva de força cedo × tarde por patch e encaixe com o estilo do time;
* **D7 — lado e último pick:** viés do lado Radiant no patch e counter do último pick de cada lado.

Todas as features de diferença são antissimétricas (trocar Radiant e Dire inverte o sinal), exceto
``patch_radiant_bias``, que mede o lado por construção.
"""

from dataclasses import asdict, dataclass, fields
import json
import logging
import math
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

DAY = 86400.0
EARLY_GAME_S = 1800  # jogos de até 30 min
LATE_GAME_S = 2400   # jogos de mais de 40 min

COMPOSITION_FEATURES = (
    "comp_initiator_diff",
    "comp_disabler_diff",
    "comp_bkb_pierce_diff",
    "comp_dispel_diff",
    "comp_save_diff",
    "comp_pusher_diff",
    "comp_durable_diff",
    "comp_carry_overlap_diff",
    "comp_ranged_diff",
)


@dataclass
class DraftOptions:
    """Liga/desliga cada grupo de features da fase P. Os padrões reproduzem o modelo atual."""

    comfort_half_life_days: float = 0.0  # 0 = contagem de todos os tempos (atual)
    comfort_patch_weight: float = 1.0    # > 1 = jogos no patch atual valem mais
    ban_denial: bool = False
    meta_prior_mode: str = "flat"        # "flat" (50%, atual) | "hier"
    meta_carry: float = 0.5              # fração do desvio do patch anterior usada como prior
    pub_prior_k: float = 2000.0          # jogos de pub para dar peso 1/2 ao win rate de pub no prior
    composition: bool = False
    tempo: bool = False
    style_fit: bool = False
    patch_side: bool = False
    lastpick_counter: bool = False

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "DraftOptions":
        data = dict(data or {})
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Opções de draft desconhecidas: {sorted(unknown)}")
        return cls(**data)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @property
    def comfort_v2(self) -> bool:
        return self.comfort_half_life_days > 0 or self.comfort_patch_weight != 1.0

    @property
    def needs_pairs(self) -> bool:
        return self.lastpick_counter

    def extra_feature_names(self) -> Tuple[str, ...]:
        names: List[str] = []
        if self.ban_denial:
            names.append("ban_denial_diff")
        if self.composition:
            names.extend(COMPOSITION_FEATURES)
        if self.tempo:
            names.extend(("tempo_diff", "rating_x_tempo_sum"))
        if self.style_fit:
            names.append("style_fit_diff")
        if self.patch_side:
            names.append("patch_radiant_bias")
        if self.lastpick_counter:
            names.append("lastpick_counter_diff")
        return tuple(names)


# ------------------------------------------------------------------ perfis estáticos

def load_static_profiles(constants_dir: str = os.path.join("data", "constants")) -> Dict[int, Dict[str, float]]:
    """Flags de função por herói a partir das constantes versionadas (mesma fonte do modelo legado)."""
    try:
        from .composition_features import CompositionFeatureExtractor

        ext = CompositionFeatureExtractor(constants_dir=constants_dir, use_static_matchups=False)
    except Exception as exc:  # constantes ausentes: composição fica zerada, com aviso
        logger.warning(f"Perfis estáticos de heróis indisponíveis ({exc}); features de composição = 0.")
        return {}
    out: Dict[int, Dict[str, float]] = {}
    for hid, p in ext.profiles.items():
        out[int(hid)] = {
            "initiator": p.is_initiator, "disabler": p.is_disabler, "bkb_pierce": p.has_bkb_pierce,
            "dispel": p.has_strong_dispel, "save": p.has_hard_save, "pusher": p.is_pusher,
            "durable": p.is_durable, "carry": p.is_carry, "ranged": p.is_ranged,
        }
    return out


def composition_vector(heroes: Sequence[int], profiles: Dict[int, Dict[str, float]]) -> List[float]:
    def count(key: str) -> float:
        return float(sum(profiles.get(h, {}).get(key, 0.0) for h in heroes))

    n_carry = count("carry")
    return [count("initiator"), count("disabler"), count("bkb_pierce"), count("dispel"), count("save"),
            count("pusher"), count("durable"), n_carry * (n_carry - 1) / 2.0, count("ranged")]


# ------------------------------------------------------------------ patches

def load_patch_dates(path: str = os.path.join("data", "constants", "patch.json")) -> Dict[int, float]:
    """id do patch → timestamp de lançamento (constantes da OpenDota; ids iguais a ``matches.patch_id``)."""
    if not os.path.exists(path):
        return {}
    from datetime import datetime

    with open(path, "r", encoding="utf-8") as f:
        patches = json.load(f)
    out: Dict[int, float] = {}
    for p in patches:
        try:
            out[int(p["id"])] = datetime.fromisoformat(str(p["date"]).replace("Z", "+00:00")).timestamp()
        except (KeyError, ValueError, TypeError):
            continue
    return out


def patch_for_ts(ts: float, patch_dates: Dict[int, float]) -> Optional[int]:
    """Patch vigente em ``ts`` (o mais recente lançado até ``ts``)."""
    best, best_ts = None, -math.inf
    for pid, pts in patch_dates.items():
        if pts <= ts and pts > best_ts:
            best, best_ts = pid, pts
    return best


# ------------------------------------------------------------------ helpers numéricos

def decay_factor(last_ts: Optional[float], ts: Optional[float], half_life_days: float) -> float:
    if half_life_days <= 0 or last_ts is None or ts is None:
        return 1.0
    days = max(0.0, (float(ts) - float(last_ts)) / DAY)
    return 0.5 ** (days / half_life_days)


def shrunk_rate(wins: float, n: float, k: float, prior: float = 0.5) -> float:
    return (wins + k * prior) / (n + k)


def heroes_from_draft(draft: Optional[Iterable[Sequence[Any]]]) -> Tuple[List[int], List[int]]:
    """Picks na ordem do draft, por lado (0 = Radiant, 1 = Dire)."""
    rad, dire = [], []
    for e in sorted(draft or [], key=lambda x: x[0]):
        if len(e) >= 4 and e[1]:
            (rad if int(e[2]) == 0 else dire).append(int(e[3]))
    return rad, dire
