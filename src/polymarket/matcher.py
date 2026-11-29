"""Matching de partidas ao vivo com mercados Game X Winner do Polymarket e filtro de neutralidade."""

from dataclasses import dataclass
from difflib import SequenceMatcher
import re
from typing import Iterable, List, Optional, Set, Tuple

from .client import PolymarketEvent, PolymarketMarket
from .live_watcher import LiveDotaMatch

_STRIP_TOKENS = {"team", "gaming", "esports", "e-sports", "dota", "dota2", "club", "gg"}

TEAM_ALIASES = {
    "1w": "1win",
    "1win": "1win",
    "navi": "natus vincere",
    "natus vincere": "natus vincere",
    "xg": "xtreme",
    "xtreme": "xtreme",
    "gg": "gaimin gladiators",
    "gaimin gladiators": "gaimin gladiators",
    "bb": "betboom",
    "betboom": "betboom",
    "vp": "virtus pro",
    "virtus pro": "virtus pro",
    "lgd": "lgd",
    "psg lgd": "lgd",
    "tl": "liquid",
    "liquid": "liquid",
    "ts": "spirit",
    "spirit": "spirit",
    "og": "og",
}


@dataclass
class MatchedMarket:
    live_match: LiveDotaMatch
    event: PolymarketEvent
    market: PolymarketMarket
    radiant_outcome_index: int
    dire_outcome_index: int
    is_neutral_entry: bool
    neutrality_reason: str


def normalize_team_name(name: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", (name or "").lower())
    tokens = [t for t in cleaned.split() if t and t not in _STRIP_TOKENS]
    joined = " ".join(tokens).strip()
    if not joined:
        joined = re.sub(r"[^a-z0-9]", "", (name or "").lower())
    return TEAM_ALIASES.get(joined, joined)


def teams_match(name_a: str, name_b: str, threshold: float = 0.80) -> bool:
    norm_a = normalize_team_name(name_a)
    norm_b = normalize_team_name(name_b)
    if not norm_a or not norm_b:
        return False
    if norm_a == norm_b:
        return True
    if len(norm_a) >= 3 and len(norm_b) >= 3 and (norm_a in norm_b or norm_b in norm_a):
        return True
    return SequenceMatcher(None, norm_a, norm_b).ratio() >= threshold


def check_neutral_entry(
    live_match: LiveDotaMatch,
    max_game_time: int = 240,
    max_abs_gold_lead: int = 1000,
    max_total_kills: int = 2,
) -> Tuple[bool, str]:
    """Verifica se a partida ainda está suficientemente neutra para entrada pré-jogo."""
    reasons = []
    if live_match.game_time > max_game_time:
        reasons.append(f"game_time={live_match.game_time}s > {max_game_time}s")
    if abs(live_match.radiant_lead) > max_abs_gold_lead:
        reasons.append(f"|radiant_lead|={abs(live_match.radiant_lead)} > {max_abs_gold_lead}")
    total_kills = live_match.radiant_score + live_match.dire_score
    if total_kills > max_total_kills:
        reasons.append(f"total_kills={total_kills} > {max_total_kills}")

    if reasons:
        return False, "Entrada não neutra (" + ", ".join(reasons) + ")"
    return True, "Entrada neutra válida"


def match_live_game_to_polymarket(
    live_match: LiveDotaMatch,
    events: Iterable[PolymarketEvent],
    seen_market_ids: Optional[Set[str]] = None,
    max_game_time: int = 240,
    max_abs_gold_lead: int = 1000,
    max_total_kills: int = 2,
) -> Optional[MatchedMarket]:
    """Casa uma partida ao vivo com o próximo mercado Game X Winner aberto no Polymarket."""
    if not live_match.radiant_team or not live_match.dire_team:
        return None

    seen = seen_market_ids or set()

    for ev in events:
        if ev.ended:
            continue

        open_map_markets: List[PolymarketMarket] = sorted(
            [
                m for m in ev.markets
                if m.market_type == "map_winner"
                and m.accepting_orders
                and not m.closed
                and len(m.outcomes) >= 2
                and len(m.token_ids) >= 2
                and m.market_id not in seen
            ],
            key=lambda x: (x.game_number if x.game_number is not None else 999),
        )

        for market in open_map_markets:
            out0, out1 = market.outcomes[0], market.outcomes[1]
            if teams_match(live_match.radiant_team, out0) and teams_match(live_match.dire_team, out1):
                rad_idx, dire_idx = 0, 1
            elif teams_match(live_match.radiant_team, out1) and teams_match(live_match.dire_team, out0):
                rad_idx, dire_idx = 1, 0
            else:
                continue

            is_neutral, reason = check_neutral_entry(
                live_match,
                max_game_time=max_game_time,
                max_abs_gold_lead=max_abs_gold_lead,
                max_total_kills=max_total_kills,
            )
            return MatchedMarket(
                live_match=live_match,
                event=ev,
                market=market,
                radiant_outcome_index=rad_idx,
                dire_outcome_index=dire_idx,
                is_neutral_entry=is_neutral,
                neutrality_reason=reason,
            )

    return None
