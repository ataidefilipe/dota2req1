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


def is_market_decided(market: PolymarketMarket, low: float = 0.03, high: float = 0.97) -> bool:
    """Mapa já decidido mas ainda não resolvido (ex.: 0.999/0.001 aceitando ordens)."""
    prices = [p for p in (market.outcome_prices or [])[:2] if p is not None]
    if len(prices) < 2:
        return False
    return max(prices) >= high or min(prices) <= low


def _team_orientation(live_match: LiveDotaMatch, market: PolymarketMarket) -> Optional[Tuple[int, int]]:
    out0, out1 = market.outcomes[0], market.outcomes[1]
    if teams_match(live_match.radiant_team, out0) and teams_match(live_match.dire_team, out1):
        return 0, 1
    if teams_match(live_match.radiant_team, out1) and teams_match(live_match.dire_team, out0):
        return 1, 0
    return None


def find_market_for_live_game(
    live_match: LiveDotaMatch,
    events: Iterable[PolymarketEvent],
    seen_market_ids: Optional[Set[str]] = None,
    max_game_time: int = 240,
    max_abs_gold_lead: int = 1000,
    max_total_kills: int = 2,
) -> Tuple[Optional[MatchedMarket], str]:
    """Casa a partida ao vivo com o mercado Game X Winner correto e explica a decisão.

    Regras:
    - mapas já decididos (preço >= 0.97 ou <= 0.03) são ignorados, mesmo aceitando ordens;
    - o jogo atual é o mapa não decidido de menor número (ou o número informado pela fonte
      ao vivo via placar da série);
    - se esse mapa já foi negociado (``seen``), a partida é um remake ou o mesmo jogo, e
      NÃO é deslocada para o mapa seguinte.
    """
    if not live_match.radiant_team or not live_match.dire_team:
        return None, "missing_team_names"

    seen = seen_market_ids or set()
    found_event_with_teams = False

    for ev in events:
        if ev.ended:
            continue

        map_markets: List[PolymarketMarket] = sorted(
            [
                m for m in ev.markets
                if m.market_type == "map_winner"
                and len(m.outcomes) >= 2
                and len(m.token_ids) >= 2
            ],
            key=lambda x: (x.game_number if x.game_number is not None else 999),
        )
        oriented = [(m, _team_orientation(live_match, m)) for m in map_markets]
        oriented = [(m, o) for m, o in oriented if o is not None]
        if not oriented:
            continue
        found_event_with_teams = True

        pending = [
            (m, o) for m, o in oriented
            if not m.closed and m.accepting_orders and not is_market_decided(m)
        ]
        if not pending:
            return None, f"event={ev.event_id}: nenhum mapa pendente"

        if live_match.series_game_number is not None:
            target = [(m, o) for m, o in pending if m.game_number == live_match.series_game_number]
            if not target:
                return None, (
                    f"event={ev.event_id}: mapa G{live_match.series_game_number} (placar da série) "
                    "não está pendente"
                )
            market, (rad_idx, dire_idx) = target[0]
        else:
            market, (rad_idx, dire_idx) = pending[0]

        if market.market_id in seen:
            return None, (
                f"event={ev.event_id}: mapa G{market.game_number} já negociado "
                f"(remake ou mesmo jogo; match_id={live_match.match_id})"
            )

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
        ), "matched"

    return None, "no_event_for_teams" if not found_event_with_teams else "no_market"


def match_live_game_to_polymarket(
    live_match: LiveDotaMatch,
    events: Iterable[PolymarketEvent],
    seen_market_ids: Optional[Set[str]] = None,
    max_game_time: int = 240,
    max_abs_gold_lead: int = 1000,
    max_total_kills: int = 2,
) -> Optional[MatchedMarket]:
    """Casa uma partida ao vivo com o mercado Game X Winner do jogo atual no Polymarket."""
    matched, _ = find_market_for_live_game(
        live_match,
        events,
        seen_market_ids=seen_market_ids,
        max_game_time=max_game_time,
        max_abs_gold_lead=max_abs_gold_lead,
        max_total_kills=max_total_kills,
    )
    return matched
