"""Módulo de integração com Polymarket, live watchers, matching e paper trading."""

from .client import (
    OrderBookLevel,
    OrderBookSnapshot,
    PolymarketMarket,
    PolymarketEvent,
    PolymarketClient,
)
from .live_watcher import (
    LiveDotaMatch,
    StratzLiveProvider,
    SteamLiveProvider,
    OpenDotaLiveProvider,
    LiveWatcher,
)
from .matcher import (
    MatchedMarket,
    normalize_team_name,
    teams_match,
    check_neutral_entry,
    match_live_game_to_polymarket,
)
from .storage import PaperTradeStorage
from .worker import PaperTradingWorker

__all__ = [
    "OrderBookLevel",
    "OrderBookSnapshot",
    "PolymarketMarket",
    "PolymarketEvent",
    "PolymarketClient",
    "LiveDotaMatch",
    "StratzLiveProvider",
    "SteamLiveProvider",
    "OpenDotaLiveProvider",
    "LiveWatcher",
    "MatchedMarket",
    "normalize_team_name",
    "teams_match",
    "check_neutral_entry",
    "match_live_game_to_polymarket",
    "PaperTradeStorage",
    "PaperTradingWorker",
]
