"""Cliente somente leitura para as APIs públicas do Polymarket (Gamma + CLOB) focado em Dota 2."""

from dataclasses import dataclass, field
import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple
import requests

logger = logging.getLogger(__name__)

DOTA2_TAG_ID = "102366"
GAMMA_BASE_URL = "https://gamma-api.polymarket.com"
CLOB_BASE_URL = "https://clob.polymarket.com"

_GAME_RE = re.compile(r"\b(?:game|map)\s+(\d+)\b", re.IGNORECASE)
_SERIES_RE = re.compile(r"\b(?:bo[135]|match\s+winner|series\s+winner)\b", re.IGNORECASE)


@dataclass(frozen=True)
class OrderBookLevel:
    price: float
    size: float


@dataclass
class OrderBookSnapshot:
    token_id: str
    outcome: str
    bids: List[OrderBookLevel] = field(default_factory=list)
    asks: List[OrderBookLevel] = field(default_factory=list)
    best_bid: Optional[float] = None
    best_ask: Optional[float] = None
    spread: Optional[float] = None
    top5_depth_usd: float = 0.0
    tick_size: float = 0.01
    min_order_size: Optional[float] = None

    def bids_tuples(self) -> List[Tuple[float, float]]:
        return [(lvl.price, lvl.size) for lvl in self.bids]

    def asks_tuples(self) -> List[Tuple[float, float]]:
        return [(lvl.price, lvl.size) for lvl in self.asks]


@dataclass
class PolymarketMarket:
    market_id: str
    question: str
    slug: str
    market_type: str  # 'map_winner', 'series_winner', 'other'
    game_number: Optional[int]
    outcomes: List[str]
    token_ids: List[str]
    accepting_orders: bool
    closed: bool
    outcome_prices: List[float]
    liquidity_usd: float
    volume_usd: float
    fee_rate: float
    taker_only: bool
    rebate_rate: float


@dataclass
class PolymarketEvent:
    event_id: str
    title: str
    slug: str
    start_time: Optional[str]
    live: bool
    ended: bool
    pandascore_match_id: Optional[int]
    grid_series_id: Optional[str]
    league: Optional[str]
    markets: List[PolymarketMarket] = field(default_factory=list)


def _parse_json_list(value: Any) -> List[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, list) else []
        except Exception:
            return []
    return []


_PROP_KEYWORDS = (
    "roshan", "kill", "tower", "duration", "first blood", "first-blood",
    "daytime", "barracks", "rampage", "aegis", "courier", "handicap",
    "over/under", "o/u", "total",
)


def _parse_market_type_and_game(question: str, slug: str = "") -> Tuple[str, Optional[int]]:
    text = f"{question} {slug}"
    lower = text.lower()
    is_prop = any(kw in lower for kw in _PROP_KEYWORDS)
    m_game = _GAME_RE.search(text)
    if m_game and not is_prop and ("winner" in lower or re.search(r"(?:^|-)game\d+$", slug.lower())):
        return "map_winner", int(m_game.group(1))
    if _SERIES_RE.search(text) and not is_prop:
        return "series_winner", None
    return "other", None


class PolymarketClient:
    """Cliente HTTP síncrono (somente leitura) para Gamma API e CLOB API."""

    def __init__(
        self,
        gamma_url: str = GAMMA_BASE_URL,
        clob_url: str = CLOB_BASE_URL,
        timeout: int = 15,
        session: Optional[requests.Session] = None,
    ):
        self.gamma_url = gamma_url.rstrip("/")
        self.clob_url = clob_url.rstrip("/")
        self.timeout = timeout
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": "AegisDraft-Polymarket/1.0"})

    @staticmethod
    def parse_market_payload(m: Dict[str, Any]) -> PolymarketMarket:
        question = str(m.get("question") or "")
        slug = str(m.get("slug") or "")
        market_type, game_number = _parse_market_type_and_game(question, slug)

        outcomes = [str(x) for x in _parse_json_list(m.get("outcomes"))]
        token_ids = [str(x) for x in _parse_json_list(m.get("clobTokenIds"))]
        raw_prices = _parse_json_list(m.get("outcomePrices"))
        outcome_prices: List[float] = []
        for p in raw_prices:
            try:
                outcome_prices.append(float(p))
            except (TypeError, ValueError):
                pass

        fee_sched = m.get("feeSchedule") or {}
        if isinstance(fee_sched, str):
            try:
                fee_sched = json.loads(fee_sched)
            except Exception:
                fee_sched = {}

        return PolymarketMarket(
            market_id=str(m.get("id") or ""),
            question=question,
            slug=slug,
            market_type=market_type,
            game_number=game_number,
            outcomes=outcomes,
            token_ids=token_ids,
            accepting_orders=bool(m.get("acceptingOrders")),
            closed=bool(m.get("closed")),
            outcome_prices=outcome_prices,
            liquidity_usd=float(m.get("liquidityNum") or m.get("liquidity") or 0.0),
            volume_usd=float(m.get("volumeNum") or m.get("volume") or 0.0),
            fee_rate=float(fee_sched.get("rate", 0.05) if isinstance(fee_sched, dict) else 0.05),
            taker_only=bool(fee_sched.get("takerOnly", True) if isinstance(fee_sched, dict) else True),
            rebate_rate=float(fee_sched.get("rebateRate", 0.0) if isinstance(fee_sched, dict) else 0.0),
        )

    @classmethod
    def parse_event_payload(cls, ev: Dict[str, Any]) -> PolymarketEvent:
        meta = ev.get("eventMetadata") or {}
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except Exception:
                meta = {}

        ps_id = meta.get("pandascoreMatchId") or ev.get("gameId")
        try:
            ps_id = int(ps_id) if ps_id is not None else None
        except (TypeError, ValueError):
            ps_id = None

        markets = [cls.parse_market_payload(m) for m in (ev.get("markets") or [])]
        return PolymarketEvent(
            event_id=str(ev.get("id") or ""),
            title=str(ev.get("title") or ""),
            slug=str(ev.get("slug") or ""),
            start_time=ev.get("startTime") or ev.get("startDate"),
            live=bool(ev.get("live")),
            ended=bool(ev.get("ended")),
            pandascore_match_id=ps_id,
            grid_series_id=meta.get("gridSeriesId"),
            league=meta.get("league"),
            markets=markets,
        )

    @staticmethod
    def parse_order_book_payload(payload: Dict[str, Any], token_id: str, outcome: str = "") -> OrderBookSnapshot:
        bids = []
        for b in payload.get("bids") or []:
            try:
                bids.append(OrderBookLevel(price=float(b["price"]), size=float(b["size"])))
            except (KeyError, TypeError, ValueError):
                continue
        asks = []
        for a in payload.get("asks") or []:
            try:
                asks.append(OrderBookLevel(price=float(a["price"]), size=float(a["size"])))
            except (KeyError, TypeError, ValueError):
                continue

        bids.sort(key=lambda x: x.price, reverse=True)
        asks.sort(key=lambda x: x.price)

        best_bid = bids[0].price if bids else None
        best_ask = asks[0].price if asks else None
        spread = round(best_ask - best_bid, 4) if (best_bid is not None and best_ask is not None) else None
        top5_bid = sum(x.price * x.size for x in bids[:5])
        top5_ask = sum(x.price * x.size for x in asks[:5])

        try:
            tick_size = float(payload.get("tick_size") or 0.01)
        except (TypeError, ValueError):
            tick_size = 0.01
        if not (0.0 < tick_size < 0.5):
            tick_size = 0.01
        try:
            min_order_size = float(payload["min_order_size"]) if payload.get("min_order_size") is not None else None
        except (TypeError, ValueError):
            min_order_size = None

        return OrderBookSnapshot(
            token_id=str(token_id),
            outcome=outcome,
            bids=bids,
            asks=asks,
            best_bid=best_bid,
            best_ask=best_ask,
            spread=spread,
            top5_depth_usd=round(top5_bid + top5_ask, 2),
            tick_size=tick_size,
            min_order_size=min_order_size,
        )

    def list_dota2_events(self, active_only: bool = True, limit: int = 50) -> List[PolymarketEvent]:
        """Lista eventos de Dota 2 da Gamma API usando a tag oficial (102366)."""
        params: Dict[str, Any] = {
            "tag_id": DOTA2_TAG_ID,
            "order": "startTime",
            "ascending": "false",
            "limit": limit,
        }
        if active_only:
            params["active"] = "true"
            params["closed"] = "false"

        resp = self.session.get(f"{self.gamma_url}/events", params=params, timeout=self.timeout)
        resp.raise_for_status()
        raw_events = resp.json() or []
        events = [self.parse_event_payload(ev) for ev in raw_events]
        if active_only:
            events = [ev for ev in events if not ev.ended]
        return events

    def get_market_by_id(self, market_id: str) -> Optional[PolymarketMarket]:
        """Consulta um mercado específico por ID (útil para liquidação automática)."""
        resp = self.session.get(f"{self.gamma_url}/markets/{market_id}", timeout=self.timeout)
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        data = resp.json()
        return self.parse_market_payload(data) if data else None

    def get_order_book(self, token_id: str, outcome: str = "") -> OrderBookSnapshot:
        """Consulta a profundidade do livro de ofertas no CLOB para um token_id."""
        resp = self.session.get(f"{self.clob_url}/book", params={"token_id": token_id}, timeout=self.timeout)
        resp.raise_for_status()
        return self.parse_order_book_payload(resp.json() or {}, token_id=token_id, outcome=outcome)


def main():
    import sys
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    client = PolymarketClient()
    events = client.list_dota2_events(active_only=True, limit=50)
    print(f"Eventos ativos de Dota 2 no Polymarket: {len(events)}")
    for ev in events[:10]:
        map_markets = [m for m in ev.markets if m.market_type == "map_winner" and m.accepting_orders]
        print(f"\n- {ev.title} | PS_ID={ev.pandascore_match_id} | live={ev.live} | mapas_abertos={len(map_markets)}")
        for m in map_markets[:3]:
            print(f"    [{m.market_id}] {m.question} (Liq=${m.liquidity_usd:,.2f}, fee={m.fee_rate})")
            for idx, tid in enumerate(m.token_ids[:2]):
                label = m.outcomes[idx] if idx < len(m.outcomes) else f"Outcome_{idx}"
                book = client.get_order_book(tid, outcome=label)
                print(
                    f"      {label}: Bid={book.best_bid} | Ask={book.best_ask} | "
                    f"Spread={book.spread} | Top5=${book.top5_depth_usd:,.2f}"
                )


if __name__ == "__main__":
    main()
