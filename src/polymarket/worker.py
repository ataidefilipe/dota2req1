"""Worker 24/7 de Paper Trading no Polymarket com descoberta, inferência, CLOB e liquidação automática."""

import argparse
import logging
import time
from typing import Any, Dict, List, Optional
import requests

from ..betting.engine import evaluate_clob_opportunity
from ..config import Config
from ..model.predict import WinPredictor
from ..model.predict_nn import NeuralWinPredictor
from .client import PolymarketClient, PolymarketEvent
from .live_watcher import LiveWatcher
from .matcher import match_live_game_to_polymarket
from .storage import PaperTradeStorage

logger = logging.getLogger(__name__)


def _book_midpoint(best_bid: Optional[float], best_ask: Optional[float]) -> Optional[float]:
    if best_bid is not None and best_ask is not None:
        return round(0.5 * (best_bid + best_ask), 4)
    if best_ask is not None:
        return round(best_ask, 4)
    if best_bid is not None:
        return round(best_bid, 4)
    return None


def _compute_binary_pnl(is_actionable: bool, stake_usd: float, entry_price: Optional[float], chosen_side: Optional[str], winner_side: str) -> float:
    if not is_actionable or not stake_usd or stake_usd <= 0.0 or not entry_price or entry_price <= 0.0 or not chosen_side:
        return 0.0
    if chosen_side == winner_side:
        return round(stake_usd * (1.0 / entry_price - 1.0), 2)
    return round(-stake_usd, 2)


class PaperTradingWorker:
    """Orquestra descoberta no Polymarket, captura de jogos ao vivo, inferência e liquidação."""

    def __init__(
        self,
        client: Optional[PolymarketClient] = None,
        watcher: Optional[LiveWatcher] = None,
        storage: Optional[PaperTradeStorage] = None,
        lr_predictor: Optional[WinPredictor] = None,
        nn_predictor: Optional[NeuralWinPredictor] = None,
        webhook_url: Optional[str] = None,
        patch_id: Optional[int] = None,
    ):
        self.client = client or PolymarketClient()
        self.watcher = watcher or LiveWatcher()
        self.storage = storage or PaperTradeStorage()
        self.lr_predictor = lr_predictor
        self.nn_predictor = nn_predictor
        self.webhook_url = webhook_url if webhook_url is not None else Config.ALERT_WEBHOOK_URL
        self.patch_id = patch_id if patch_id is not None else Config.TARGET_PATCH
        self._cached_events: List[PolymarketEvent] = []
        self._last_discovery_ts: float = 0.0
        self._logged_unmatched_ids: set[int] = set()
        self._matched_match_ids: set[int] = set()

    def _ensure_predictors_loaded(self) -> None:
        if self.lr_predictor is None:
            self.lr_predictor = WinPredictor()
            self.lr_predictor.load()
        elif getattr(self.lr_predictor, "model", None) is None and hasattr(self.lr_predictor, "load"):
            self.lr_predictor.load()

        if self.nn_predictor is None:
            self.nn_predictor = NeuralWinPredictor()
            self.nn_predictor.load()
        elif getattr(self.nn_predictor, "model", None) is None and hasattr(self.nn_predictor, "load"):
            self.nn_predictor.load()

    def _send_alert(self, text: str) -> None:
        if not self.webhook_url:
            return
        try:
            requests.post(self.webhook_url, json={"content": text, "text": text}, timeout=10)
        except Exception as exc:
            logger.warning(f"Falha ao enviar alerta webhook: {exc}")

    def refresh_events(self) -> List[PolymarketEvent]:
        self._cached_events = self.client.list_dota2_events(active_only=True, limit=50)
        self._last_discovery_ts = time.time()
        return self._cached_events

    def settle_open_trades(self) -> int:
        open_trades = self.storage.get_open_trades()
        settled_count = 0
        for trade in open_trades:
            market_id = str(trade["market_id"])
            try:
                mkt = self.client.get_market_by_id(market_id)
            except Exception as exc:
                logger.warning(f"Erro ao consultar mercado {market_id} para liquidação: {exc}")
                continue

            if not mkt or not mkt.closed or len(mkt.outcome_prices) < 2:
                continue

            winner_idx = None
            for idx, price in enumerate(mkt.outcome_prices[:2]):
                if price >= 0.99:
                    winner_idx = idx
                    break
            if winner_idx is None:
                continue

            rad_idx = int(trade.get("radiant_outcome_index") or 0)
            winner_side = "radiant" if winner_idx == rad_idx else "dire"

            pnl_taker = _compute_binary_pnl(
                bool(trade.get("is_actionable_taker")),
                float(trade.get("stake_taker_usd") or 0.0),
                trade.get("effective_taker_price"),
                trade.get("chosen_side"),
                winner_side,
            )
            pnl_maker = _compute_binary_pnl(
                bool(trade.get("is_actionable_maker")),
                float(trade.get("stake_maker_usd") or 0.0),
                trade.get("maker_price"),
                trade.get("chosen_side"),
                winner_side,
            )

            self.storage.settle_trade(market_id, winner_side, pnl_taker, pnl_maker)
            settled_count += 1
            logger.info(
                f"[SETTLED] {trade.get('event_title')} (G{trade.get('game_number')}): "
                f"vencedor={winner_side} | PnL Maker=${pnl_maker:+.2f} | PnL Taker=${pnl_taker:+.2f}"
            )
            if trade.get("is_actionable_maker") or trade.get("is_actionable_taker"):
                self._send_alert(
                    f"[Aegis Paper Settlement] {trade.get('event_title')} G{trade.get('game_number')} -> "
                    f"{winner_side.upper()} venceu | Maker=${pnl_maker:+.2f} | Taker=${pnl_taker:+.2f}"
                )
        return settled_count

    def run_once(self, bankroll_usd: float = 1000.0, force_discovery: bool = True, run_settle: bool = True) -> Dict[str, Any]:
        self._ensure_predictors_loaded()
        errors_count = 0

        if force_discovery or not self._cached_events:
            try:
                self.refresh_events()
            except Exception as exc:
                logger.error(f"Erro na descoberta de eventos Polymarket: {exc}")
                errors_count += 1

        try:
            live_matches = self.watcher.fetch_matches()
        except Exception as exc:
            logger.error(f"Erro ao coletar partidas ao vivo: {exc}")
            live_matches = []
            errors_count += 1

        seen_markets = self.storage.get_seen_market_ids()
        seen_match_ids = self.storage.get_seen_match_ids()
        new_trades = 0

        for live in live_matches:
            if live.match_id in seen_match_ids:
                continue
            matched = match_live_game_to_polymarket(live, self._cached_events, seen_market_ids=seen_markets)
            if not matched:
                if (
                    live.match_id not in self._matched_match_ids
                    and live.match_id not in self._logged_unmatched_ids
                ):
                    self._logged_unmatched_ids.add(live.match_id)
                    logger.info(
                        f"[UNMATCHED] match_id={live.match_id} | source={live.source} | "
                        f"league={live.league_id} | {live.radiant_team} vs {live.dire_team} "
                        f"(game_time={live.game_time}s)"
                    )
                continue

            self._matched_match_ids.add(live.match_id)
            market = matched.market
            seen_markets.add(market.market_id)

            try:
                p_lr = float(self.lr_predictor.predict(
                    radiant_heroes=live.radiant_heroes,
                    dire_heroes=live.dire_heroes,
                    radiant_bans=live.radiant_bans or None,
                    dire_bans=live.dire_bans or None,
                    patch_id=self.patch_id,
                    radiant_team_id=live.radiant_team_id,
                    dire_team_id=live.dire_team_id,
                    rad_account_ids=live.radiant_account_ids or None,
                    dire_account_ids=live.dire_account_ids or None,
                ))
                p_nn = float(self.nn_predictor.predict(
                    radiant_heroes=live.radiant_heroes,
                    dire_heroes=live.dire_heroes,
                    radiant_bans=live.radiant_bans or None,
                    dire_bans=live.dire_bans or None,
                    patch_id=self.patch_id,
                    radiant_team_id=live.radiant_team_id,
                    dire_team_id=live.dire_team_id,
                    rad_account_ids=live.radiant_account_ids or None,
                    dire_account_ids=live.dire_account_ids or None,
                ))
                p_ens = 0.5 * (p_lr + p_nn)

                rad_token = market.token_ids[matched.radiant_outcome_index]
                dire_token = market.token_ids[matched.dire_outcome_index]
                rad_book = self.client.get_order_book(rad_token, outcome=live.radiant_team)
                dire_book = self.client.get_order_book(dire_token, outcome=live.dire_team)

                opp = evaluate_clob_opportunity(
                    p_model_radiant=p_ens,
                    rad_bids=rad_book.bids,
                    rad_asks=rad_book.asks,
                    dire_bids=dire_book.bids,
                    dire_asks=dire_book.asks,
                    bankroll_usd=bankroll_usd,
                    fee_rate=market.fee_rate,
                )

                raw_side = opp.best_side
                if raw_side == "dire":
                    side_eval = opp.dire_eval
                elif raw_side == "radiant":
                    side_eval = opp.radiant_eval
                else:
                    side_eval = opp.radiant_eval if opp.radiant_eval.ev_maker >= opp.dire_eval.ev_maker else opp.dire_eval

                actionable_taker = bool(opp.is_actionable_taker and matched.is_neutral_entry)
                actionable_maker = bool(opp.is_actionable_maker and matched.is_neutral_entry)
                chosen_side = opp.best_side if (actionable_taker or actionable_maker) else None
                preferred_mode = opp.preferred_mode if (actionable_taker or actionable_maker) else None

                record = {
                    "market_id": market.market_id,
                    "event_id": matched.event.event_id,
                    "event_title": matched.event.title,
                    "game_number": market.game_number,
                    "match_id": live.match_id,
                    "source": live.source,
                    "radiant_team": live.radiant_team,
                    "dire_team": live.dire_team,
                    "radiant_outcome_index": matched.radiant_outcome_index,
                    "radiant_heroes": live.radiant_heroes,
                    "dire_heroes": live.dire_heroes,
                    "game_time": live.game_time,
                    "radiant_lead": live.radiant_lead,
                    "total_kills": live.radiant_score + live.dire_score,
                    "is_neutral_entry": matched.is_neutral_entry,
                    "neutrality_reason": matched.neutrality_reason,
                    "p_lr": round(p_lr, 4),
                    "p_nn": round(p_nn, 4),
                    "p_ensemble": round(p_ens, 4),
                    "market_prob_radiant": _book_midpoint(rad_book.best_bid, rad_book.best_ask),
                    "chosen_side": chosen_side,
                    "preferred_mode": preferred_mode,
                    "best_bid": side_eval.best_bid,
                    "best_ask": side_eval.best_ask,
                    "spread": side_eval.spread,
                    "vwap_taker": side_eval.vwap_taker,
                    "effective_taker_price": side_eval.effective_taker_price,
                    "maker_price": side_eval.maker_price,
                    "fee_rate": market.fee_rate,
                    "ev_taker": side_eval.ev_taker,
                    "ev_maker": side_eval.ev_maker,
                    "stake_taker_usd": side_eval.stake_taker_usd,
                    "stake_maker_usd": side_eval.stake_maker_usd,
                    "is_actionable_taker": actionable_taker,
                    "is_actionable_maker": actionable_maker,
                    "status": "open",
                }
                inserted = self.storage.insert_paper_trade(record)
                if inserted:
                    seen_match_ids.add(live.match_id)
                    new_trades += 1
                    logger.info(
                        f"[PAPER TRADE] {matched.event.title} G{market.game_number} | source={live.source} | "
                        f"P(Rad)={p_ens:.2%} | Neutral={matched.is_neutral_entry} | "
                        f"Actionable(M/T)={actionable_maker}/{actionable_taker} | {opp.reason}"
                    )
                    if actionable_maker or actionable_taker:
                        self._send_alert(
                            f"[Aegis Paper Entry] {matched.event.title} G{market.game_number} | "
                            f"Side={chosen_side} ({preferred_mode}) | P(Rad)={p_ens:.1%} | "
                            f"EV_maker={side_eval.ev_maker:+.1%} | EV_taker={side_eval.ev_taker:+.1%} | "
                            f"Neutral={matched.is_neutral_entry}"
                        )
            except Exception as exc:
                logger.error(f"Erro ao processar match {live.match_id} / market {market.market_id}: {exc}")
                errors_count += 1

        settled_trades = 0
        if run_settle:
            try:
                settled_trades = self.settle_open_trades()
            except Exception as exc:
                logger.error(f"Erro na etapa de liquidação: {exc}")
                errors_count += 1

        self.storage.record_heartbeat(
            active_events=len(self._cached_events),
            live_matches=len(live_matches),
            new_trades=new_trades,
            settled_trades=settled_trades,
            errors_count=errors_count,
            status_note="ok" if errors_count == 0 else f"{errors_count} errors",
        )
        return {
            "active_events": len(self._cached_events),
            "live_matches": len(live_matches),
            "new_trades": new_trades,
            "settled_trades": settled_trades,
            "errors_count": errors_count,
        }

    def run_loop(
        self,
        poll_seconds: int = 20,
        discovery_seconds: int = 300,
        settle_seconds: int = 600,
        bankroll_usd: float = 1000.0,
    ) -> None:
        enabled_providers = [
            p.__class__.__name__
            for p in getattr(self.watcher, "providers", [])
            if getattr(p, "enabled", True)
        ]
        logger.info(
            f"Iniciando PaperTradingWorker 24/7 (poll={poll_seconds}s, discovery={discovery_seconds}s, "
            f"settle={settle_seconds}s, patch={self.patch_id}, bankroll=${bankroll_usd:.2f}, "
            f"providers={enabled_providers})"
        )
        last_settle_ts = 0.0
        try:
            while True:
                now = time.time()
                do_discovery = (now - self._last_discovery_ts) >= discovery_seconds or not self._cached_events
                do_settle = (now - last_settle_ts) >= settle_seconds
                summary = self.run_once(
                    bankroll_usd=bankroll_usd,
                    force_discovery=do_discovery,
                    run_settle=do_settle,
                )
                if do_settle:
                    last_settle_ts = now
                logger.info(f"Ciclo worker concluído: {summary}")

                # Se não houver jogos ativos ou eventos abertos, espaça o polling para economizar chamadas
                sleep_for = poll_seconds if summary["active_events"] > 0 else max(poll_seconds, 120)
                time.sleep(sleep_for)
        except KeyboardInterrupt:
            logger.info("Worker interrompido manualmente pelo usuário.")


def main():
    from ..logger import setup_logging
    setup_logging()

    parser = argparse.ArgumentParser(description="Worker de Paper Trading Dota 2 x Polymarket")
    parser.add_argument("--once", action="store_true", help="Executa apenas 1 ciclo e encerra")
    parser.add_argument("--bankroll", type=float, default=1000.0, help="Banca simulada em USDC (default: 1000)")
    parser.add_argument("--poll-seconds", type=int, default=20, help="Intervalo entre ciclos ao vivo (s)")
    parser.add_argument("--discovery-seconds", type=int, default=300, help="Intervalo de descoberta de eventos (s)")
    parser.add_argument("--settle-seconds", type=int, default=600, help="Intervalo de liquidação (s)")
    args = parser.parse_args()

    worker = PaperTradingWorker()
    if args.once:
        summary = worker.run_once(bankroll_usd=args.bankroll)
        print("Worker --once:", summary)
    else:
        worker.run_loop(
            poll_seconds=args.poll_seconds,
            discovery_seconds=args.discovery_seconds,
            settle_seconds=args.settle_seconds,
            bankroll_usd=args.bankroll,
        )


if __name__ == "__main__":
    main()
