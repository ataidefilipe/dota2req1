"""Worker 24/7 de Paper Trading no Polymarket com descoberta, inferência, CLOB e liquidação automática.

Fluxo por partida ao vivo casada com um mercado "Game X Winner":
1. ``p_model``: probabilidade do modelo (LR stacking; NN só se habilitada na política).
2. ``p_market``: probabilidade implícita dos dois livros do CLOB.
3. ``p*``: logit pooling entre mercado e modelo (``TradingPolicy.combine``).
4. Travas: horário de entrada, mercado decidido, liquidez, faixa de preço, edge em pp, EV,
   spread, profundidade e limites de exposição por mapa, série e aberta.
5. Snapshots do livro na entrada, na buzina e em +60/+180/+300 s para medir CLV e
   simular o fill de ordens maker (Fase 1).
"""

import argparse
import json
import logging
import time
from typing import Any, Dict, List, Optional, Sequence

import requests

from ..betting.engine import evaluate_clob_opportunity
from ..betting.policy import (
    POLICY_VERSION,
    TradingPolicy,
    available_stake_usd,
    entry_timing_ok,
    market_prob_from_books,
)
from ..config import Config
from .client import OrderBookSnapshot, PolymarketClient, PolymarketEvent
from .live_watcher import LiveDotaMatch, LiveWatcher
from .matcher import find_market_for_live_game, is_market_decided
from .storage import PaperTradeStorage

logger = logging.getLogger(__name__)

# Checkpoints de game_time (s) para snapshots pós-entrada (CLV)
SNAPSHOT_CHECKPOINTS = (("horn", 0), ("g60", 60), ("g180", 180), ("g300", 300))


def _book_midpoint(best_bid: Optional[float], best_ask: Optional[float]) -> Optional[float]:
    if best_bid is not None and best_ask is not None:
        return round(0.5 * (best_bid + best_ask), 4)
    if best_ask is not None:
        return round(best_ask, 4)
    if best_bid is not None:
        return round(best_bid, 4)
    return None


def _compute_binary_pnl(
    is_actionable: bool,
    stake_usd: float,
    entry_price: Optional[float],
    chosen_side: Optional[str],
    winner_side: str,
    payout_per_share: Optional[float] = None,
) -> float:
    """PnL de uma compra binária. ``payout_per_share`` sobrescreve o resultado (ex.: 0.5 em 50-50)."""
    if not is_actionable or not stake_usd or stake_usd <= 0.0 or not entry_price or entry_price <= 0.0 or not chosen_side:
        return 0.0
    if payout_per_share is None:
        payout_per_share = 1.0 if chosen_side == winner_side else 0.0
    return round(stake_usd * (payout_per_share / entry_price - 1.0), 2)


def resolve_market_outcome(outcome_prices: Sequence[float], radiant_outcome_index: int) -> Optional[Dict[str, Any]]:
    """Interpreta preços finais de um mercado fechado.

    Retorna ``{"winner_side": "radiant"|"dire"|"split", "radiant_payout": 1|0|0.5}`` ou ``None``
    se o mercado ainda não tem resolução legível.
    """
    prices = list(outcome_prices or [])[:2]
    if len(prices) < 2:
        return None
    for idx, price in enumerate(prices):
        if price >= 0.99:
            winner_side = "radiant" if idx == radiant_outcome_index else "dire"
            return {"winner_side": winner_side, "radiant_payout": 1.0 if winner_side == "radiant" else 0.0}
    if all(abs(p - 0.5) <= 0.02 for p in prices):
        # Mapa não jogado / cancelado: mercado resolve 50-50 ($0.50 por share)
        return {"winner_side": "split", "radiant_payout": 0.5}
    return None


class PaperTradingWorker:
    """Orquestra descoberta no Polymarket, captura de jogos ao vivo, inferência e liquidação."""

    def __init__(
        self,
        client: Optional[PolymarketClient] = None,
        watcher: Optional[LiveWatcher] = None,
        storage: Optional[PaperTradeStorage] = None,
        lr_predictor: Optional[Any] = None,
        nn_predictor: Optional[Any] = None,
        webhook_url: Optional[str] = None,
        patch_id: Optional[int] = None,
        policy: Optional[TradingPolicy] = None,
        rating_updater: Optional[Any] = None,
    ):
        self.client = client or PolymarketClient()
        self.watcher = watcher or LiveWatcher()
        self.storage = storage or PaperTradeStorage()
        self.lr_predictor = lr_predictor
        self.nn_predictor = nn_predictor
        self.webhook_url = webhook_url if webhook_url is not None else Config.ALERT_WEBHOOK_URL
        self.patch_id = patch_id if patch_id is not None else Config.TARGET_PATCH
        self.policy = policy or TradingPolicy.from_env()
        self.rating_updater = rating_updater
        self._cached_events: List[PolymarketEvent] = []
        self._last_discovery_ts: float = 0.0
        self._logged_unmatched_ids: set[int] = set()
        self._matched_match_ids: set[int] = set()

    # ------------------------------------------------------------------ setup

    def _ensure_predictors_loaded(self) -> None:
        if self.lr_predictor is None:
            from ..model.predict import WinPredictor

            self.lr_predictor = WinPredictor()
            self.lr_predictor.load()
        elif getattr(self.lr_predictor, "model", None) is None and hasattr(self.lr_predictor, "load"):
            self.lr_predictor.load()

        if not self.policy.use_nn:
            return
        if self.nn_predictor is None:
            from ..model.predict_nn import NeuralWinPredictor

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

    # ------------------------------------------------------------- inferência

    def _predict_model(self, live: LiveDotaMatch) -> Dict[str, Optional[float]]:
        kwargs = dict(
            radiant_heroes=live.radiant_heroes,
            dire_heroes=live.dire_heroes,
            radiant_bans=live.radiant_bans or None,
            dire_bans=live.dire_bans or None,
            patch_id=self.patch_id,
            radiant_team_id=live.radiant_team_id,
            dire_team_id=live.dire_team_id,
            rad_account_ids=live.radiant_account_ids or None,
            dire_account_ids=live.dire_account_ids or None,
        )
        p_lr = float(self.lr_predictor.predict(
            **kwargs,
            current_ts=int(time.time()),
            league_id=live.league_id,
            series_game_number=live.series_game_number,
            series_score_diff=getattr(live, "series_score_diff", None),
        ))
        p_nn: Optional[float] = None
        p_model = p_lr
        if self.policy.use_nn and self.nn_predictor is not None:
            p_nn = float(self.nn_predictor.predict(**kwargs))
            w = min(1.0, max(0.0, self.policy.nn_weight))
            p_model = (1.0 - w) * p_lr + w * p_nn
        return {"p_lr": p_lr, "p_nn": p_nn, "p_model": p_model}

    # -------------------------------------------------------------- snapshots

    def _snapshot_record(
        self,
        market_id: str,
        event_id: str,
        match_id: Optional[int],
        label: str,
        game_time: Optional[int],
        rad_book: OrderBookSnapshot,
        dire_book: OrderBookSnapshot,
    ) -> Dict[str, Any]:
        return {
            "market_id": market_id,
            "event_id": event_id,
            "match_id": match_id,
            "label": label,
            "game_time": game_time,
            "rad_best_bid": rad_book.best_bid,
            "rad_best_ask": rad_book.best_ask,
            "dire_best_bid": dire_book.best_bid,
            "dire_best_ask": dire_book.best_ask,
            "p_market_radiant": market_prob_from_books(
                rad_book.best_bid, rad_book.best_ask, dire_book.best_bid, dire_book.best_ask
            ),
        }

    def record_followup_snapshots(self, live_matches: Sequence[LiveDotaMatch]) -> int:
        """Grava snapshots do livro em checkpoints de game_time para trades abertos (CLV)."""
        open_trades = self.storage.get_open_trades()
        by_match = {int(t["match_id"]): t for t in open_trades if t.get("match_id") is not None}
        written = 0
        for live in live_matches:
            trade = by_match.get(int(live.match_id))
            if not trade:
                continue
            market_id = str(trade["market_id"])
            done = self.storage.get_snapshot_labels(market_id)
            due = [label for label, t in SNAPSHOT_CHECKPOINTS if live.game_time >= t and label not in done]
            if not due:
                continue
            market = self._find_cached_market(market_id)
            if market is None or len(market.token_ids) < 2:
                continue
            rad_idx = int(trade.get("radiant_outcome_index") or 0)
            try:
                rad_book = self.client.get_order_book(market.token_ids[rad_idx], outcome="radiant")
                dire_book = self.client.get_order_book(market.token_ids[1 - rad_idx], outcome="dire")
            except Exception as exc:
                logger.warning(f"Falha ao capturar snapshot {market_id}: {exc}")
                continue
            for label in due:
                self.storage.insert_snapshot(
                    self._snapshot_record(
                        market_id, str(trade.get("event_id")), live.match_id, label, live.game_time, rad_book, dire_book
                    )
                )
                written += 1
        return written

    def record_pre_draft_snapshots(self) -> int:
        """Snapshot do próximo mapa pendente de eventos ao vivo (preço antes/durante o draft)."""
        seen = self.storage.get_seen_market_ids()
        written = 0
        for ev in self._cached_events:
            if not ev.live or ev.ended:
                continue
            pending = sorted(
                [
                    m for m in ev.markets
                    if m.market_type == "map_winner"
                    and m.accepting_orders
                    and not m.closed
                    and not is_market_decided(m)
                    and len(m.token_ids) >= 2
                ],
                key=lambda m: (m.game_number if m.game_number is not None else 999),
            )
            if not pending or pending[0].market_id in seen:
                continue
            market = pending[0]
            try:
                book0 = self.client.get_order_book(market.token_ids[0], outcome=market.outcomes[0])
                book1 = self.client.get_order_book(market.token_ids[1], outcome=market.outcomes[1])
            except Exception as exc:
                logger.warning(f"Falha no snapshot pré-draft {market.market_id}: {exc}")
                continue
            # Antes do draft não se sabe quem é Radiant: grava o outcome 0 nas colunas rad_*
            self.storage.insert_snapshot(
                self._snapshot_record(market.market_id, ev.event_id, None, "pre_outcome0", None, book0, book1)
            )
            written += 1
        return written

    def _find_cached_market(self, market_id: str):
        for ev in self._cached_events:
            for m in ev.markets:
                if m.market_id == market_id:
                    return m
        try:
            return self.client.get_market_by_id(market_id)
        except Exception:
            return None

    # ------------------------------------------------------------- liquidação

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

            rad_idx = int(trade.get("radiant_outcome_index") or 0)
            outcome = resolve_market_outcome(mkt.outcome_prices, rad_idx)
            if outcome is None:
                continue

            winner_side = outcome["winner_side"]
            rad_payout = outcome["radiant_payout"]
            chosen = trade.get("chosen_side")
            side_payout = None
            if chosen == "radiant":
                side_payout = rad_payout
            elif chosen == "dire":
                side_payout = 1.0 - rad_payout

            pnl_taker = _compute_binary_pnl(
                bool(trade.get("is_actionable_taker")),
                float(trade.get("stake_taker_usd") or 0.0),
                trade.get("effective_taker_price"),
                chosen,
                winner_side,
                payout_per_share=side_payout,
            )
            pnl_maker = _compute_binary_pnl(
                bool(trade.get("is_actionable_maker")),
                float(trade.get("stake_maker_usd") or 0.0),
                trade.get("maker_price"),
                chosen,
                winner_side,
                payout_per_share=side_payout,
            )

            self.storage.settle_trade(market_id, winner_side, pnl_taker, pnl_maker, payout=rad_payout)
            settled_count += 1
            logger.info(
                f"[SETTLED] {trade.get('event_title')} (G{trade.get('game_number')}): "
                f"vencedor={winner_side} | PnL Maker=${pnl_maker:+.2f} | PnL Taker=${pnl_taker:+.2f}"
            )
            if self.rating_updater is not None and winner_side in ("radiant", "dire"):
                try:
                    if self.rating_updater.update_from_trade(trade, winner_side):
                        self.storage.mark_rating_updated(market_id)
                except Exception as exc:
                    logger.warning(f"Falha ao atualizar rating online com {market_id}: {exc}")
            if trade.get("is_actionable_maker") or trade.get("is_actionable_taker"):
                self._send_alert(
                    f"[Aegis Paper Settlement] {trade.get('event_title')} G{trade.get('game_number')} -> "
                    f"{winner_side.upper()} | Maker=${pnl_maker:+.2f} | Taker=${pnl_taker:+.2f}"
                )
        return settled_count

    # ---------------------------------------------------------------- entrada

    def _evaluate_entry(
        self,
        live: LiveDotaMatch,
        matched: Any,
        bankroll_usd: float,
    ) -> Dict[str, Any]:
        policy = self.policy
        market = matched.market
        preds = self._predict_model(live)
        p_model = preds["p_model"]

        rad_token = market.token_ids[matched.radiant_outcome_index]
        dire_token = market.token_ids[matched.dire_outcome_index]
        rad_book = self.client.get_order_book(rad_token, outcome=live.radiant_team)
        dire_book = self.client.get_order_book(dire_token, outcome=live.dire_team)

        p_market = market_prob_from_books(rad_book.best_bid, rad_book.best_ask, dire_book.best_bid, dire_book.best_ask)
        pre_blocks: List[str] = []
        if not matched.is_neutral_entry:
            pre_blocks.append(matched.neutrality_reason)
        timing_ok, timing_reason = entry_timing_ok(live.game_time, live.delay, policy)
        if not timing_ok:
            pre_blocks.append(f"timing: {timing_reason}")
        if policy.is_decided(p_market):
            pre_blocks.append(f"mercado decidido ou sem livro (p_market={p_market})")
        if market.liquidity_usd < policy.min_liquidity_usd:
            pre_blocks.append(f"liquidez=${market.liquidity_usd:,.0f} < ${policy.min_liquidity_usd:,.0f}")

        series_exp = self.storage.get_event_exposure_usd(matched.event.event_id)
        open_exp = self.storage.get_open_exposure_usd()
        stake_cap = available_stake_usd(bankroll_usd, policy, series_exp, open_exp)
        if stake_cap < policy.min_order_usd:
            pre_blocks.append(
                f"limite de exposição (série=${series_exp:.2f}, aberta=${open_exp:.2f}, disponível=${stake_cap:.2f})"
            )

        p_star = policy.combine(p_model, p_market) if p_market is not None else p_model
        opp = evaluate_clob_opportunity(
            p_model_radiant=p_star,
            rad_bids=rad_book.bids,
            rad_asks=rad_book.asks,
            dire_bids=dire_book.bids,
            dire_asks=dire_book.asks,
            bankroll_usd=bankroll_usd,
            fee_rate=market.fee_rate,
            kelly_multiplier=policy.kelly_multiplier,
            max_stake_pct=max(0.0, stake_cap / bankroll_usd) if bankroll_usd > 0 else 0.0,
            min_ev=policy.min_ev,
            max_spread=policy.max_spread,
            min_depth_usd=policy.min_depth_usd,
            tick_size=rad_book.tick_size,
            market_prob_radiant=p_market,
            min_edge_pp=policy.min_edge_pp,
            min_price=policy.min_price,
            max_price=policy.max_price,
            allowed_sides=policy.allowed_sides(p_model),
        )

        if opp.best_side == "dire":
            side_eval = opp.dire_eval
        elif opp.best_side == "radiant":
            side_eval = opp.radiant_eval
        else:
            side_eval = opp.radiant_eval if opp.radiant_eval.ev_maker >= opp.dire_eval.ev_maker else opp.dire_eval

        actionable_taker = bool(opp.is_actionable_taker and not pre_blocks)
        actionable_maker = bool(opp.is_actionable_maker and not pre_blocks)
        chosen_side = opp.best_side if (actionable_taker or actionable_maker) else None
        preferred_mode = opp.preferred_mode if (actionable_taker or actionable_maker) else None
        block_reason = None
        if not (actionable_taker or actionable_maker):
            block_reason = "; ".join(pre_blocks + ([opp.reason] if not (opp.is_actionable_maker or opp.is_actionable_taker) else []))

        return {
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
            "radiant_bans": live.radiant_bans,
            "dire_bans": live.dire_bans,
            "radiant_account_ids": live.radiant_account_ids,
            "dire_account_ids": live.dire_account_ids,
            "radiant_team_id": live.radiant_team_id,
            "dire_team_id": live.dire_team_id,
            "league_id": live.league_id,
            "game_time": live.game_time,
            "delay_s": live.delay,
            "series_game_number": live.series_game_number,
            "radiant_lead": live.radiant_lead,
            "total_kills": live.radiant_score + live.dire_score,
            "is_neutral_entry": matched.is_neutral_entry and timing_ok,
            "neutrality_reason": matched.neutrality_reason if timing_ok else f"{matched.neutrality_reason}; {timing_reason}",
            "p_lr": round(preds["p_lr"], 4),
            "p_nn": round(preds["p_nn"], 4) if preds["p_nn"] is not None else None,
            "p_ensemble": round(p_model, 4),
            "p_model": round(p_model, 4),
            "p_market": p_market,
            "p_star": round(p_star, 4),
            "model_weight": policy.model_weight,
            "edge_pp": side_eval.edge_pp,
            "market_prob_radiant": p_market if p_market is not None else _book_midpoint(rad_book.best_bid, rad_book.best_ask),
            "chosen_side": chosen_side,
            "preferred_mode": preferred_mode,
            "best_bid": side_eval.best_bid,
            "best_ask": side_eval.best_ask,
            "spread": side_eval.spread,
            "vwap_taker": side_eval.vwap_taker,
            "effective_taker_price": side_eval.effective_taker_price,
            "maker_price": side_eval.maker_price,
            "fee_rate": market.fee_rate,
            "tick_size": rad_book.tick_size,
            "liquidity_usd": market.liquidity_usd,
            "ev_taker": side_eval.ev_taker,
            "ev_maker": side_eval.ev_maker,
            "stake_taker_usd": side_eval.stake_taker_usd if actionable_taker else 0.0,
            "stake_maker_usd": side_eval.stake_maker_usd if actionable_maker else 0.0,
            "is_actionable_taker": actionable_taker,
            "is_actionable_maker": actionable_maker,
            "block_reason": block_reason,
            "policy_version": POLICY_VERSION,
            "status": "open",
            "_reason": opp.reason,
            "_books": (rad_book, dire_book),
        }

    def run_once(self, bankroll_usd: float = 1000.0, force_discovery: bool = True, run_settle: bool = True) -> Dict[str, Any]:
        self._ensure_predictors_loaded()
        errors_count = 0

        if force_discovery or not self._cached_events:
            try:
                self.refresh_events()
                self.record_pre_draft_snapshots()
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
            matched, match_reason = find_market_for_live_game(
                live,
                self._cached_events,
                seen_market_ids=seen_markets,
                max_game_time=max(self.policy.max_game_time, 0),
            )
            if not matched:
                if (
                    live.match_id not in self._matched_match_ids
                    and live.match_id not in self._logged_unmatched_ids
                ):
                    self._logged_unmatched_ids.add(live.match_id)
                    logger.info(
                        f"[UNMATCHED] match_id={live.match_id} | source={live.source} | "
                        f"league={live.league_id} | {live.radiant_team} vs {live.dire_team} "
                        f"(game_time={live.game_time}s) | {match_reason}"
                    )
                    if "já negociado" in match_reason:
                        self._flag_possible_remake(live)
                continue

            self._matched_match_ids.add(live.match_id)
            market = matched.market
            seen_markets.add(market.market_id)

            try:
                record = self._evaluate_entry(live, matched, bankroll_usd)
                reason = record.pop("_reason")
                rad_book, dire_book = record.pop("_books")
                inserted = self.storage.insert_paper_trade(record)
                if inserted:
                    seen_match_ids.add(live.match_id)
                    new_trades += 1
                    self.storage.insert_snapshot(
                        self._snapshot_record(
                            market.market_id, matched.event.event_id, live.match_id, "entry", live.game_time, rad_book, dire_book
                        )
                    )
                    actionable = record["is_actionable_maker"] or record["is_actionable_taker"]
                    logger.info(
                        f"[PAPER TRADE] {matched.event.title} G{market.game_number} | source={live.source} | "
                        f"p_model={record['p_model']:.2%} p_mkt={record['p_market']} p*={record['p_star']:.2%} | "
                        f"Actionable(M/T)={record['is_actionable_maker']}/{record['is_actionable_taker']} | "
                        f"{reason if actionable else record.get('block_reason')}"
                    )
                    if actionable:
                        self._send_alert(
                            f"[Aegis Paper Entry] {matched.event.title} G{market.game_number} | "
                            f"Side={record['chosen_side']} ({record['preferred_mode']}) | "
                            f"p*={record['p_star']:.1%} vs mkt={record['p_market']} | "
                            f"edge={record['edge_pp']} | EV_maker={record['ev_maker']:+.1%}"
                        )
            except Exception as exc:
                logger.error(f"Erro ao processar match {live.match_id} / market {market.market_id}: {exc}")
                errors_count += 1

        try:
            self.record_followup_snapshots(live_matches)
        except Exception as exc:
            logger.warning(f"Erro ao gravar snapshots de acompanhamento: {exc}")

        settled_trades = 0
        if run_settle:
            try:
                settled_trades = self.settle_open_trades()
            except Exception as exc:
                logger.error(f"Erro na etapa de liquidação: {exc}")
                errors_count += 1
            if self.rating_updater is not None:
                try:
                    self.rating_updater.sync()
                except Exception as exc:
                    logger.warning(f"Falha na sincronização do rating online: {exc}")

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

    def _flag_possible_remake(self, live: LiveDotaMatch) -> None:
        """Marca o trade do mapa pendente como suspeito de remake (draft registrado pode não valer)."""
        for trade in self.storage.get_open_trades():
            same_teams = {str(trade.get("radiant_team")), str(trade.get("dire_team"))} == {live.radiant_team, live.dire_team}
            if same_teams and trade.get("match_id") != live.match_id:
                self.storage.flag_remake(str(trade["market_id"]))
                logger.warning(
                    f"[REMAKE?] {trade.get('event_title')} G{trade.get('game_number')}: "
                    f"novo match_id={live.match_id} (trade registrado com {trade.get('match_id')})"
                )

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
            f"providers={enabled_providers}, policy={json.dumps(self.policy.to_dict())})"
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


def load_production_predictor() -> Any:
    """Usa o modelo pro (Fase 3) quando seus artefatos existem; senão, o LR stacking legado."""
    try:
        from ..model.pro_model import ProMatchPredictor

        pro = ProMatchPredictor()
        if pro.available():
            pro.load()
            logger.info("Preditor de produção: ProMatchPredictor (Glicko + features pro densas).")
            return pro
    except Exception as exc:
        logger.warning(f"ProMatchPredictor indisponível ({exc}); usando LR legado.")
    from ..model.predict import WinPredictor

    legacy = WinPredictor()
    legacy.load()
    logger.info("Preditor de produção: WinPredictor (LR stacking legado).")
    return legacy


def main():
    from ..logger import setup_logging
    setup_logging()

    parser = argparse.ArgumentParser(description="Worker de Paper Trading Dota 2 x Polymarket")
    parser.add_argument("--once", action="store_true", help="Executa apenas 1 ciclo e encerra")
    parser.add_argument("--bankroll", type=float, default=1000.0, help="Banca simulada em USDC (default: 1000)")
    parser.add_argument("--poll-seconds", type=int, default=20, help="Intervalo entre ciclos ao vivo (s)")
    parser.add_argument("--discovery-seconds", type=int, default=300, help="Intervalo de descoberta de eventos (s)")
    parser.add_argument("--settle-seconds", type=int, default=600, help="Intervalo de liquidação (s)")
    parser.add_argument("--no-online-rating", action="store_true", help="Desativa a atualização online do rating")
    args = parser.parse_args()

    storage = PaperTradeStorage()
    predictor = load_production_predictor()
    rating_updater = None
    if not args.no_online_rating:
        try:
            from .rating_updater import build_default_rating_updater

            rating_updater = build_default_rating_updater(predictor, storage)
        except Exception as exc:
            logger.warning(f"Rating online indisponível: {exc}")

    worker = PaperTradingWorker(storage=storage, lr_predictor=predictor, rating_updater=rating_updater)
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
