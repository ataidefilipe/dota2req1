"""Testes da Fase 0: logit pooling com o mercado, travas de preço/edge e limites de exposição."""

import json
import os
import tempfile

import pytest

from src.betting.engine import evaluate_clob_opportunity
from src.betting.policy import (
    TradingPolicy,
    available_stake_usd,
    entry_timing_ok,
    logit_pool,
    market_prob_from_books,
)
from src.polymarket.client import OrderBookLevel, OrderBookSnapshot, PolymarketClient
from src.polymarket.live_watcher import LiveDotaMatch
from src.polymarket.storage import PaperTradeStorage
from src.polymarket.worker import PaperTradingWorker, resolve_market_outcome


def test_logit_pool_limits_and_shrinkage():
    # w=0 -> mercado puro; w=1 -> modelo puro
    assert logit_pool(0.80, 0.60, 0.0) == pytest.approx(0.60, abs=1e-9)
    assert logit_pool(0.80, 0.60, 1.0) == pytest.approx(0.80, abs=1e-9)
    # w=0.25 fica entre os dois, muito mais perto do mercado
    p = logit_pool(0.80, 0.60, 0.25)
    assert 0.60 < p < 0.70
    # Antissimetria: trocar os lados espelha a probabilidade
    assert logit_pool(0.20, 0.40, 0.25) == pytest.approx(1.0 - p, abs=1e-9)


def test_market_prob_from_books_uses_both_books_and_rejects_one_sided():
    assert market_prob_from_books(0.49, 0.51, 0.49, 0.51) == pytest.approx(0.50)
    # Livros levemente inconsistentes: média dos dois
    assert market_prob_from_books(0.60, 0.62, 0.36, 0.40) == pytest.approx((0.61 + 0.62) / 2, abs=1e-4)
    # Livro de um lado só não é preço justo
    assert market_prob_from_books(0.60, None, None, 0.40) is None
    assert market_prob_from_books(None, None, None, None) is None


def test_entry_timing_and_stake_caps():
    policy = TradingPolicy()
    assert entry_timing_ok(-40, 120, policy)[0] is True
    assert entry_timing_ok(30, 0, policy)[0] is False
    delayed = TradingPolicy(max_effective_game_time=60)
    ok, reason = entry_timing_ok(-30, 120, delayed)
    assert ok is False and "game_time+delay" in reason

    # Teto por mapa (2%), por série (4%) e exposição aberta (10%)
    assert available_stake_usd(1000.0, policy) == pytest.approx(20.0)
    assert available_stake_usd(1000.0, policy, series_exposure_usd=30.0) == pytest.approx(10.0)
    assert available_stake_usd(1000.0, policy, series_exposure_usd=40.0) == pytest.approx(0.0)
    assert available_stake_usd(1000.0, policy, open_exposure_usd=95.0) == pytest.approx(5.0)


def test_policy_from_env_overrides_and_blend_file():
    env = {"TRADING_MODEL_WEIGHT": "0.1", "TRADING_MIN_PRICE": "0.3", "TRADING_USE_NN": "true", "TRADING_BLEND_PATH": ""}
    policy = TradingPolicy.from_env(env=env)
    assert policy.model_weight == pytest.approx(0.1)
    assert policy.min_price == pytest.approx(0.3)
    assert policy.use_nn is True

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "blend.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"use_for_trading": True, "model_coef": 0.18, "market_coef": 1.05, "intercept": -0.02}, f)
        blended = TradingPolicy.from_env(env={}, blend_path=path)
        assert blended.model_weight == pytest.approx(0.18)
        assert blended.blend_market_coef == pytest.approx(1.05)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"use_for_trading": False, "model_coef": 0.9}, f)
        assert TradingPolicy.from_env(env={}, blend_path=path).model_weight == pytest.approx(0.25)


def _books(rad_bid, rad_ask, dire_bid, dire_ask, size=5000.0):
    return [(rad_bid, size)], [(rad_ask, size)], [(dire_bid, size)], [(dire_ask, size)]


def test_parivision_lynx_longshot_is_blocked_by_phase0():
    """Caso real do diagnóstico: mercado 93.5% PARIVISION, modelo 75.6% -> antes apostava $48.98 em Lynx a 0.06."""
    rb, ra, db, da = _books(0.93, 0.94, 0.06, 0.07)
    p_market = market_prob_from_books(0.93, 0.94, 0.06, 0.07)

    legacy = evaluate_clob_opportunity(0.756, rb, ra, db, da, max_spread=0.12)
    assert legacy.is_actionable_maker and legacy.best_side == "dire"  # bug documentado

    policy = TradingPolicy()
    p_star = policy.combine(0.756, p_market)
    assert p_star > 0.88  # o prior de mercado domina
    opp = evaluate_clob_opportunity(
        p_star, rb, ra, db, da,
        kelly_multiplier=policy.kelly_multiplier, max_stake_pct=policy.max_stake_pct_map,
        min_ev=policy.min_ev, max_spread=policy.max_spread, min_depth_usd=policy.min_depth_usd,
        market_prob_radiant=p_market, min_edge_pp=policy.min_edge_pp,
        min_price=policy.min_price, max_price=policy.max_price,
    )
    assert opp.is_actionable_maker is False and opp.is_actionable_taker is False
    assert "price=" in opp.reason or "edge=" in opp.reason


def test_spirit_inner_circle_longshot_is_blocked_by_phase0():
    """Caso real: mercado 87.5% Spirit, ensemble 68.8% -> antes alocava $50 em Inner Circle a 0.12."""
    rb, ra, db, da = _books(0.87, 0.88, 0.12, 0.13)
    p_market = market_prob_from_books(0.87, 0.88, 0.12, 0.13)
    policy = TradingPolicy()
    p_star = policy.combine(0.761, p_market)  # só LR (NN fora do ensemble)
    opp = evaluate_clob_opportunity(
        p_star, rb, ra, db, da, kelly_multiplier=policy.kelly_multiplier,
        max_stake_pct=policy.max_stake_pct_map, min_ev=policy.min_ev, max_spread=policy.max_spread,
        market_prob_radiant=p_market, min_edge_pp=policy.min_edge_pp,
        min_price=policy.min_price, max_price=policy.max_price,
    )
    assert opp.best_side is None


def test_balanced_market_with_strong_model_signal_is_actionable_and_small():
    rb, ra, db, da = _books(0.49, 0.50, 0.50, 0.51)
    p_market = market_prob_from_books(0.49, 0.50, 0.50, 0.51)
    policy = TradingPolicy()
    p_star = policy.combine(0.78, p_market)  # modelo discorda forte do mercado
    assert p_star - p_market >= 0.04
    opp = evaluate_clob_opportunity(
        p_star, rb, ra, db, da, kelly_multiplier=policy.kelly_multiplier,
        max_stake_pct=policy.max_stake_pct_map, min_ev=policy.min_ev, max_spread=policy.max_spread,
        min_depth_usd=policy.min_depth_usd, market_prob_radiant=p_market, min_edge_pp=policy.min_edge_pp,
        min_price=policy.min_price, max_price=policy.max_price,
    )
    assert opp.best_side == "radiant" and opp.is_actionable_maker
    assert 0.0 < opp.radiant_eval.stake_maker_usd <= 20.0  # teto de 2% da banca
    assert opp.radiant_eval.edge_pp == pytest.approx(p_star - p_market, abs=1e-3)


def test_maker_price_respects_real_tick_size():
    rb, ra, db, da = _books(0.627, 0.640, 0.360, 0.373)
    opp = evaluate_clob_opportunity(0.80, rb, ra, db, da, tick_size=0.001, max_spread=0.12)
    assert opp.radiant_eval.maker_price == pytest.approx(0.628)
    payload = {"bids": [{"price": "0.62", "size": "10"}], "asks": [{"price": "0.63", "size": "10"}], "tick_size": "0.001", "min_order_size": "5"}
    book = PolymarketClient.parse_order_book_payload(payload, token_id="t")
    assert book.tick_size == pytest.approx(0.001) and book.min_order_size == pytest.approx(5.0)


def test_resolve_market_outcome_handles_split():
    assert resolve_market_outcome([1.0, 0.0], 0) == {"winner_side": "radiant", "radiant_payout": 1.0}
    assert resolve_market_outcome([1.0, 0.0], 1) == {"winner_side": "dire", "radiant_payout": 0.0}
    assert resolve_market_outcome([0.5, 0.5], 0) == {"winner_side": "split", "radiant_payout": 0.5}
    assert resolve_market_outcome([0.7, 0.3], 0) is None


class _Predictor:
    model = True

    def __init__(self, p):
        self.p = p

    def predict(self, **kwargs):
        return self.p


def _event(event_id="e1", liquidity=20000.0, prices=None):
    return PolymarketClient.parse_event_payload({
        "id": event_id,
        "title": "Dota 2: Team Spirit vs Tundra (BO3)",
        "slug": event_id,
        "live": True,
        "ended": False,
        "markets": [
            {
                "id": f"{event_id}_g1",
                "question": "Dota 2: Team Spirit vs Tundra - Game 1 Winner",
                "slug": "g1",
                "outcomes": '["Team Spirit", "Tundra"]',
                "clobTokenIds": '["tok_ts", "tok_tu"]',
                "outcomePrices": json.dumps(prices) if prices else None,
                "acceptingOrders": True,
                "closed": False,
                "liquidityNum": liquidity,
                "feeSchedule": {"rate": 0.05},
            }
        ],
    })


class _Client:
    def __init__(self, events, rad=(0.49, 0.50), dire=(0.50, 0.51), tick="0.01"):
        self.events = events
        self.rad = rad
        self.dire = dire
        self.closed_prices = None
        self.book_calls = 0

    def list_dota2_events(self, active_only=True, limit=50):
        return self.events

    def get_order_book(self, token_id, outcome=""):
        self.book_calls += 1
        bid, ask = self.rad if token_id == "tok_ts" else self.dire
        return PolymarketClient.parse_order_book_payload(
            {"bids": [{"price": bid, "size": 5000}], "asks": [{"price": ask, "size": 5000}], "tick_size": "0.01"},
            token_id=token_id,
        )

    def get_market_by_id(self, market_id):
        if self.closed_prices is None:
            return self.events[0].markets[0]
        return PolymarketClient.parse_market_payload({
            "id": market_id,
            "question": "Dota 2: Team Spirit vs Tundra - Game 1 Winner",
            "outcomes": '["Team Spirit", "Tundra"]',
            "clobTokenIds": '["tok_ts", "tok_tu"]',
            "outcomePrices": json.dumps(self.closed_prices),
            "acceptingOrders": False,
            "closed": True,
        })


class _Watcher:
    def __init__(self, game_time=-40, match_id=7001):
        self.game_time = game_time
        self.match_id = match_id

    def fetch_matches(self):
        return [LiveDotaMatch(
            match_id=self.match_id, source="steam", league_id=1, radiant_team="Team Spirit", dire_team="Tundra",
            radiant_heroes=[1, 2, 3, 4, 5], dire_heroes=[6, 7, 8, 9, 10], game_time=self.game_time, delay=120,
            radiant_account_ids=[11, 12, 13, 14, 15], dire_account_ids=[21, 22, 23, 24, 25],
        )]


def test_worker_phase0_records_blend_snapshots_and_split_settlement():
    with tempfile.TemporaryDirectory() as tmp:
        storage = PaperTradeStorage(database_url="", sqlite_path=os.path.join(tmp, "p0.sqlite"))
        client = _Client([_event()])
        watcher = _Watcher(game_time=-40)
        worker = PaperTradingWorker(
            client=client, watcher=watcher, storage=storage, lr_predictor=_Predictor(0.78),
            webhook_url="", patch_id=61, policy=TradingPolicy(),
        )
        res = worker.run_once(bankroll_usd=1000.0)
        assert res["new_trades"] == 1
        trade = storage.list_all_trades()[0]
        assert trade["p_model"] == pytest.approx(0.78)
        assert trade["p_market"] == pytest.approx(0.495)
        assert 0.5 < trade["p_star"] < 0.6
        assert trade["is_actionable_maker"] == 1 and trade["chosen_side"] == "radiant"
        assert trade["stake_maker_usd"] <= 20.0
        assert trade["delay_s"] == 120 and trade["policy_version"] == "phase0-v1"
        assert json.loads(trade["radiant_account_ids_json"]) == [11, 12, 13, 14, 15]
        labels = {s["label"] for s in storage.list_snapshots(trade["market_id"])}
        assert {"pre_outcome0", "entry"} <= labels

        # Jogo avança: snapshots de acompanhamento na buzina e em +60/+180
        watcher.game_time = 200
        worker.run_once(bankroll_usd=1000.0, force_discovery=False, run_settle=False)
        labels = {s["label"] for s in storage.list_snapshots(trade["market_id"])}
        assert {"horn", "g60", "g180"} <= labels and "g300" not in labels

        # Mapa cancelado: mercado resolve 50-50 -> PnL = stake * (0.5/preço - 1)
        client.closed_prices = [0.5, 0.5]
        worker.run_once(bankroll_usd=1000.0, force_discovery=False)
        settled = storage.list_all_trades()[0]
        assert settled["winner_side"] == "split" and settled["payout"] == pytest.approx(0.5)
        expected = round(settled["stake_maker_usd"] * (0.5 / settled["maker_price"] - 1.0), 2)
        assert settled["pnl_maker_usd"] == pytest.approx(expected)


def test_worker_phase0_blocks_late_entry_thin_market_and_series_cap():
    with tempfile.TemporaryDirectory() as tmp:
        storage = PaperTradeStorage(database_url="", sqlite_path=os.path.join(tmp, "p0b.sqlite"))

        # Entrada depois da buzina é bloqueada
        worker = PaperTradingWorker(
            client=_Client([_event("late")]), watcher=_Watcher(game_time=45, match_id=1),
            storage=storage, lr_predictor=_Predictor(0.78), webhook_url="", policy=TradingPolicy(),
        )
        worker.run_once()
        t = storage.get_trade("late_g1")
        assert t["is_actionable_maker"] == 0 and "timing" in t["block_reason"]

        # Mercado com pouca liquidez é bloqueado
        worker = PaperTradingWorker(
            client=_Client([_event("thin", liquidity=800.0)]), watcher=_Watcher(match_id=2),
            storage=storage, lr_predictor=_Predictor(0.78), webhook_url="", policy=TradingPolicy(),
        )
        worker.run_once()
        t = storage.get_trade("thin_g1")
        assert t["is_actionable_maker"] == 0 and "liquidez" in t["block_reason"]

        # Teto por série: exposição já consumida na mesma série bloqueia novo mapa
        storage.insert_paper_trade({
            "market_id": "cap_g0", "event_id": "cap", "preferred_mode": "maker", "is_actionable_maker": True,
            "stake_maker_usd": 40.0, "chosen_side": "radiant", "status": "settled",
        })
        worker = PaperTradingWorker(
            client=_Client([_event("cap")]), watcher=_Watcher(match_id=3),
            storage=storage, lr_predictor=_Predictor(0.78), webhook_url="", policy=TradingPolicy(),
        )
        worker.run_once()
        t = storage.get_trade("cap_g1")
        assert t["is_actionable_maker"] == 0 and "exposição" in t["block_reason"]


def test_worker_skips_decided_market_and_flags_remake():
    with tempfile.TemporaryDirectory() as tmp:
        storage = PaperTradeStorage(database_url="", sqlite_path=os.path.join(tmp, "p0c.sqlite"))
        decided = _event("dec", prices=[0.999, 0.001])
        worker = PaperTradingWorker(
            client=_Client([decided]), watcher=_Watcher(match_id=10),
            storage=storage, lr_predictor=_Predictor(0.6), webhook_url="", policy=TradingPolicy(),
        )
        assert worker.run_once()["new_trades"] == 0

        ev = _event("rm")
        client = _Client([ev])
        watcher = _Watcher(match_id=20)
        worker = PaperTradingWorker(
            client=client, watcher=watcher, storage=storage, lr_predictor=_Predictor(0.6),
            webhook_url="", policy=TradingPolicy(),
        )
        assert worker.run_once()["new_trades"] == 1
        watcher.match_id = 21  # remake: novo match_id, mesmo mapa pendente
        assert worker.run_once()["new_trades"] == 0
        assert storage.get_trade("rm_g1")["remake_suspected"] == 1
