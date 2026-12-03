"""Testes unitários e de integração para o módulo Polymarket (client, live_watcher, matcher, storage e worker)."""

import inspect
import logging
import os
import tempfile
import pytest
import requests

from src.polymarket.client import PolymarketClient, OrderBookSnapshot, OrderBookLevel
from src.polymarket.live_watcher import (
    LiveDotaMatch,
    StratzLiveProvider,
    SteamLiveProvider,
    OpenDotaLiveProvider,
    LiveWatcher,
)
from src.polymarket.matcher import (
    normalize_team_name,
    teams_match,
    check_neutral_entry,
    match_live_game_to_polymarket,
)
from src.polymarket.storage import PaperTradeStorage
from src.polymarket.worker import PaperTradingWorker
from src.betting.policy import TradingPolicy

# Reproduz a lógica pré-Fase 0 (ensemble 50/50, sem prior de mercado, travas frouxas) para
# testar a mecânica do worker isoladamente das travas novas.
LEGACY_PERMISSIVE_POLICY = TradingPolicy(
    model_weight=1.0,
    min_edge_pp=0.0,
    min_price=0.0,
    max_price=1.0,
    kelly_multiplier=0.25,
    max_stake_pct_map=0.05,
    max_stake_pct_series=1.0,
    max_open_exposure_pct=1.0,
    max_spread=0.12,
    min_liquidity_usd=0.0,
    max_game_time=240,
    use_nn=True,
    nn_weight=0.5,
)


def test_parse_polymarket_event_and_book():
    raw_event = {
        "id": "9001",
        "title": "Dota 2: Team Spirit vs 1win (BO3) - DreamLeague",
        "slug": "dota2-ts-1w-2026-11-28",
        "startTime": "2026-11-28T18:00:00Z",
        "live": True,
        "ended": False,
        "eventMetadata": {"pandascoreMatchId": 1835001, "league": "DreamLeague"},
        "markets": [
            {
                "id": "m_g1",
                "question": "Dota 2: Team Spirit vs 1win - Game 1 Winner",
                "slug": "dota2-ts-1w-game1",
                "outcomes": '["Team Spirit", "1win"]',
                "clobTokenIds": '["tok_rad", "tok_dire"]',
                "outcomePrices": '["0.55", "0.45"]',
                "acceptingOrders": True,
                "closed": False,
                "liquidityNum": 4200.5,
                "volumeNum": 1200.0,
                "feeSchedule": {"rate": 0.05, "takerOnly": True, "rebateRate": 0.15},
            },
            {
                "id": "m_rosh",
                "question": "Game 1: Total Roshan Kills O/U 2.5",
                "slug": "dota2-roshan",
                "outcomes": '["Over", "Under"]',
                "clobTokenIds": '["t1", "t2"]',
                "acceptingOrders": True,
                "closed": False,
            },
            {
                "id": "m_fb",
                "question": "First Blood in Game 1?",
                "slug": "dota2-ts-1w-game1-first-blood",
                "outcomes": '["Team Spirit", "1win"]',
                "clobTokenIds": '["fb1", "fb2"]',
                "acceptingOrders": True,
                "closed": False,
            },
            {
                "id": "m_day",
                "question": "Game 1: Ends in Daytime?",
                "slug": "dota2-ts-1w-game1-ends-in-daytime",
                "outcomes": '["Yes", "No"]',
                "clobTokenIds": '["d1", "d2"]',
                "acceptingOrders": True,
                "closed": False,
            },
            {
                "id": "m_rax",
                "question": "Game 1: Both Teams Destroy Barracks?",
                "slug": "dota2-ts-1w-game1-both-teams-destroy-barracks",
                "outcomes": '["Yes", "No"]',
                "clobTokenIds": '["r1", "r2"]',
                "acceptingOrders": True,
                "closed": False,
            },
        ],
    }
    ev = PolymarketClient.parse_event_payload(raw_event)
    assert ev.pandascore_match_id == 1835001
    assert ev.markets[0].market_type == "map_winner"
    assert ev.markets[0].game_number == 1
    assert ev.markets[0].fee_rate == 0.05
    assert ev.markets[1].market_type == "other"
    assert ev.markets[2].market_type == "other"
    assert ev.markets[3].market_type == "other"
    assert ev.markets[4].market_type == "other"

    raw_book = {
        "bids": [{"price": "0.52", "size": "100"}, {"price": "0.54", "size": "200"}],
        "asks": [{"price": "0.60", "size": "150"}, {"price": "0.57", "size": "100"}],
    }
    book = PolymarketClient.parse_order_book_payload(raw_book, token_id="tok_rad", outcome="Team Spirit")
    assert book.best_bid == 0.54
    assert book.best_ask == 0.57
    assert book.spread == 0.03
    assert book.top5_depth_usd > 0.0


def test_live_watcher_providers_normalization_and_priority():
    stratz_payload = {
        "data": {
            "live": {
                "matches": [
                    {
                        "matchId": 777001,
                        "leagueId": 16000,
                        "gameTime": 120,
                        "delay": 120,
                        "radiantScore": 1,
                        "direScore": 0,
                        "radiantLead": 450,
                        "radiantTeam": {"name": "Team Spirit"},
                        "direTeam": {"name": "1w Team"},
                        "players": [{"heroId": i, "isRadiant": True} for i in range(1, 6)]
                        + [{"heroId": i, "isRadiant": False} for i in range(6, 11)],
                        "playbackData": {
                            "pickBans": [
                                {"heroId": 11, "bannedHeroId": 11, "isPick": False, "isRadiant": True},
                                {"bannedHeroId": 12, "isPick": False, "isRadiant": False},
                            ],
                        },
                    }
                ]
            }
        }
    }
    steam_payload = {
        "result": {
            "games": [
                {
                    "match_id": 777002,
                    "league_id": 16000,
                    "radiant_team": {"team_name": "PARIVISION"},
                    "dire_team": {"team_name": "Team Liquid"},
                    "stream_delay_s": 120,
                    "scoreboard": {
                        "duration": 180,
                        "radiant": {
                            "score": 2,
                            "players": [{"hero_id": i, "net_worth": 1000} for i in range(1, 6)],
                            "bans": [{"hero_id": 20}],
                        },
                        "dire": {
                            "score": 1,
                            "players": [{"hero_id": i, "net_worth": 950} for i in range(6, 11)],
                            "bans": [{"hero_id": 21}],
                        },
                    },
                }
            ]
        }
    }
    opendota_payload = [
        {
            "match_id": 777001,  # duplicada com Stratz -> Stratz deve vencer
            "league_id": 16000,
            "team_name_radiant": "Team Spirit",
            "team_name_dire": "1w Team",
            "game_time": 125,
            "radiant_lead": 500,
            "radiant_score": 1,
            "dire_score": 0,
            "delay": 120,
            "players": [{"team": 0, "hero_id": i} for i in range(1, 6)]
            + [{"team": 1, "hero_id": i} for i in range(6, 11)],
        }
    ]

    s_matches = StratzLiveProvider.parse_response(stratz_payload)
    st_matches = SteamLiveProvider.parse_response(steam_payload)
    od_matches = OpenDotaLiveProvider.parse_response(opendota_payload)
    assert len(s_matches) == 1 and s_matches[0].radiant_bans == [11]
    assert len(st_matches) == 1 and st_matches[0].radiant_lead == 250
    assert len(od_matches) == 1

    class _MockProv:
        enabled = True

        def __init__(self, res, fail=False):
            self._res = res
            self._fail = fail

        def fetch_live_matches(self):
            if self._fail:
                raise RuntimeError("boom")
            return self._res

    watcher = LiveWatcher(providers=[
        _MockProv(s_matches),
        _MockProv([], fail=True),
        _MockProv(od_matches + st_matches),
    ])
    merged = watcher.fetch_matches()
    assert len(merged) == 2
    by_id = {m.match_id: m for m in merged}
    assert by_id[777001].source == "stratz"
    assert by_id[777002].source == "steam"


def test_matcher_aliases_side_inversion_idempotency_and_neutrality():
    assert normalize_team_name("1w Team") == "1win"
    assert teams_match("1w Team", "1win") is True
    assert teams_match("Team Spirit", "Spirit") is True

    ev = PolymarketClient.parse_event_payload({
        "id": "e1",
        "title": "Dota 2: 1win vs Team Spirit (BO3)",
        "slug": "dota2-1w-ts",
        "live": True,
        "ended": False,
        "markets": [
            {
                "id": "m_g1",
                "question": "Dota 2: 1win vs Team Spirit - Game 1 Winner",
                "slug": "g1",
                "outcomes": '["1win", "Team Spirit"]',  # 1win=0, Spirit=1
                "clobTokenIds": '["tok0", "tok1"]',
                "acceptingOrders": True,
                "closed": False,
            },
            {
                "id": "m_g2",
                "question": "Dota 2: 1win vs Team Spirit - Game 2 Winner",
                "slug": "g2",
                "outcomes": '["1win", "Team Spirit"]',
                "clobTokenIds": '["tok2", "tok3"]',
                "acceptingOrders": True,
                "closed": False,
            },
        ],
    })

    # Live match tem Radiant=Team Spirit (idx 1) vs Dire=1w Team (idx 0)
    live = LiveDotaMatch(
        match_id=888,
        source="stratz",
        league_id=10,
        radiant_team="Team Spirit",
        dire_team="1w Team",
        radiant_heroes=[1, 2, 3, 4, 5],
        dire_heroes=[6, 7, 8, 9, 10],
        game_time=150,
        radiant_lead=400,
        radiant_score=1,
        dire_score=1,
    )

    matched = match_live_game_to_polymarket(live, [ev], seen_market_ids=set())
    assert matched is not None
    assert matched.market.market_id == "m_g1"
    assert matched.radiant_outcome_index == 1
    assert matched.dire_outcome_index == 0
    assert matched.is_neutral_entry is True

    # m_g1 já negociado e ainda pendente: a partida é o mesmo jogo ou um remake -> NÃO desloca para m_g2
    assert match_live_game_to_polymarket(live, [ev], seen_market_ids={"m_g1"}) is None
    assert match_live_game_to_polymarket(live, [ev], seen_market_ids={"m_g1", "m_g2"}) is None

    # Quando o G1 já está decidido (0.999/0.001 aceitando ordens), o jogo ao vivo é o G2
    ev.markets[0].outcome_prices = [0.999, 0.001]
    matched2 = match_live_game_to_polymarket(live, [ev], seen_market_ids={"m_g1"})
    assert matched2 is not None and matched2.market.market_id == "m_g2"
    # ... mesmo que o worker tenha perdido o G1 (não visto)
    matched3 = match_live_game_to_polymarket(live, [ev], seen_market_ids=set())
    assert matched3 is not None and matched3.market.market_id == "m_g2"
    ev.markets[0].outcome_prices = []

    # Placar da série informado pela fonte ao vivo tem prioridade
    live.series_game_number = 2
    matched4 = match_live_game_to_polymarket(live, [ev], seen_market_ids=set())
    assert matched4 is not None and matched4.market.market_id == "m_g2"
    live.series_game_number = None

    # Filtro de neutralidade rejeita jogo já avançado ou com vantagem alta
    late_live = LiveDotaMatch(
        match_id=889,
        source="opendota",
        league_id=10,
        radiant_team="Team Spirit",
        dire_team="1w Team",
        radiant_heroes=[1, 2, 3, 4, 5],
        dire_heroes=[6, 7, 8, 9, 10],
        game_time=420,
        radiant_lead=2500,
        radiant_score=4,
        dire_score=2,
    )
    ok_neutral, reason = check_neutral_entry(late_live)
    assert ok_neutral is False
    assert "game_time=" in reason and "|radiant_lead|=" in reason and "total_kills=" in reason


def test_paper_trade_storage_idempotency_and_heartbeat():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "paper_test.sqlite")
        storage = PaperTradeStorage(database_url="", sqlite_path=db_path)

        record = {
            "market_id": "mkt_100",
            "event_id": "ev_1",
            "event_title": "Dota 2: Team Spirit vs 1win (BO3)",
            "game_number": 1,
            "match_id": 555001,
            "source": "stratz",
            "radiant_team": "Team Spirit",
            "dire_team": "1win",
            "radiant_outcome_index": 0,
            "radiant_heroes": [1, 2, 3, 4, 5],
            "dire_heroes": [6, 7, 8, 9, 10],
            "game_time": 90,
            "radiant_lead": 200,
            "total_kills": 1,
            "is_neutral_entry": True,
            "neutrality_reason": "Entrada neutra válida",
            "p_lr": 0.65,
            "p_nn": 0.69,
            "p_ensemble": 0.67,
            "market_prob_radiant": 0.50,
            "chosen_side": "radiant",
            "preferred_mode": "maker",
            "best_bid": 0.49,
            "best_ask": 0.55,
            "spread": 0.06,
            "vwap_taker": 0.55,
            "effective_taker_price": 0.5624,
            "maker_price": 0.50,
            "fee_rate": 0.05,
            "ev_taker": 0.1913,
            "ev_maker": 0.34,
            "stake_taker_usd": 50.0,
            "stake_maker_usd": 50.0,
            "is_actionable_taker": True,
            "is_actionable_maker": True,
        }
        assert storage.insert_paper_trade(record) is True
        # Re-inserção com mesmo market_id é idempotente
        assert storage.insert_paper_trade(record) is False
        assert "mkt_100" in storage.get_seen_market_ids()
        assert len(storage.get_open_trades()) == 1

        storage.settle_trade("mkt_100", "radiant", pnl_taker_usd=38.90, pnl_maker_usd=50.00)
        assert len(storage.get_open_trades()) == 0
        all_rows = storage.list_all_trades()
        assert len(all_rows) == 1
        assert all_rows[0]["winner_side"] == "radiant"
        assert all_rows[0]["pnl_maker_usd"] == 50.00

        storage.record_heartbeat(active_events=5, live_matches=1, new_trades=1, settled_trades=1, errors_count=0)
        hb = storage.get_latest_heartbeat()
        assert hb is not None and hb["active_events"] == 5 and hb["new_trades"] == 1


def test_worker_run_once_end_to_end_and_settlement():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "worker_e2e.sqlite")
        storage = PaperTradeStorage(database_url="", sqlite_path=db_path)

        ev = PolymarketClient.parse_event_payload({
            "id": "e_live",
            "title": "Dota 2: PARIVISION vs Team Liquid (BO3)",
            "slug": "dota2-pv-tl",
            "live": True,
            "ended": False,
            "markets": [
                {
                    "id": "m_live_1",
                    "question": "Dota 2: PARIVISION vs Team Liquid - Game 1 Winner",
                    "slug": "g1",
                    "outcomes": '["PARIVISION", "Team Liquid"]',
                    "clobTokenIds": '["tok_pv", "tok_tl"]',
                    "acceptingOrders": True,
                    "closed": False,
                    "feeSchedule": {"rate": 0.05},
                }
            ],
        })

        class _MockClient:
            def __init__(self):
                self.market_closed = False

            def list_dota2_events(self, active_only=True, limit=50):
                return [ev]

            def get_order_book(self, token_id, outcome=""):
                if token_id == "tok_pv":
                    return OrderBookSnapshot(
                        token_id=token_id,
                        outcome=outcome,
                        bids=[OrderBookLevel(0.49, 500.0)],
                        asks=[OrderBookLevel(0.55, 500.0)],
                        best_bid=0.49,
                        best_ask=0.55,
                        spread=0.06,
                        top5_depth_usd=520.0,
                    )
                return OrderBookSnapshot(
                    token_id=token_id,
                    outcome=outcome,
                    bids=[OrderBookLevel(0.45, 500.0)],
                    asks=[OrderBookLevel(0.51, 500.0)],
                    best_bid=0.45,
                    best_ask=0.51,
                    spread=0.06,
                    top5_depth_usd=480.0,
                )

            def get_market_by_id(self, market_id):
                if not self.market_closed:
                    return ev.markets[0]
                return PolymarketClient.parse_market_payload({
                    "id": market_id,
                    "question": "Dota 2: PARIVISION vs Team Liquid - Game 1 Winner",
                    "slug": "g1",
                    "outcomes": '["PARIVISION", "Team Liquid"]',
                    "clobTokenIds": '["tok_pv", "tok_tl"]',
                    "outcomePrices": '["1", "0"]',
                    "acceptingOrders": False,
                    "closed": True,
                })

        class _MockWatcher:
            def fetch_matches(self):
                return [
                    LiveDotaMatch(
                        match_id=9911,
                        source="stratz",
                        league_id=16000,
                        radiant_team="PARIVISION",
                        dire_team="Team Liquid",
                        radiant_heroes=[1, 2, 3, 4, 5],
                        dire_heroes=[6, 7, 8, 9, 10],
                        game_time=100,
                        radiant_lead=100,
                        radiant_score=0,
                        dire_score=0,
                    )
                ]

        class _MockPredictor:
            model = True

            def __init__(self, p):
                self.p = p

            def predict(self, **kwargs):
                return self.p

        client = _MockClient()
        worker = PaperTradingWorker(
            client=client,
            watcher=_MockWatcher(),
            storage=storage,
            lr_predictor=_MockPredictor(0.68),
            nn_predictor=_MockPredictor(0.72),  # ensemble = 0.70
            webhook_url="",
            patch_id=61,
            policy=LEGACY_PERMISSIVE_POLICY,
        )

        # Ciclo 1: detecta e grava entrada
        res1 = worker.run_once(bankroll_usd=1000.0)
        assert res1["new_trades"] == 1
        assert res1["settled_trades"] == 0
        trades = storage.list_all_trades()
        assert len(trades) == 1
        assert trades[0]["chosen_side"] == "radiant"
        assert trades[0]["maker_price"] == 0.50
        assert trades[0]["is_actionable_maker"] == 1

        # Ciclo 2: mercado fecha com PARIVISION (Radiant) vencedor -> liquida automaticamente
        client.market_closed = True
        res2 = worker.run_once(bankroll_usd=1000.0)
        assert res2["new_trades"] == 0
        assert res2["settled_trades"] == 1
        settled = storage.list_all_trades()[0]
        assert settled["status"] == "settled"
        assert settled["winner_side"] == "radiant"
        assert settled["pnl_maker_usd"] == settled["stake_maker_usd"]  # odd 2.00 -> lucro = 1x stake
        assert settled["pnl_taker_usd"] > 0.0


def test_storage_64bit_match_id_and_postgres_bigint_ddl():
    ddl_src = inspect.getsource(PaperTradeStorage.init_schema)
    assert "match_id BIGINT" in ddl_src
    assert "ALTER TABLE paper_trades ALTER COLUMN match_id TYPE BIGINT" in ddl_src

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "bigint_test.sqlite")
        storage = PaperTradeStorage(database_url="", sqlite_path=db_path)
        record = {
            "market_id": "7424889",
            "event_id": "ev_big",
            "event_title": "Dota 2: Team Yandex vs 1win (BO3)",
            "game_number": 1,
            "match_id": 9110288553,
            "source": "opendota",
            "radiant_team": "1win",
            "dire_team": "Team Yandex",
            "radiant_outcome_index": 1,
            "radiant_heroes": [1, 2, 3, 4, 5],
            "dire_heroes": [6, 7, 8, 9, 10],
            "game_time": 120,
            "radiant_lead": 100,
            "total_kills": 1,
            "is_neutral_entry": True,
            "neutrality_reason": "ok",
        }
        assert storage.insert_paper_trade(record) is True
        rows = storage.list_all_trades()
        assert len(rows) == 1
        assert rows[0]["match_id"] == 9110288553


def test_worker_gates_actionable_on_neutrality_and_logs_unmatched(caplog):
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "non_neutral.sqlite")
        storage = PaperTradeStorage(database_url="", sqlite_path=db_path)

        ev = PolymarketClient.parse_event_payload({
            "id": "e_late",
            "title": "Dota 2: PARIVISION vs Team Liquid (BO3)",
            "slug": "dota2-pv-tl-late",
            "live": True,
            "ended": False,
            "markets": [
                {
                    "id": "m_late_1",
                    "question": "Dota 2: PARIVISION vs Team Liquid - Game 1 Winner",
                    "slug": "g1",
                    "outcomes": '["PARIVISION", "Team Liquid"]',
                    "clobTokenIds": '["tok_pv", "tok_tl"]',
                    "acceptingOrders": True,
                    "closed": False,
                    "feeSchedule": {"rate": 0.05},
                }
            ],
        })

        class _MockClient:
            def __init__(self):
                self.closed = False

            def list_dota2_events(self, active_only=True, limit=50):
                return [ev]

            def get_order_book(self, token_id, outcome=""):
                return OrderBookSnapshot(
                    token_id=token_id,
                    outcome=outcome,
                    bids=[OrderBookLevel(0.10, 500.0)],
                    asks=[OrderBookLevel(0.12, 500.0)],
                    best_bid=0.10,
                    best_ask=0.12,
                    spread=0.02,
                    top5_depth_usd=100.0,
                )

            def get_market_by_id(self, market_id):
                if not self.closed:
                    return ev.markets[0]
                return PolymarketClient.parse_market_payload({
                    "id": market_id,
                    "question": "Dota 2: PARIVISION vs Team Liquid - Game 1 Winner",
                    "slug": "g1",
                    "outcomes": '["PARIVISION", "Team Liquid"]',
                    "clobTokenIds": '["tok_pv", "tok_tl"]',
                    "outcomePrices": '["1", "0"]',
                    "acceptingOrders": False,
                    "closed": True,
                })

        class _MockWatcher:
            def fetch_matches(self):
                return [
                    LiveDotaMatch(
                        match_id=9110288553,
                        source="opendota",
                        league_id=16000,
                        radiant_team="PARIVISION",
                        dire_team="Team Liquid",
                        radiant_heroes=[1, 2, 3, 4, 5],
                        dire_heroes=[6, 7, 8, 9, 10],
                        game_time=3069,
                        radiant_lead=15581,
                        radiant_score=30,
                        dire_score=25,
                    ),
                    LiveDotaMatch(
                        match_id=9110289999,
                        source="opendota",
                        league_id=16001,
                        radiant_team="Unknown A",
                        dire_team="Unknown B",
                        radiant_heroes=[11, 12, 13, 14, 15],
                        dire_heroes=[16, 17, 18, 19, 20],
                        game_time=100,
                    ),
                ]

        class _MockPredictor:
            model = True

            def predict(self, **kwargs):
                return 0.65

        client = _MockClient()
        worker = PaperTradingWorker(
            client=client,
            watcher=_MockWatcher(),
            storage=storage,
            lr_predictor=_MockPredictor(),
            nn_predictor=_MockPredictor(),
            webhook_url="",
            patch_id=61,
        )

        with caplog.at_level(logging.INFO):
            res = worker.run_once(bankroll_usd=1000.0)
            # Segundo ciclo para confirmar [UNMATCHED] apenas uma vez por match_id
            worker.run_once(bankroll_usd=1000.0)

        assert res["new_trades"] == 1
        trades = storage.list_all_trades()
        assert len(trades) == 1
        assert trades[0]["is_neutral_entry"] == 0
        assert trades[0]["is_actionable_maker"] == 0
        assert trades[0]["is_actionable_taker"] == 0
        assert trades[0]["chosen_side"] is None
        assert trades[0]["preferred_mode"] is None

        unmatched_logs = [r.message for r in caplog.records if "[UNMATCHED]" in r.message]
        assert len(unmatched_logs) == 1
        assert "9110289999" in unmatched_logs[0]

        client.closed = True
        res_settle = worker.run_once(bankroll_usd=1000.0)
        assert res_settle["settled_trades"] == 1
        settled = storage.list_all_trades()[0]
        assert settled["pnl_maker_usd"] == 0.0
        assert settled["pnl_taker_usd"] == 0.0


def test_stratz_provider_logs_graphql_errors(caplog):
    class _FakeResp:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {"errors": [{"message": "Cannot query field matches on type LiveQuery"}]}

    class _FakeSession:
        def post(self, *args, **kwargs):
            return _FakeResp()

    provider = StratzLiveProvider(api_token="fake-token", session=_FakeSession())
    with caplog.at_level(logging.WARNING):
        matches = provider.fetch_live_matches()

    assert matches == []
    assert any("STRATZ GraphQL errors" in r.message for r in caplog.records)


def test_stratz_provider_logs_http_400_body(caplog):
    class _Fake400Resp:
        status_code = 400
        text = '{"errors":[{"message":"Cannot query field pickBans on type MatchLiveType"}]}'

        def raise_for_status(self):
            raise requests.HTTPError("400 Client Error: Bad Request")

    class _FakeSession:
        def post(self, *args, **kwargs):
            return _Fake400Resp()

    provider = StratzLiveProvider(api_token="fake-token", session=_FakeSession())
    with caplog.at_level(logging.WARNING):
        with pytest.raises(requests.HTTPError):
            provider.fetch_live_matches()

    assert any("STRATZ HTTP 400" in r.message and "pickBans" in r.message for r in caplog.records)


def test_worker_dedupes_match_id_across_bo3_markets(caplog):
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "dedupe_match.sqlite")
        storage = PaperTradeStorage(database_url="", sqlite_path=db_path)

        ev = PolymarketClient.parse_event_payload({
            "id": "e_bo3",
            "title": "Dota 2: Team Yandex vs 1win (BO3)",
            "slug": "dota2-ty-1w",
            "live": True,
            "ended": False,
            "markets": [
                {
                    "id": "m_g1",
                    "question": "Dota 2: Team Yandex vs 1win - Game 1 Winner",
                    "slug": "g1",
                    "outcomes": '["Team Yandex", "1win"]',
                    "clobTokenIds": '["t1", "t2"]',
                    "acceptingOrders": True,
                    "closed": False,
                },
                {
                    "id": "m_g2",
                    "question": "Dota 2: Team Yandex vs 1win - Game 2 Winner",
                    "slug": "g2",
                    "outcomes": '["Team Yandex", "1win"]',
                    "clobTokenIds": '["t3", "t4"]',
                    "acceptingOrders": True,
                    "closed": False,
                },
            ],
        })

        class _MockClient:
            def list_dota2_events(self, active_only=True, limit=50):
                return [ev]

            def get_order_book(self, token_id, outcome=""):
                return OrderBookSnapshot(
                    token_id=token_id,
                    outcome=outcome,
                    bids=[OrderBookLevel(0.49, 500.0)],
                    asks=[OrderBookLevel(0.55, 500.0)],
                    best_bid=0.49,
                    best_ask=0.55,
                    spread=0.06,
                    top5_depth_usd=500.0,
                )

            def get_market_by_id(self, market_id):
                return ev.markets[0]

        class _MockWatcher:
            def fetch_matches(self):
                return [
                    LiveDotaMatch(
                        match_id=9110288553,
                        source="opendota",
                        league_id=20208,
                        radiant_team="1win",
                        dire_team="Team Yandex",
                        radiant_heroes=[1, 2, 3, 4, 5],
                        dire_heroes=[6, 7, 8, 9, 10],
                        game_time=90,
                        radiant_lead=100,
                        radiant_score=0,
                        dire_score=0,
                    )
                ]

        class _MockPredictor:
            model = True

            def predict(self, **kwargs):
                return 0.65

        worker1 = PaperTradingWorker(
            client=_MockClient(),
            watcher=_MockWatcher(),
            storage=storage,
            lr_predictor=_MockPredictor(),
            nn_predictor=_MockPredictor(),
            webhook_url="",
            patch_id=61,
        )
        res1 = worker1.run_once(bankroll_usd=1000.0)
        assert res1["new_trades"] == 1
        assert 9110288553 in storage.get_seen_match_ids()

        # Simula novo worker após restart vendo o mesmo match_id=9110288553 ainda no /live
        worker2 = PaperTradingWorker(
            client=_MockClient(),
            watcher=_MockWatcher(),
            storage=storage,
            lr_predictor=_MockPredictor(),
            nn_predictor=_MockPredictor(),
            webhook_url="",
            patch_id=61,
        )
        with caplog.at_level(logging.INFO):
            res2 = worker2.run_once(bankroll_usd=1000.0)

        assert res2["new_trades"] == 0
        assert len(storage.list_all_trades()) == 1
        assert not any("[UNMATCHED]" in r.message for r in caplog.records)
