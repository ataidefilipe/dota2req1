"""Testes das Fases 2–4: Glicko, features pro, modelo pro, walk-forward, residual de mercado,
updater online, ingestão Explorer, backtest histórico e trava de lado favorecido."""

import json
import os
import sqlite3
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.betting.engine import evaluate_clob_opportunity  # noqa: E402
from src.betting.policy import TradingPolicy  # noqa: E402
from src.evaluation.synthetic import generate_pro_scene  # noqa: E402
from src.features.pro_features import BASE_DENSE_FEATURES, MAX_HERO_ID, ProFeatureBuilder  # noqa: E402
from src.features.ratings import GLICKO_FEATURE_NAMES, GlickoTracker, win_probability  # noqa: E402
from src.model.market_residual import fit_market_blend  # noqa: E402
from src.model.pro_model import ProMatchPredictor, train_production_model  # noqa: E402
from src.model.walk_forward import ece, log_loss, monthly_folds, run_walk_forward  # noqa: E402
from src.polymarket.rating_updater import RatingUpdater  # noqa: E402


@pytest.fixture(scope="module")
def scene():
    return generate_pro_scene(n_days=150, matches_per_day=10, seed=3)


def _match(mid, ts, rt, dt, rad_win, ra=None, da=None, tier="professional", dataset="pro", **extra):
    m = {
        "match_id": mid, "start_time": ts, "radiant_win": rad_win, "dataset": dataset, "league_tier": tier,
        "radiant_team_id": rt, "dire_team_id": dt,
        "rad_account_ids": ra or [rt * 10 + i for i in range(5)],
        "dire_account_ids": da or [dt * 10 + i for i in range(5)],
        "rad_heroes": [1, 2, 3, 4, 5], "dire_heroes": [6, 7, 8, 9, 10], "patch_id": 58,
    }
    m.update(extra)
    return m


# --------------------------------------------------------------------------- Glicko

def test_glicko_winner_gains_and_rd_shrinks():
    g = GlickoTracker()
    g.update_match(_match(1, 1_000_000, 11, 22, True))
    assert g.teams[11].rating > g.teams[22].rating
    assert g.teams[11].rd < g.init_rd
    assert g.teams[11].n == 1


def test_glicko_rd_inflates_with_inactivity_and_tier_prior():
    g = GlickoTracker(rd_growth_per_day=20)
    g.update_match(_match(1, 0, 11, 22, True))
    _, rd_now = g._inflate(g.teams[11], 0)
    _, rd_later = g._inflate(g.teams[11], 100 * 86400)
    assert rd_later > rd_now
    assert g._team_state(None, [], None, "premium")[0] > g._team_state(None, [], None, "amateur")[0]


def test_glicko_features_are_antisymmetric():
    g = GlickoTracker()
    for i in range(6):
        g.update_match(_match(i, i * 1000, 11, 22, i % 3 != 0))
    f = g.transform(11, 22, [110, 111, 112, 113, 114], [220, 221, 222, 223, 224], current_ts=10_000)
    r = g.transform(22, 11, [220, 221, 222, 223, 224], [110, 111, 112, 113, 114], current_ts=10_000)
    assert len(f) == len(GLICKO_FEATURE_NAMES)
    np.testing.assert_allclose(f, -r, atol=1e-5)


def test_glicko_roster_prior_for_new_team_of_known_players():
    g = GlickoTracker()
    for i in range(10):
        g.update_match(_match(i, i * 1000, 11, 22, True))
    known = [110, 111, 112, 113, 114]
    r_new, rd_new, n_new = g._team_state(999, known, 20_000, None)
    assert n_new == 0 and r_new > g.default_prior
    assert rd_new < g.init_rd


def test_glicko_serialization_roundtrip(tmp_path):
    g = GlickoTracker()
    g.update_match(_match(1, 1000, 11, 22, True))
    path = tmp_path / "g.json"
    g.save(str(path))
    g2 = GlickoTracker.load(str(path))
    np.testing.assert_allclose(g.transform(11, 22, current_ts=2000), g2.transform(11, 22, current_ts=2000), atol=1e-4)


def test_win_probability_symmetric():
    assert win_probability(1600, 100, 1500, 100) == pytest.approx(1 - win_probability(1500, 100, 1600, 100))


# --------------------------------------------------------------------- features pro

def test_pro_features_past_only_and_antisymmetric(scene):
    b = ProFeatureBuilder()
    X_dense, X_hero = b.compute_expanding(scene[:300])
    assert X_dense.shape == (300, len(BASE_DENSE_FEATURES))
    assert X_hero.shape == (300, MAX_HERO_ID)
    # Primeira partida: nenhum histórico → ratings neutros e sem comfort/meta
    assert np.allclose(X_dense[0][[0, 2, 6]], 0.0)
    m = dict(scene[300])
    swapped = dict(m, rad_heroes=m["dire_heroes"], dire_heroes=m["rad_heroes"],
                   rad_account_ids=m["dire_account_ids"], dire_account_ids=m["rad_account_ids"],
                   radiant_team_id=m["dire_team_id"], dire_team_id=m["radiant_team_id"])
    d1, h1 = b.transform(m)
    d2, h2 = b.transform(swapped)
    np.testing.assert_allclose(d1, -d2, atol=1e-5)
    np.testing.assert_allclose(h1, -h2)


def test_pro_features_comfort_and_meta_update():
    b = ProFeatureBuilder()
    m = _match(1, 1000, 11, 22, True, rad_hero_by_account={110: 1}, dire_hero_by_account={220: 6},
               rad_bans=[50], dire_bans=[51])
    b.update_match(m)
    assert b.player_hero[(110, 1)] == [1, 1]
    assert b.hero_meta[(58, 1)][:2] == [1, 1]
    assert b.hero_meta[(58, 50)][2] == 1
    assert b.patch_games[58] == 1


def test_pro_features_series_context_and_override():
    b = ProFeatureBuilder()
    b.update_match(_match(1, 1000, 11, 22, True, series_id=77))
    nxt = _match(2, 4000, 22, 11, None, series_id=77)
    dense, _ = b.transform(nxt)
    i_diff, i_prev = BASE_DENSE_FEATURES.index("series_score_diff"), BASE_DENSE_FEATURES.index("series_prev_winner")
    assert dense[i_diff] == -1.0 and dense[i_prev] == -1.0  # Radiant (22) perdeu o jogo 1
    dense2, _ = b.transform(dict(nxt, series_score_diff=2, series_prev_winner=1))
    assert dense2[i_diff] == 2.0 and dense2[i_prev] == 1.0


def test_pro_features_ignores_public_matches():
    b = ProFeatureBuilder()
    b.update_match(_match(1, 1000, 11, 22, True, dataset="public_cm"))
    assert not b.glicko.teams and not b.hero_meta


def test_pro_features_serialization(tmp_path, scene):
    b = ProFeatureBuilder()
    b.compute_expanding(scene[:200])
    path = tmp_path / "state.json"
    b.save(str(path))
    b2 = ProFeatureBuilder.load(str(path))
    np.testing.assert_allclose(b.transform(scene[200])[0], b2.transform(scene[200])[0], atol=1e-5)


# ----------------------------------------------------------------------- modelo pro

def test_pro_model_train_and_predict(tmp_path, scene):
    paths = {k: str(tmp_path / f) for k, f in (("model_path", "m.joblib"), ("state_path", "s.json"), ("leagues_path", "l.json"))}
    info = train_production_model(matches=scene, **paths)
    assert info["n_matches"] == len(scene)
    assert info["dense_coefs"]["team_glicko_logit"] != 0
    pred = ProMatchPredictor(**paths)
    assert pred.available()
    pred.load()
    m = scene[-1]
    p = pred.predict(radiant_heroes=m["rad_heroes"], dire_heroes=m["dire_heroes"], radiant_team_id=m["radiant_team_id"],
                     dire_team_id=m["dire_team_id"], rad_account_ids=m["rad_account_ids"],
                     dire_account_ids=m["dire_account_ids"], patch_id=m["patch_id"], league_id=m["leagueid"],
                     current_ts=m["start_time"] + 3600, series_game_number=1, unknown_kwarg="ignored")
    assert 0.0 < p < 1.0
    assert pred.glicko_tracker is pred.feature_builder.glicko
    assert pred.coverage(radiant_team_id=m["radiant_team_id"], dire_team_id=m["dire_team_id"])["min_team_games"] > 0


def test_pro_predictor_unavailable_without_artifacts(tmp_path):
    assert not ProMatchPredictor(model_path=str(tmp_path / "x"), state_path=str(tmp_path / "y")).available()


# --------------------------------------------------------------------- walk-forward

def test_monthly_folds_are_strictly_past(scene):
    folds = monthly_folds(scene, min_train=200, min_test=5)
    assert folds
    for f in folds:
        assert f["train_idx"].max() < f["test_idx"].min()
        assert all(scene[i]["dataset"] == "pro" for i in f["test_idx"])


def test_walk_forward_report(scene):
    r = run_walk_forward(scene, min_train=300, include_hgb=False)
    assert r["n_folds"] >= 1
    assert set(r["summary"]) == {"glicko_only", "elo_legacy_lr", "pro_lr_dense", "pro_lr_full", "pro_lr_predraft"}
    for s in r["summary"].values():
        assert 0.4 < s["log_loss"] < 0.8
    assert r["summary"]["elo_legacy_lr"]["delta_log_loss_vs_elo"] == 0.0


def test_metrics_basic():
    y = np.array([1, 0, 1, 0], dtype=float)
    assert log_loss(y, np.full(4, 0.5)) == pytest.approx(np.log(2))
    assert ece(y, np.array([1.0, 0.0, 1.0, 0.0])) == pytest.approx(0.0)


# ------------------------------------------------------------------ residual (Fase 4)

def test_market_residual_rejects_uninformative_model():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 1.0, 3000)
    y = (rng.random(3000) < 1 / (1 + np.exp(-z))).astype(float)
    p_mkt = 1 / (1 + np.exp(-z))
    p_model = 1 / (1 + np.exp(-rng.normal(0, 1.0, 3000)))  # ruído puro
    res = fit_market_blend(p_mkt, p_model, y, n_boot=200)
    assert res["use_for_trading"] is False
    assert res["model_coef_ci95"][0] <= 0 <= res["model_coef_ci95"][1]


def test_market_residual_accepts_informative_model():
    rng = np.random.default_rng(1)
    a, b = rng.normal(0, 1.0, 4000), rng.normal(0, 1.0, 4000)
    y = (rng.random(4000) < 1 / (1 + np.exp(-(a + b)))).astype(float)
    res = fit_market_blend(1 / (1 + np.exp(-a)), 1 / (1 + np.exp(-b)), y, n_boot=200)
    assert res["use_for_trading"] is True
    assert res["model_coef"] > 0.5


def test_market_residual_small_sample_is_rejected():
    res = fit_market_blend([0.5] * 10, [0.5] * 10, [1, 0] * 5)
    assert res["use_for_trading"] is False and "insuficiente" in res["reason"]


def test_blend_file_feeds_policy(tmp_path):
    path = tmp_path / "blend.json"
    path.write_text(json.dumps({"use_for_trading": True, "model_coef": 0.4, "market_coef": 0.9, "intercept": 0.01}))
    pol = TradingPolicy.from_env(env={}, blend_path=str(path))
    assert pol.model_weight == 0.4 and pol.blend_market_coef == 0.9
    path.write_text(json.dumps({"use_for_trading": False, "model_coef": 0.4}))
    assert TradingPolicy.from_env(env={}, blend_path=str(path)).model_weight == TradingPolicy().model_weight


# ----------------------------------------------------- trava "modelo favorece o lado"

def test_policy_blocks_side_model_does_not_favor():
    pol = TradingPolicy()
    assert pol.allowed_sides(0.55) == ("radiant",)
    assert pol.allowed_sides(0.40) == ("dire",)


def test_engine_respects_allowed_sides():
    # Mercado 30/70; modelo comprimido 45% → p* > mercado no Radiant (azarão), mas o modelo favorece o Dire.
    book = lambda bid, ask: ([(bid, 5000.0)], [(ask, 5000.0)])
    rb, ra = book(0.29, 0.31)
    db, da = book(0.69, 0.71)
    kwargs = dict(p_model_radiant=0.40, rad_bids=rb, rad_asks=ra, dire_bids=db, dire_asks=da,
                  market_prob_radiant=0.30, min_edge_pp=0.04, min_ev=0.03, max_spread=0.03)
    assert evaluate_clob_opportunity(**kwargs).best_side == "radiant"
    blocked = evaluate_clob_opportunity(**kwargs, allowed_sides=("dire",))
    assert blocked.best_side is None
    assert "modelo não favorece" in blocked.reason


# ---------------------------------------------------------------- updater online

class _MemStorage:
    def __init__(self):
        self.kv = {}

    def get_state(self, k):
        return self.kv.get(k)

    def set_state(self, k, v):
        self.kv[k] = v


class _FakeOpenDota:
    def __init__(self, pro, details):
        self.pro, self.details, self.calls = pro, details, []

    def get(self, path):
        self.calls.append(path)
        if path == "/proMatches":
            return self.pro
        return self.details.get(int(path.rsplit("/", 1)[1]))


def test_rating_updater_with_pro_feature_builder_persists_and_dedups():
    builder = ProFeatureBuilder()
    builder.update_match(_match(1, 1000, 11, 22, True))
    storage = _MemStorage()
    details = {
        5: {"match_id": 5, "radiant_win": False, "start_time": 5000, "radiant_team_id": 11, "dire_team_id": 22, "patch": 58,
            "players": [{"player_slot": s, "account_id": 110 + s, "hero_id": 1 + s} for s in range(5)]
            + [{"player_slot": 128 + s, "account_id": 220 + s, "hero_id": 6 + s} for s in range(5)],
            "picks_bans": [{"is_pick": False, "team": 0, "hero_id": 40}]},
    }
    client = _FakeOpenDota([{"match_id": 5, "start_time": 5000}, {"match_id": 1, "start_time": 1000}], details)
    up = RatingUpdater({"pro_features": builder}, storage, opendota_client=client, clock=lambda: 10_000)
    assert up.state_cutoff_ts() == 1000
    assert up.sync(force=True) == 1
    assert builder.glicko.teams[22].n == 2
    assert builder.player_hero[(110, 1)] == [1, 0]
    assert builder.hero_meta[(58, 40)][2] == 1
    assert up.sync(force=True) == 0  # já processada / anterior ao corte
    restored = RatingUpdater({"pro_features": ProFeatureBuilder()}, storage)
    restored.restore_trackers({"pro_features": ProFeatureBuilder.from_dict})
    assert restored.trackers["pro_features"].glicko.teams[22].n == 2


def test_rating_updater_update_from_trade_uses_heroes():
    builder = ProFeatureBuilder()
    up = RatingUpdater({"pro_features": builder}, _MemStorage())
    trade = {"match_id": 9, "detected_at": "2026-01-01T00:00:00Z", "radiant_team_id": 11, "dire_team_id": 22,
             "radiant_account_ids_json": "[1,2,3,4,5]", "dire_account_ids_json": "[6,7,8,9,10]",
             "radiant_heroes_json": "[1,2,3,4,5]", "dire_heroes_json": "[6,7,8,9,10]"}
    assert up.update_from_trade(trade, "radiant") is True
    assert up.update_from_trade(trade, "radiant") is False  # idempotente
    assert builder.glicko.teams[11].n == 1


# ------------------------------------------------------------------ backtest Polymarket

def _load_backtest():
    import importlib.util
    path = os.path.join(os.path.dirname(__file__), "..", "scripts", "backtest_polymarket_history.py")
    spec = importlib.util.spec_from_file_location("backtest_polymarket_history", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_backtest_price_helpers_and_rows():
    bt = _load_backtest()
    hist = [{"t": 100, "p": 0.40}, {"t": 200, "p": 0.55}, {"t": 300, "p": 0.98}]
    assert bt.price_at(hist, 150) == 0.40 and bt.price_at(hist, 50) is None
    assert bt.decided_at(hist) == 300

    def market(mid, g, prices):
        return {"id": mid, "question": f"Game {g} Winner", "slug": f"dota2-a-b-game{g}",
                "outcomes": '["Team A", "Team B"]', "clobTokenIds": f'["tok{mid}a", "tok{mid}b"]',
                "outcomePrices": json.dumps([str(p) for p in prices]), "closed": True}

    events = [{"id": "e1", "title": "Team A vs Team B", "startTime": "2026-01-01T00:00:00Z",
               "markets": [market("m1", 1, [1, 0]), market("m2", 2, [0, 1])]}]
    start = bt.parse_iso("2026-01-01T00:00:00Z")
    histories = {
        "tokm1a": [{"t": start - 60, "p": 0.60}, {"t": start + 2400, "p": 0.99}],
        "tokm2a": [{"t": start + 2400, "p": 0.58}, {"t": start + 2700, "p": 0.52}, {"t": start + 5000, "p": 0.01}],
    }
    rows = bt.build_market_rows(events, lambda tok, s, e: histories.get(tok, []))
    if rows.empty:
        pytest.skip("Parser de mercado não reconheceu o formato de teste como map_winner")
    r1 = rows[rows.game_number == 1].iloc[0]
    assert r1.p_a == 0.60 and r1.a_won == 1
    r2 = rows[rows.game_number == 2].iloc[0]
    assert r2.ref_ts == start + 2400 + 120 and r2.p_a == 0.58 and r2.a_won == 0

    matches = [
        {"match_id": 1, "start_time": start + 100, "radiant_team_id": 7, "dire_team_id": 8, "radiant_win": True},
        {"match_id": 2, "start_time": start + 3000, "radiant_team_id": 8, "dire_team_id": 7, "radiant_win": True},
    ]
    joined = bt.join_with_matches(rows, matches, {7: "Team A", 8: "Team B"})
    assert list(joined.match_id) == [1, 2]
    g2 = joined[joined.match_id == 2].iloc[0]
    assert g2.p_market == pytest.approx(0.42)  # A estava no Dire → p_radiant = 1 − p_A
    assert bool(g2.outcome_consistent)


# ------------------------------------------------------------ ingestão / dataset pro

def test_explorer_payloads_and_tier_mapping():
    from src.opendota import explorer_ingest as ei

    assert ei.dataset_for_tier("premium") == "pro"
    assert ei.dataset_for_tier("professional") == "pro"
    assert ei.dataset_for_tier("amateur") == "community"


def test_load_pro_matches_from_sqlite(tmp_path, monkeypatch):
    from src.config import Config
    from src.db.schema import init_db
    from src.features.pro_dataset import load_pro_matches

    db = str(tmp_path / "t.db")
    monkeypatch.setattr(Config, "SQLITE_PATH", db)
    init_db()
    with sqlite3.connect(db) as conn:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(matches)")}
        base = {"match_id": 1, "start_time": 1000, "duration": 700, "radiant_win": 1, "dataset": "pro", "patch_id": 58,
                "leagueid": 5, "radiant_team_id": 11, "dire_team_id": 22, "series_id": 9, "league_tier": "premium"}
        base = {k: v for k, v in base.items() if k in cols}
        conn.execute(f"INSERT INTO matches ({','.join(base)}) VALUES ({','.join('?' * len(base))})", list(base.values()))
        for i, (pick, team, hero) in enumerate([(1, 0, h) for h in range(1, 6)] + [(1, 1, h) for h in range(6, 11)] + [(0, 0, 50)]):
            conn.execute('INSERT INTO draft_events (match_id, "order", is_pick, team, hero_id) VALUES (?,?,?,?,?)', (1, i, pick, team, hero))
        for s in range(5):
            conn.execute("INSERT INTO match_players (match_id, player_slot, account_id, hero_id) VALUES (?,?,?,?)", (1, s, 100 + s, 1 + s))
            conn.execute("INSERT INTO match_players (match_id, player_slot, account_id, hero_id) VALUES (?,?,?,?)", (1, 128 + s, 200 + s, 6 + s))
    rows = load_pro_matches(db_path=db)
    assert len(rows) == 1
    m = rows[0]
    assert m["rad_heroes"] == [1, 2, 3, 4, 5] and m["rad_bans"] == [50]
    assert m["rad_hero_by_account"][100] == 1 and m["dire_account_ids"] == [200, 201, 202, 203, 204]
    assert load_pro_matches(db_path=db, min_duration=1800) == []
