"""Testes da fase P (predição pelo draft): features D2/D3/D6/D7, pubs, FM, avaliação, runner e P1.

Tudo com dados sintéticos e clientes falsos — sem rede e sem o banco real.
"""

import json
import os
import sqlite3
import sys
from datetime import datetime, timezone

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.evaluation.synthetic import generate_pro_scene  # noqa: E402
from src.features.draft_extras import DraftOptions, heroes_from_draft, shrunk_rate  # noqa: E402
from src.features.pro_features import BASE_DENSE_FEATURES, ProFeatureBuilder  # noqa: E402
from src.features.pub_stats import PubHeroStats, coverage_report, load_pub_rows, normalize_pub_row  # noqa: E402
from src.model import draft_eval  # noqa: E402
from src.model.draft_experiments import (  # noqa: E402
    EXPERIMENTS, MAX_VARIANTS, FeatureCache, resolve_variant, select_columns,
)
from src.model.fm_draft import DraftFM, hero_index_matrix  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import check_draft_data  # noqa: E402
import collect_pubs_high_rank as collector  # noqa: E402
import run_draft_experiments  # noqa: E402

DAY = 86400
ALL_ANTISYM = dict(comfort_half_life_days=60, comfort_patch_weight=2.0, ban_denial=True, meta_prior_mode="hier",
                   composition=True, tempo=True, style_fit=True, lastpick_counter=True)


@pytest.fixture(scope="module")
def scene():
    return generate_pro_scene(n_days=90, matches_per_day=8, seed=11)


def _swap(m):
    s = dict(m)
    for a, b in (("rad_heroes", "dire_heroes"), ("rad_bans", "dire_bans"), ("rad_account_ids", "dire_account_ids"),
                 ("rad_hero_by_account", "dire_hero_by_account"), ("radiant_team_id", "dire_team_id")):
        s[a], s[b] = m.get(b), m.get(a)
    s["draft"] = [(o, p, 1 - t, h) for o, p, t, h in m["draft"]]
    s["radiant_win"] = not m["radiant_win"]
    return s


# ------------------------------------------------------------------ features

def test_default_options_keep_production_features():
    assert ProFeatureBuilder().dense_feature_names == BASE_DENSE_FEATURES
    assert ProFeatureBuilder(draft_options={}).dense_feature_names == BASE_DENSE_FEATURES
    assert "draft_options" not in ProFeatureBuilder().to_dict()
    with pytest.raises(ValueError):
        DraftOptions.from_dict({"nao_existe": 1})


def test_extra_features_are_antisymmetric(scene):
    b = ProFeatureBuilder(draft_options=ALL_ANTISYM, use_draft_order=True, use_hero_pairs=True)
    b.compute_expanding(scene[:-50])
    for m in scene[-50:-40]:
        x, h = b.transform(m)
        xs, hs = b.transform(_swap(m))
        np.testing.assert_allclose(xs, -x, atol=1e-5)
        np.testing.assert_allclose(hs, -h)
    assert len(b.dense_feature_names) == len(x)


def test_patch_side_is_not_flipped(scene):
    b = ProFeatureBuilder(draft_options={"patch_side": True})
    b.compute_expanding(scene)
    i = b.dense_feature_names.index("patch_radiant_bias")
    m = scene[-1]
    assert b.transform(m)[0][i] == pytest.approx(b.transform(_swap(m))[0][i])
    n, w = b.patch_side[int(m["patch_id"])]
    assert b.transform(m)[0][i] == pytest.approx(shrunk_rate(w, n, 50.0) - 0.5, abs=1e-6)


def _mini_match(ts, rad_acc_hero, dire_acc_hero, rad_win=True, patch=1, rad_bans=(), dire_bans=(), duration=2000):
    return {
        "match_id": ts, "start_time": ts, "radiant_win": rad_win, "dataset": "pro", "patch_id": patch,
        "duration": duration, "radiant_team_id": 1, "dire_team_id": 2,
        "rad_heroes": list(rad_acc_hero.values()), "dire_heroes": list(dire_acc_hero.values()),
        "rad_account_ids": list(rad_acc_hero), "dire_account_ids": list(dire_acc_hero),
        "rad_hero_by_account": dict(rad_acc_hero), "dire_hero_by_account": dict(dire_acc_hero),
        "rad_bans": list(rad_bans), "dire_bans": list(dire_bans), "draft": [],
    }


def test_comfort_half_life_and_patch_weight():
    b = ProFeatureBuilder(draft_options={"comfort_half_life_days": 30})
    b.update_match(_mini_match(0, {10: 5}, {20: 6}))
    n, w = b._player_hero_counts(10, 5, 30 * DAY, 1)
    assert n == pytest.approx(0.5) and w == pytest.approx(0.5)

    b = ProFeatureBuilder(draft_options={"comfort_patch_weight": 3.0})
    b.update_match(_mini_match(1, {10: 5}, {20: 6}, patch=1))
    b.update_match(_mini_match(2, {10: 5}, {20: 6}, patch=1))
    b.update_match(_mini_match(3, {10: 5}, {20: 6}, patch=2))
    n, _ = b._player_hero_counts(10, 5, 4, 2)
    assert n == pytest.approx(3 + 2 * 1)  # 3 jogos + (peso − 1) × 1 jogo no patch atual


def test_ban_denial_sign():
    b = ProFeatureBuilder(draft_options={"ban_denial": True})
    for t in range(9):
        b.update_match(_mini_match(t, {10: 7}, {20: 8}))
    m = _mini_match(100, {10: 1}, {20: 2}, dire_bans=[7])  # Dire bane o herói de conforto do Radiant
    x, _ = b.transform(m)
    i = b.dense_feature_names.index("ban_denial_diff")
    assert x[i] == pytest.approx(-np.log1p(9), abs=1e-5)


class _FakePubs:
    def __init__(self, wr, n):
        self.wr, self.n = wr, n

    def hero_wr(self, hero, patch, ts):
        return self.wr, self.n


def test_hierarchical_meta_prior():
    b = ProFeatureBuilder(draft_options={"meta_prior_mode": "hier", "meta_carry": 0.5})
    for t in range(40):
        b.update_match(_mini_match(t, {10: 3}, {20: 4}, rad_win=t < 30, patch=1))
    prev = 0.5 + 0.5 * (shrunk_rate(30, 40, 20.0) - 0.5)
    assert b._meta_prior_mean(3, 2, 1000) == pytest.approx(prev)
    assert ProFeatureBuilder()._meta_prior_mean(3, 2, 1000) == 0.5
    b.pub_stats = _FakePubs(0.6, 2000)
    assert b._meta_prior_mean(3, 2, 1000) == pytest.approx(0.5 * 0.6 + 0.5 * prev)


def test_tempo_and_style_state():
    b = ProFeatureBuilder(draft_options={"tempo": True, "style_fit": True})
    for t in range(30):
        b.update_match(_mini_match(t, {10: 3}, {20: 4}, rad_win=True, duration=3000))   # herói 3 vence jogos longos
        b.update_match(_mini_match(t + 100, {10: 3}, {20: 4}, rad_win=False, duration=1500))  # e perde curtos
    assert b._hero_scaling(3, 1) > 0.2 and b._hero_scaling(4, 1) < -0.2
    assert set(b.team_style) == {1, 2}


def test_serialization_roundtrip_with_options(scene):
    b = ProFeatureBuilder(draft_options=ALL_ANTISYM)
    b.compute_expanding(scene)
    b2 = ProFeatureBuilder.from_dict(json.loads(json.dumps(b.to_dict())))
    assert b2.opts == b.opts
    np.testing.assert_allclose(b.transform(scene[-1])[0], b2.transform(scene[-1])[0], atol=1e-4)


def test_heroes_from_draft_order():
    draft = [(3, True, 1, 30), (0, False, 0, 9), (1, True, 0, 10), (2, True, 1, 20), (4, True, 0, 11)]
    assert heroes_from_draft(draft) == ([10, 11], [20, 30])


# ------------------------------------------------------------------ pubs

def _pub(mid, ts, rad, dire, win=True, rank=80, dur=2000, patch=1):
    return {"match_id": mid, "start_time": ts, "duration": dur, "radiant_win": win, "avg_rank_tier": rank,
            "game_mode": 22, "rad_heroes": rad, "dire_heroes": dire, "patch_id": patch}


def test_normalize_pub_row_drops_accounts_and_validates():
    raw = {"match_id": 1, "start_time": 10, "duration": 1900, "radiant_win": False, "avg_rank_tier": 81,
           "radiant_team": "1,2,3,4,5", "dire_team": [6, 7, 8, 9, 10], "account_id": 123, "players": [{"account_id": 1}]}
    row = normalize_pub_row(raw, patch_dates={1: 0.0})
    assert row["rad_heroes"] == [1, 2, 3, 4, 5] and row["patch_id"] == 1
    assert not any("account" in k or k == "players" for k in row)
    assert normalize_pub_row({**raw, "radiant_team": [1, 2, 3, 4]}) is None
    assert normalize_pub_row({**raw, "dire_team": [1, 7, 8, 9, 10]}) is None


def test_pub_stats_as_of_has_no_leakage():
    rows = [_pub(1, 100, [1, 2, 3, 4, 5], [6, 7, 8, 9, 10], win=True),
            _pub(2, 200, [1, 2, 3, 4, 5], [6, 7, 8, 9, 10], win=False),
            _pub(3, 300, [1, 2, 3, 4, 5], [6, 7, 8, 9, 10], win=False)]
    s = PubHeroStats(rows)
    assert s.hero_wr(1, 1, 200) == (1.0, 1)  # só a partida de t=100 (estritamente antes)
    assert s.hero_wr(1, 1, 150) == (1.0, 1)  # voltar no tempo reconstrói o estado
    assert s.hero_wr(1, 1, 301) == (pytest.approx(1 / 3), 3)
    assert s.hero_wr(1, 2, 301) == (0.5, 0)
    assert len(s.rows_before(250)) == 2


def test_builder_uses_pubs_only_from_the_past():
    rows = [_pub(1, 50, [3, 2, 1, 5, 6], [7, 8, 9, 10, 11], win=True), _pub(2, 10 ** 9, [3, 2, 1, 5, 6], [7, 8, 9, 10, 11])]
    b = ProFeatureBuilder(draft_options={"meta_prior_mode": "hier", "pub_prior_k": 1.0}, pub_stats=PubHeroStats(rows))
    assert b._meta_prior_mean(3, 1, 100) == pytest.approx(0.5 * 1.0 + 0.5 * 0.5)


class _FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, endpoint, params=None):
        self.calls.append((endpoint, dict(params or {})))
        return self.responses.pop(0) if self.responses else []


def test_collect_public_api_filters_and_paginates(tmp_path):
    page1 = [{"match_id": 30, "start_time": 300, "duration": 2000, "radiant_win": True, "avg_rank_tier": 82,
              "game_mode": 22, "radiant_team": [1, 2, 3, 4, 5], "dire_team": [6, 7, 8, 9, 10]},
             {"match_id": 29, "start_time": 290, "duration": 2000, "radiant_win": True, "avg_rank_tier": 70,
              "game_mode": 22, "radiant_team": [1, 2, 3, 4, 5], "dire_team": [6, 7, 8, 9, 10]}]
    page2 = [{"match_id": 20, "start_time": 200, "duration": 600, "radiant_win": False, "avg_rank_tier": 85,
              "game_mode": 22, "radiant_team": [1, 2, 3, 4, 5], "dire_team": [6, 7, 8, 9, 10]}]
    client = _FakeClient([page1, page2, []])
    rows = collector.collect_public_api(client, collector.RequestBudget(10), {1: 0.0}, min_rank=80)
    assert [r["match_id"] for r in rows] == [30]  # rank 70 e jogo de 10 min descartados
    assert client.calls[1][1]["less_than_match_id"] == 29
    out = tmp_path / "pubs"
    assert collector.write_rows(rows, str(out), "a.jsonl", set()) == 1
    assert collector.write_rows(rows, str(out), "b.jsonl", collector.existing_match_ids(str(out))) == 0
    rep = collector.write_coverage(str(out), str(tmp_path / "cov.json"))
    assert rep["total_matches"] == 1 and rep["by_patch"]["1"]["heroes_seen"] == 10


def test_collect_explorer_falls_back_to_join_query():
    ok = {"rows": [{"match_id": 1, "start_time": 5, "duration": 2000, "radiant_win": True, "avg_rank_tier": 80,
                    "game_mode": 22, "radiant_team": "1,2,3,4,5", "dire_team": "6,7,8,9,10"}]}
    client = _FakeClient([{"err": "column radiant_team does not exist"}, ok, {"rows": []}])
    rows = collector.collect_explorer(client, 0, 2 * DAY, collector.RequestBudget(10), {1: 0.0})
    assert len(rows) == 1 and len(client.calls) == 3
    assert "public_player_matches" in client.calls[1][1]["sql"]
    assert "public_player_matches" in client.calls[2][1]["sql"]  # a variante que funcionou vira a primeira


def test_coverage_report_counts():
    rep = coverage_report([_pub(1, 0, [1, 2, 3, 4, 5], [6, 7, 8, 9, 10]), _pub(2, 9, [1, 2, 3, 4, 11], [6, 7, 8, 9, 10])])
    assert rep["1"]["matches"] == 2 and rep["1"]["heroes_seen"] == 11 and rep["1"]["hero_games_min"] == 1


# ------------------------------------------------------------------ FM

def test_fm_recovers_planted_synergy_and_counter():
    rng = np.random.default_rng(0)
    n, heroes = 6000, np.arange(1, 21)
    R, D, y = np.zeros((n, 5), int), np.zeros((n, 5), int), np.zeros(n)
    for i in range(n):
        h = rng.choice(heroes, 10, replace=False)
        R[i], D[i] = h[:5], h[5:]
        z = 1.5 * ((1 in R[i]) and (2 in R[i])) - 1.5 * ((1 in D[i]) and (2 in D[i]))
        z += 1.5 * ((3 in R[i]) and (4 in D[i])) - 1.5 * ((3 in D[i]) and (4 in R[i]))
        y[i] = rng.random() < 1 / (1 + np.exp(-z))
    fm = DraftFM(n_heroes=21, rank=4, use_dense=False, epochs=60, lr=0.03, l2_factor=1e-4, l2_hero=1e-4,
                 patience=8, seed=1).fit(None, R, D, y)
    others = [fm.pair_synergy(a, b) for a in range(5, 21) for b in range(a + 1, 21)]
    assert fm.pair_synergy(1, 2) > np.percentile(others, 95)
    counters = [abs(fm.pair_counter(a, b)) for a in range(5, 21) for b in range(5, 21) if a != b]
    assert fm.pair_counter(3, 4) > np.percentile(counters, 95)
    z, zs = fm.decision_function(None, R[:50], D[:50]), fm.decision_function(None, D[:50], R[:50])
    np.testing.assert_allclose(z + zs, 2 * float(fm.params["b"].detach()), atol=1e-4)


def test_hero_index_matrix_pads():
    R, D = hero_index_matrix([{"rad_heroes": [1, 2], "dire_heroes": [3, 4, 5, 6, 7]}])
    assert R.tolist() == [[1, 2, 0, 0, 0]] and D.tolist() == [[3, 4, 5, 6, 7]]


# ------------------------------------------------------------------ avaliação

def test_paired_bootstrap_and_keep_rule():
    rng = np.random.default_rng(3)
    n = 3000
    q = rng.uniform(0.25, 0.75, n)  # probabilidade verdadeira: a variante calibrada deve ganhar da constante
    y = (rng.random(n) < q).astype(float)
    p_base = 0.5 + 0.3 * (q - 0.5)  # achatada: pior em LL e em calibração
    p_good = q
    groups = np.repeat(np.arange(n // 3), 3)
    cmp = draft_eval.compare_predictions(y, p_base, p_good, groups, {"tier=premium": np.ones(n, bool)}, n_boot=300)
    assert cmp["delta_log_loss"]["ci_high"] < 0 and cmp["delta_log_loss"]["n_groups"] == n // 3
    assert cmp["keep"]["keep"] is True
    cmp_bad = draft_eval.compare_predictions(y, p_good, p_base, groups, None, n_boot=300)
    assert cmp_bad["keep"]["keep"] is False and cmp_bad["keep"]["reasons"]


def test_windows_cuts_and_series_numbers():
    ts_dev, ts_final, ts_hold = draft_eval.DEV_END - DAY, draft_eval.DEV_END + DAY, draft_eval.HOLDOUT_START + DAY
    ms = [{"match_id": i, "start_time": t, "series_id": 7 if i < 3 else None, "patch_id": 1, "league_tier": tier}
          for i, (t, tier) in enumerate([(ts_dev, "premium"), (ts_dev + 1, "premium"), (ts_final, "professional"),
                                         (ts_final + 1, "amateur"), (ts_hold, "premium")])]
    kept = draft_eval.drop_holdout(ms)
    assert len(kept) == 4
    assert draft_eval.window_mask(kept, "dev").tolist() == [True, True, False, False]
    assert draft_eval.window_mask(kept, "final").tolist() == [False, False, True, True]
    assert draft_eval.series_game_numbers(kept).tolist() == [1, 2, 3, 1]
    cuts = draft_eval.cut_masks(kept, patch_dates={1: ts_dev - 20 * DAY})
    assert cuts["game=3+"].tolist() == [False, False, True, False]
    assert cuts["patch_age=15-45d"].tolist() == [True, True, True, True]
    assert cuts["tier=other"].tolist() == [False, False, False, True]


# ------------------------------------------------------------------ experimentos

def test_registry_respects_variant_cap_and_resolves():
    assert all(len(e["variants"]) <= MAX_VARIANTS for e in EXPERIMENTS.values())
    name, spec = resolve_variant("D2:hl180")
    assert spec["builder"]["draft_options"]["comfort_half_life_days"] == 180
    assert resolve_variant("baseline")[1]["model"]["kind"] == "lr"
    with pytest.raises(KeyError):
        resolve_variant("D2:nao_existe")
    names = BASE_DENSE_FEATURES + ("ban_denial_diff",)
    assert len(select_columns(names, {"features": "all", "drop": ["meta_wr_diff"]})) == len(names) - 1


def test_feature_cache_on_disk(tmp_path, scene):
    c1 = FeatureCache(scene, cache_dir=str(tmp_path))
    d1, h1, n1 = c1.get({"draft_options": {"ban_denial": True}})
    c2 = FeatureCache(scene, cache_dir=str(tmp_path))
    d2, h2, n2 = c2.get({"draft_options": {"ban_denial": True}})
    assert np.array_equal(d1, d2) and np.array_equal(h1, h2) and n1 == n2 and len(list(tmp_path.iterdir())) == 1


def test_runner_end_to_end_and_final_lock(tmp_path):
    common = ["--synthetic", "--synthetic-days", "400", "--synthetic-per-day", "5", "--n-boot", "100",
              "--min-train", "300", "--report-dir", str(tmp_path)]
    out = run_draft_experiments.main(common + ["--exp", "D1", "--only", "glicko_only", "dense"])
    res = json.load(open(out["D1"], encoding="utf-8"))
    assert set(res["variants"]) == {"glicko_only", "dense"} and res["phase"] == "dev"
    assert res["eval_to"] < draft_eval.DEV_END
    assert "keep" in res["variants"]["dense"]["vs_baseline"]
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"baseline": "baseline", "candidate": "D1:dense"}), encoding="utf-8")
    out = run_draft_experiments.main(common + ["--final", "--config", str(cfg)])
    fin = json.load(open(out["FINAL"], encoding="utf-8"))
    assert fin["eval_from"] >= draft_eval.DEV_END and "draft_lift" in fin
    assert (tmp_path / "FINAL_LOCK.json").exists()
    with pytest.raises(RuntimeError):
        run_draft_experiments.main(common + ["--final", "--config", str(cfg)])
    assert "FINAL" in open(out["summary"], encoding="utf-8").read()


# ------------------------------------------------------------------ P1

def _make_db(path):
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE matches (match_id INTEGER PRIMARY KEY, dataset TEXT, start_time INTEGER, duration INTEGER,
                              radiant_win BOOLEAN, patch_id INTEGER, series_id INTEGER);
        CREATE TABLE draft_events (match_id INTEGER, "order" INTEGER, is_pick BOOLEAN, team INTEGER, hero_id INTEGER);
        CREATE TABLE match_players (match_id INTEGER, player_slot INTEGER, account_id INTEGER, hero_id INTEGER);
    """)
    for mid in (1, 2):
        conn.execute("INSERT INTO matches VALUES (?, 'pro', ?, 2000, 1, 59, 9)", (mid, 1_760_000_000 + mid))
        for o in range(24):
            conn.execute("INSERT INTO draft_events VALUES (?, ?, ?, ?, ?)", (mid, o, int(o % 3 == 0), o % 2, o + 1))
        for s in range(10):
            conn.execute("INSERT INTO match_players VALUES (?, ?, ?, ?)", (mid, s, 1000 + s, s + 1))
    conn.commit()
    conn.close()


def test_check_db_reports_fields_without_accounts(tmp_path):
    db = tmp_path / "t.db"
    _make_db(str(db))
    out = tmp_path / "p1.json"
    res = check_draft_data.main(["--db", str(db), "--out", str(out)])
    assert res["db"]["matches_by_dataset"] == {"pro": 2}
    assert res["db"]["draft_events"]["order_usable"] is True
    assert res["db"]["match_players"]["filled_pct"]["lane_role"] is None
    text = out.read_text(encoding="utf-8")
    assert "1000" not in text  # nenhum account_id no relatório
    rows = {r["campo"]: r for r in res["table"]}
    assert rows["ordem do draft"]["banco"] is True and rows["faceta hero_variant (D8)"]["banco"] is False


def test_check_opendota_and_steam_with_fakes(tmp_path, monkeypatch):
    def od_get(ep, params):
        if ep.startswith("/matches/"):
            return {"match_id": 1, "picks_bans": [{"order": 0, "is_pick": False, "hero_id": 1, "team": 0}],
                    "players": [{"account_id": 5, "hero_id": 1, "lane_role": 1, "hero_variant": 2}]}
        if ep == "/publicMatches":
            return [{"match_id": 9, "start_time": 10, "avg_rank_tier": 80, "radiant_team": [1, 2, 3, 4, 5]}]
        return {"rows": [{"table_name": "public_matches", "column_name": "radiant_team"}]}

    od = check_draft_data.check_opendota(od_get, [1])
    assert od["matches"]["player_fields_pct"]["lane_role"] == 100.0
    assert od["matches"]["picks_bans_with_order_pct"] == 100.0
    assert od["explorer"]["columns"]["public_matches"] == ["radiant_team"]
    monkeypatch.delenv("STEAM_API_KEY", raising=False)
    assert check_draft_data.check_steam(lambda u, p: {})["available"] is False
    monkeypatch.setenv("STEAM_API_KEY", "segredo")
    payload = {"result": {"games": [{"match_id": 1, "players": [{"account_id": 7, "hero_id": 3}],
                                     "scoreboard": {"radiant": {"picks": [{"hero_id": 3}], "bans": [{"hero_id": 4}]},
                                                    "dire": {}}}]}}
    st = check_draft_data.check_steam(lambda u, p: payload)
    assert st["has_account_id"] is True and st["has_pick_order"] is False and st["sides_with_bans"] == 1
    assert "segredo" not in json.dumps(st) and "7" not in json.dumps(st["player_fields"])
