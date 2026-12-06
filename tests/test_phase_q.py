"""Testes da fase Q (previsão antes do horn): features Q2–Q7, latência, duas etapas, ingestão detalhada, Q0 e runner.

Tudo com dados sintéticos e clientes falsos: sem rede e sem o banco real.
"""

import copy
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from src.evaluation.synthetic import generate_pro_scene  # noqa: E402
from src.features.horn_features import (  # noqa: E402
    HornOptions, HornState, derive_positions, margin_score,
)
from src.features.pro_features import BASE_DENSE_FEATURES, ProFeatureBuilder  # noqa: E402
from src.model.offset_lr import OffsetLogit, TwoStageModel  # noqa: E402
from src.model import q_experiments as qx  # noqa: E402
from src.opendota import detail_ingest  # noqa: E402

import check_q0_data  # noqa: E402

ALL_OPTS = dict(team_margin="mix20", player_margin="gold20", roster=True, positions=True, lanes="all", mastery=True,
                series_ctx=True, rest_fatigue=True, region=True, meta_window_days=30.0)
CLUSTERS = {11: 1, 21: 2, 31: 3}


@pytest.fixture(scope="module")
def scene():
    return generate_pro_scene(n_days=150, matches_per_day=8, seed=11, with_details=True)


# ------------------------------------------------------------------ opções e integração

def test_synthetic_details_do_not_change_matches():
    a = generate_pro_scene(n_days=40, matches_per_day=6, seed=5)
    b = generate_pro_scene(n_days=40, matches_per_day=6, seed=5, with_details=True)
    assert len(a) == len(b)
    assert all(x["radiant_win"] == y["radiant_win"] and x["rad_heroes"] == y["rad_heroes"] for x, y in zip(a, b))
    parsed = [m for m in b if m["player_stats"]]
    assert 0.8 < len(parsed) / len(b) < 1.0
    assert all(len(m["player_stats"]) == 10 for m in parsed)


def test_default_options_keep_production_features(scene):
    d0, h0 = ProFeatureBuilder().compute_expanding(scene)
    d1, h1 = ProFeatureBuilder(horn_options={}).compute_expanding(scene)
    assert np.array_equal(d0, d1) and np.array_equal(h0, h1)
    assert ProFeatureBuilder().dense_feature_names == BASE_DENSE_FEATURES
    assert "horn_options" not in ProFeatureBuilder().to_dict()


def test_unknown_or_invalid_options_raise():
    with pytest.raises(ValueError):
        HornOptions.from_dict({"nao_existe": 1})
    with pytest.raises(ValueError):
        HornOptions(team_margin="mmr")
    with pytest.raises(ValueError):
        HornOptions(lanes="tudo")


def test_feature_vector_matches_names(scene):
    b = ProFeatureBuilder(horn_options=dict(ALL_OPTS, detail_lag_hours=6))
    b.horn._cluster_regions = CLUSTERS
    d, _ = b.compute_expanding(scene)
    assert d.shape[1] == len(b.dense_feature_names) == len(BASE_DENSE_FEATURES) + len(b.horn.names)
    assert np.isfinite(d).all()
    # sinais que precisam existir nos sintéticos
    col = {n: d[:, i] for i, n in enumerate(b.dense_feature_names)}
    for n in ("perf_team_rating_diff", "perf_player_rating_diff", "lineup_together_diff", "lane_player_diff",
              "mastery_diff", "series_prev_margin", "rest_days_log_diff", "region_rating_diff", "meta_recent_wr_diff"):
        assert np.mean(col[n] != 0) > 0.05, n


def _swap(m):
    s = copy.deepcopy(m)
    for a, b in (("radiant_team_id", "dire_team_id"), ("rad_account_ids", "dire_account_ids"),
                 ("rad_heroes", "dire_heroes"), ("rad_bans", "dire_bans"),
                 ("rad_hero_by_account", "dire_hero_by_account")):
        s[a], s[b] = m[b], m[a]
    s["radiant_win"] = not m["radiant_win"]
    return s


def test_features_are_antisymmetric(scene):
    st = HornState(dict(ALL_OPTS, detail_lag_hours=6), cluster_regions=CLUSTERS)
    for m in scene[:-40]:
        st.features(m, m["start_time"], m["patch_id"])
        st.update(m)
    checked = 0
    for m in scene[-40:]:
        f = np.array(st.features(m, m["start_time"], m["patch_id"]))
        g = np.array(st.features(_swap(m), m["start_time"], m["patch_id"]))
        assert np.allclose(f, -g, atol=1e-9)
        checked += int(np.any(f != 0))
    assert checked > 30


def _m(mid, ts, rt, dt, rad_win, gold20=None, dur=1800, series=None, accs=None):
    ra = accs[0] if accs else [rt * 10 + i for i in range(5)]
    da = accs[1] if accs else [dt * 10 + i for i in range(5)]
    return {
        "match_id": mid, "start_time": ts, "duration": dur, "radiant_win": rad_win, "dataset": "pro", "patch_id": 60,
        "series_id": series, "radiant_team_id": rt, "dire_team_id": dt, "rad_account_ids": ra, "dire_account_ids": da,
        "rad_heroes": [1, 2, 3, 4, 5], "dire_heroes": [6, 7, 8, 9, 10],
        "rad_hero_by_account": dict(zip(ra, [1, 2, 3, 4, 5])), "dire_hero_by_account": dict(zip(da, [6, 7, 8, 9, 10])),
        "detail": None if gold20 is None else {"parsed": 1, "gold_adv_20": gold20, "gold_adv_end": gold20 * 2},
        "player_stats": [],
    }


def test_detail_waits_for_parse_latency():
    st = HornState({"team_margin": "gold20", "detail_lag_hours": 6})
    t0 = 1_780_000_000
    first = _m(1, t0, 100, 200, True, gold20=12000)
    st.features(first, t0, 60)
    st.update(first)
    soon = _m(2, t0 + 3600, 100, 200, True)
    assert st.features(soon, soon["start_time"], 60)[0] == 0.0           # o parse ainda não chegou
    later = _m(3, t0 + 8 * 3600, 100, 200, True)
    assert st.features(later, later["start_time"], 60)[0] > 0.0          # 1800 s de jogo + 6 h depois
    st0 = HornState({"team_margin": "gold20", "detail_lag_hours": 0})
    st0.features(first, t0, 60)
    st0.update(first)
    assert st0.features(soon, soon["start_time"], 60)[0] > 0.0


def test_margin_rating_separates_stomps_from_close_wins():
    t0 = 1_780_000_000

    def run(source):
        st = HornState({"team_margin": source})
        k = 0
        for i in range(30):
            for winner, loser, g in ((100, 300, 15000.0), (200, 400, 300.0)):
                k += 1
                m = _m(k, t0 + k * 7200, winner, loser, True, gold20=g)
                st.features(m, m["start_time"], 60)
                st.update(m)
        probe = _m(999, t0 + 10 ** 6, 100, 200, True)
        return st.features(probe, probe["start_time"], 60)[0]

    assert abs(run("win")) < 1e-9          # mesmo histórico de vitórias: Elo de vitórias empata
    assert run("gold20") > 0.1             # quem atropela fica acima de quem vence apertado
    assert margin_score({"radiant_win": True, "detail": None}, "gold20") == 1.0   # sem parse: cai na vitória


def test_previous_map_margin_has_no_latency():
    st = HornState({"series_ctx": True, "detail_lag_hours": 24})
    t0 = 1_780_000_000
    g1 = _m(1, t0, 100, 200, True, gold20=5000, series=77, dur=1500)
    st.features(g1, t0, 60)
    st.update(g1)
    g2 = _m(2, t0 + 2400, 200, 100, False, series=77)       # lados trocados no mapa 2
    margin, stomp, repeat = st.features(g2, g2["start_time"], 60)
    assert margin == pytest.approx(-1.0)                      # +10.000 do time 100, agora no Dire
    assert stomp == -1.0                                      # o time 100 (Dire agora) atropelou em 25 min
    assert repeat == 0.0                                      # Radiant de agora repetiu os heróis 6-10? não


# ------------------------------------------------------------------ posições

def test_derive_positions_heuristic():
    players = [
        {"gold_per_min": 700, "lane_role": 1}, {"gold_per_min": 650, "lane_role": 2},
        {"gold_per_min": 500, "lane_role": 3}, {"gold_per_min": 320, "lane_role": 3},
        {"gold_per_min": 280, "lane_role": 1},
    ]
    assert derive_positions(players) == [0, 1, 2, 3, 4]
    # dois núcleos na safe lane: o de maior GPM é o 1; o outro fica com a primeira vaga livre de núcleo
    players2 = [dict(p) for p in players]
    players2[2]["lane_role"] = 1
    assert derive_positions(players2) == [0, 1, 2, 3, 4]
    players2[4]["is_roaming"] = True
    players2[4]["lane_role"] = 1
    assert sorted(derive_positions(players2)[3:]) == [3, 4]
    assert derive_positions(players[:4]) is None
    assert derive_positions([dict(p, gold_per_min=None) for p in players]) is None


def test_infer_positions_from_history():
    st = HornState({"positions": True})
    accs, heroes = [1, 2, 3, 4, 5], [10, 20, 30, 40, 50]
    for i, a in enumerate(accs):
        st.player_pos[a] = np.eye(5)[(i + 2) % 5] * 40
    perm = st.infer_positions(accs, heroes)
    assert list(perm) == [(i + 2) % 5 for i in range(5)]


def test_patch_letters_are_read_as_utc(tmp_path):
    from src.features.horn_features import load_patch_letters

    (tmp_path / "patch_letters.json").write_text(json.dumps([
        {"name": "7.40c", "date": "2026-02-01T00:00:00Z"}, {"name": "7.40b", "date": "2026-01-15"}, {"name": "ruim"},
    ]), encoding="utf-8")
    assert load_patch_letters(str(tmp_path)) == [1768435200.0, 1769904000.0]
    assert load_patch_letters(str(tmp_path / "nada")) == []


def test_roster_together_and_standins():
    st = HornState({"roster": True})
    t0 = 1_780_000_000
    for k in range(12):
        m = _m(k, t0 + k * 7200, 100, 200 + k, True)
        st.features(m, m["start_time"], 60)
        st.update(m)
    same = _m(50, t0 + 10 ** 6, 100, 999, True)
    f = st.features(same, same["start_time"], 60)
    assert f[0] == pytest.approx(np.log1p(12))
    stand = _m(51, t0 + 10 ** 6, 100, 998, True, accs=([1000, 1001, 1002, 1003, 77777], [9980, 9981, 9982, 9983, 9984]))
    stand["rad_account_ids"] = [1000, 1001, 1002, 1003, 77777]
    f2 = st.features(stand, stand["start_time"], 60)
    assert f2[0] == pytest.approx(np.log1p(12))       # o grupo de 4 continua
    assert f2[1] == 1.0                               # um stand-in no time 100


# ------------------------------------------------------------------ duas etapas

def test_offset_logit_matches_sklearn_and_uses_offset():
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 3))
    off = rng.normal(size=3000)
    y = (rng.random(3000) < 1 / (1 + np.exp(-(0.3 + X @ [0.8, -0.5, 0.0])))).astype(float)
    ours = OffsetLogit(C=1.0).fit(X, y)
    sk = LogisticRegression(C=1.0, max_iter=2000).fit(StandardScaler().fit_transform(X), y)
    assert np.allclose(ours.coef_, sk.coef_[0], atol=1e-3)
    y2 = (rng.random(3000) < 1 / (1 + np.exp(-(off + X[:, 0])))).astype(float)
    m = OffsetLogit(C=100.0, standardize=False).fit(X, y2, offset=off)
    assert m.coef_[0] == pytest.approx(1.0, abs=0.15) and abs(m.coef_[1]) < 0.15


def test_two_stage_model_fits_and_scales():
    rng = np.random.default_rng(1)
    n = 4000
    X = rng.normal(size=(n, 4))
    H = np.zeros((n, 6))
    tiers = rng.choice(["premium", "professional", "amateur"], n)
    z = 1.0 * X[:, 0] + 0.5 * X[:, 2] * np.where(tiers == "premium", 0.0, 1.0)
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(float)
    tr, te = slice(0, 3000), slice(3000, n)
    from src.model.walk_forward import log_loss

    m = TwoStageModel([0, 1], [2, 3], scale_by="tier").fit(X[tr], H[tr], y[tr], tiers=tiers[tr])
    p = m.predict_proba(X[te], H[te], tiers=tiers[te])
    assert log_loss(y[te], p) < log_loss(y[te], np.full(n - 3000, y[tr].mean()))
    w = m.draft_weights()
    assert w.shape == (3,) and w[0] < w[1]          # no premium o draft pesa menos
    m2 = TwoStageModel([0, 1], [2, 3], crossfit=0).fit(X[tr], None, y[tr])
    assert m2.predict_proba(X[te]).shape == (n - 3000,)


# ------------------------------------------------------------------ ingestão detalhada

class FakeExplorer:
    def __init__(self, fail_arrays=False):
        self.fail_arrays = fail_arrays
        self.queries = []

    def get(self, endpoint, params=None):
        sql = (params or {}).get("sql", "")
        self.queries.append(sql)
        if self.fail_arrays and "[11]" in sql:
            return {"err": "operator does not exist"}
        if "player_matches pm" in sql:
            return {"rows": [{"match_id": 1, "player_slot": s, "account_id": 500 + s, "hero_id": 1 + s % 120,
                              "gold_per_min": 400, "kills": 3, "deaths": 2, "assists": 5, "lane_role": 1,
                              "is_roaming": False, "gold_10": None if self.fail_arrays else 3000}
                             for s in (0, 1, 2, 3, 4, 128, 129, 130, 131, 132)]}
        return {"rows": [{"match_id": 1, "radiant_score": 30, "dire_score": 20, "cluster": 131, "parse_version": 21,
                          "gold_adv_10": None if self.fail_arrays else 1200}]}


def test_detail_queries_follow_schema():
    schema = {("matches", c) for c in ("radiant_score", "dire_score", "radiant_gold_adv", "cluster", "version")}
    schema |= {("player_matches", c) for c in ("account_id", "hero_id", "kills", "lane_role")}
    qm, qp = detail_ingest.build_queries(0, 10, ("premium",), 600, schema)
    assert "radiant_gold_adv[11] AS gold_adv_10" in qm and "radiant_xp_adv" not in qm
    assert "pm.lane_role AS lane_role" in qp and "gold_t" not in qp
    qm2, qp2 = detail_ingest.build_queries(0, 10, ("premium",), 600, None, allow_arrays=False)
    assert "[11]" not in qm2 and "[11]" not in qp2 and "pm.gold_per_min" in qp2


def test_fetch_window_retries_without_arrays():
    client = FakeExplorer(fail_arrays=True)
    m, p, no_arrays = detail_ingest.fetch_window(client, 0, 10, ("premium",), 600, None)
    assert no_arrays and len(m) == 1 and len(p) == 10
    rows = detail_ingest.to_detail_rows(m)
    assert rows[0]["parsed"] == 1 and rows[0]["gold_adv_10"] is None
    prow = detail_ingest.to_player_rows(p)
    assert prow[0]["is_roaming"] == 0 and prow[0]["account_id"] == 500


def test_ingest_and_load_with_details(tmp_path, monkeypatch):
    from src.config import Config
    from src.db import repo
    from src.db.schema import init_db
    from src.features.pro_dataset import load_pro_matches

    db = str(tmp_path / "q.sqlite")
    monkeypatch.setattr(Config, "SQLITE_PATH", db)
    init_db()
    payload = {
        "match_id": 1, "start_time": 1_780_000_000, "duration": 2000, "radiant_win": True, "leagueid": 1,
        "game_mode": 2, "lobby_type": 1, "radiant_team_id": 10, "dire_team_id": 20, "series_id": 5, "series_type": 1,
        "league": {"tier": "professional"},
        "picks_bans": [{"is_pick": True, "hero_id": h, "team": 0 if h <= 5 else 1, "order": h} for h in range(1, 11)],
        "players": [{"account_id": 500 + s, "hero_id": i + 1, "player_slot": s, "leaver_status": 0}
                    for i, s in enumerate((0, 1, 2, 3, 4, 128, 129, 130, 131, 132))],
    }
    assert repo.save_full_match(payload, "pro")
    stats = detail_ingest.ingest_details(1_779_999_000, 1_780_100_000, window_days=10, client=FakeExplorer(),
                                         schema_path=str(tmp_path / "nao_existe.json"), sleep_s=0)
    assert stats["matches"] == 1 and stats["players"] == 10 and stats["parsed"] == 1
    plain = load_pro_matches(db)
    assert "detail" not in plain[0]
    rich = load_pro_matches(db, with_details=True)
    assert rich[0]["detail"]["gold_adv_10"] == 1200 and rich[0]["detail"]["cluster"] == 131
    assert len(rich[0]["player_stats"]) == 10
    assert sum(p["is_radiant"] for p in rich[0]["player_stats"]) == 5


# ------------------------------------------------------------------ Q0

class FakeOpenDota:
    def __init__(self, now):
        self.now = now

    def get(self, endpoint, params=None):
        if endpoint == "/proMatches":
            return [{"match_id": i, "start_time": self.now - h * 3600 - 2000, "duration": 2000}
                    for i, h in enumerate((0.5, 0.8, 2, 2.5, 4, 5, 8, 10, 20, 30, 60), start=1)]
        if endpoint.startswith("/matches/"):
            i = int(endpoint.rsplit("/", 1)[1])
            return {"match_id": i, "version": 21 if i >= 4 else None}
        if endpoint == "/schema":
            return [{"table_name": "matches", "column_name": "radiant_gold_adv", "data_type": "ARRAY"},
                    {"table_name": "heroes", "column_name": "id", "data_type": "integer"}]
        if endpoint.startswith("/constants/"):
            return {"111": 1, "131": 3}
        return None


def test_parse_lag_sample_and_summary():
    now = 1_800_000_000
    sample = check_q0_data.parse_lag_sample(FakeOpenDota(now), sample=50, now=now)
    assert len(sample) == 10                      # a de 60 h fica fora (> 48 h)
    s = check_q0_data.lag_summary(sample)
    assert s["p50_h_upper"] == 3 and s["p90_h_upper"] == 6 and s["detail_lag_hours_suggested"] == 6


def test_check_q0_main_writes_reports(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    r = check_q0_data.main(["--skip-coverage", "--skip-volume", "--skip-lag", "--report-dir", str(tmp_path / "q"),
                            "--db", str(tmp_path / "nada.sqlite")], client=FakeOpenDota(1_800_000_000))
    assert r["schema_columns"] == {"matches": 1}
    assert os.path.exists(tmp_path / "q" / "q0_schema.json")
    assert json.load(open(tmp_path / "data" / "constants" / "cluster.json")) == {"111": 1, "131": 3}
    assert detail_ingest.load_schema(str(tmp_path / "q" / "q0_schema.json")) == {("matches", "radiant_gold_adv")}


# ------------------------------------------------------------------ runner da fase Q

def test_registry_respects_variant_limit_and_resolves():
    assert all(len(e["variants"]) <= 6 for e in qx.Q_EXPERIMENTS.values())
    name, spec = qx.resolve_q_variant("Q3:roster")
    assert spec["builder"]["horn_options"] == {"roster": True} and spec["model"]["features"] == "all"
    _, combo = qx.resolve_q_variant({"name": "c", "builder": {"horn_options": {"team_margin": "gold20"}},
                                     "model": {"features": "all"}})
    assert combo["builder"]["horn_options"]["team_margin"] == "gold20"
    with pytest.raises(KeyError):
        qx.resolve_q_variant("Q9:x")


def test_prepare_variant_skips_without_data_or_files(tmp_path):
    spec = qx.Q_EXPERIMENTS["Q2"]["variants"]["gold20"]
    assert "sem estatísticas" in qx.prepare_variant(spec, 6, 0.0)["skip_reason"]
    ok = qx.prepare_variant(spec, 4, 0.9)
    assert "skip_reason" not in ok and ok["builder"]["horn_options"]["detail_lag_hours"] == 4.0
    assert "skip_reason" not in qx.prepare_variant(qx.Q_EXPERIMENTS["Q2"]["variants"]["win"], 6, 0.9)
    reg = qx.prepare_variant(qx.Q_EXPERIMENTS["Q6"]["variants"]["region"], 6, 0.9, constants_dir=str(tmp_path))
    assert "cluster.json" in reg["skip_reason"]


def test_q_cut_masks(scene):
    cuts = qx.q_cut_masks(scene, top_n=10)
    assert set(cuts) == {"tier1_x_tier1", "standin", "parsed"}
    assert 0 < cuts["tier1_x_tier1"].mean() < 0.5
    assert 0 < cuts["standin"].mean() < 0.5
    assert 0.8 < cuts["parsed"].mean() < 1.0


def test_run_q_experiment_smoke(scene):
    res = qx.run_q_experiment("Q2", scene, detail_lag_hours=6, only=["win", "gold20"], n_boot=100, min_train=300,
                              dev_end=10 ** 10)
    assert set(res["variants"]) == {"win", "gold20"} and res["detail_lag_hours"] == 6.0
    assert "tier1_x_tier1" in res["variants"]["gold20"]["vs_baseline"]["by_cut"]
    bare = [{k: v for k, v in m.items() if k not in ("detail", "player_stats")} for m in scene]
    res2 = qx.run_q_experiment("Q8", bare, only=["two_stage"], n_boot=100, min_train=300, dev_end=10 ** 10)
    assert "two_stage" in res2["variants"]
    res3 = qx.run_q_experiment("Q2", bare, only=["gold20"], n_boot=100, min_train=300, dev_end=10 ** 10)
    assert "gold20" in res3["skipped"]


def test_q_final_refuses_incomplete_window_and_locks(scene, tmp_path):
    ts = sorted(m["start_time"] for m in scene)
    dev_end = ts[int(len(ts) * 0.8)]
    lock = str(tmp_path / "LOCK.json")
    cfg = {"baseline": "baseline", "candidate": "Q2:win"}
    with pytest.raises(RuntimeError, match="Espere a janela fechar"):
        qx.run_q_final(cfg, scene, 6, lock_path=lock, dev_end=dev_end, final_end=ts[-1] + 30 * 86400,
                       min_train=300, n_boot=100)
    res = qx.run_q_final(cfg, scene, 6, lock_path=lock, dev_end=dev_end, final_end=ts[-1] + 1, min_train=300,
                         n_boot=100)
    assert res["target"]["target"] == -0.005 and os.path.exists(lock)
    with pytest.raises(RuntimeError, match="já rodou"):
        qx.run_q_final(cfg, scene, 6, lock_path=lock, dev_end=dev_end, final_end=ts[-1] + 1, min_train=300)
    path = qx.save_q_result(res, str(tmp_path), suffix="final")
    summary = open(qx.write_q_summary(str(tmp_path)), encoding="utf-8").read()
    assert os.path.exists(path) and "Meta do teste final" in summary
