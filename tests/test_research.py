"""Testes da pesquisa E1–E9 (T10–T20) com dados sintéticos e mocks — sem rede e sem o banco real."""

import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.evaluation.synthetic import generate_pro_scene  # noqa: E402
from src.features.hero_pairs import HeroPairStats  # noqa: E402
from src.features.pro_features import (  # noqa: E402
    BASE_DENSE_FEATURES, HERO_PAIR_FEATURES, PREDRAFT_FEATURE_IDX, ProFeatureBuilder,
)
from src.features.ratings import GlickoTracker  # noqa: E402
from src.model.market_residual import DEFAULT_BLEND_PATH, confidence_from_rd, fit_market_blend, save_blend  # noqa: E402
from src.model.pro_model import sample_weights  # noqa: E402
from src.model.walk_forward import (  # noqa: E402
    eval_mask_from_pairs, monthly_folds, oos_predictions, oos_predictions_multi,
)
from src.research import clv, diagnostics, draft_reaction, roster_patch, series_coherence  # noqa: E402
from src.research.match_context import (  # noqa: E402
    CONTEXT_COLUMNS, RosterTracker, attach_context, build_match_context, standin_indicator,
)
from src.research.preregistration import (  # noqa: E402
    HOLDOUT_START_TS, PRIMARY_HYPOTHESES, apply_holm, candidate_ids, confirmation_verdict,
    split_exploration_holdout,
)
from src.research.stats import (  # noqa: E402
    bootstrap_p_value, cluster_bootstrap, holm_adjust, logit, required_sample_size, sigmoid,
)

DAY = 86400


@pytest.fixture(scope="module")
def scene():
    return generate_pro_scene(n_days=150, matches_per_day=10, seed=3)


def _load_backtest():
    import importlib.util
    path = os.path.join(os.path.dirname(__file__), "..", "scripts", "backtest_polymarket_history.py")
    spec = importlib.util.spec_from_file_location("backtest_polymarket_history_r", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ============================================================== T10 — estatística

def test_holm_textbook_case():
    adj = holm_adjust([0.01, 0.04, 0.03, 0.005])
    assert adj == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_holm_ignores_nan():
    adj = holm_adjust([0.01, float("nan"), 0.02])
    assert np.isnan(adj[1])
    assert adj[0] == pytest.approx(0.02) and adj[2] == pytest.approx(0.02)


def test_bootstrap_p_value_directions():
    boot = np.random.default_rng(0).normal(1.0, 0.3, 4000)
    assert bootstrap_p_value(boot, "greater") < 0.01
    assert bootstrap_p_value(boot, "less") > 0.99
    assert bootstrap_p_value(boot, "two-sided") < 0.02


def test_cluster_bootstrap_resamples_whole_groups():
    vals = np.array([0.0] * 5 + [1.0] * 5)
    groups = ["a"] * 5 + ["b"] * 5
    boot = cluster_bootstrap(lambda idx: vals[idx].mean(), len(vals), groups, n_boot=300, seed=1)
    assert set(np.round(boot, 6)) <= {0.0, 0.5, 1.0}


def test_required_sample_size_formula():
    assert required_sample_size(0.19, 0.005) == int(np.ceil(((1.645 + 0.84) * 0.19 / 0.005) ** 2))
    with pytest.raises(ValueError):
        required_sample_size(1.0, 0.0)


def test_split_and_holm_registry():
    df = pd.DataFrame({"start_time": [HOLDOUT_START_TS - 10, HOLDOUT_START_TS, HOLDOUT_START_TS + 5]})
    explore, confirm = split_exploration_holdout(df)
    assert len(explore) == 1 and len(confirm) == 2
    assert {h.hid for h in PRIMARY_HYPOTHESES} == {"H1", "H1b", "H3", "H4", "H6", "H7", "H8"}

    res = apply_holm({"H1": {"p_value": 0.001, "estimate": -0.01}, "H3": {"p_value": 0.5},
                      "H4": {"p_value": None}})
    assert res["H1"]["survives"] and res["H1"]["status"] == "candidata"
    assert not res["H3"]["survives"]
    assert res["H4"]["status"] == "sem dados"
    assert candidate_ids(res) == ["H1"]
    verdict = confirmation_verdict(res, {"H1": {"p_value": 0.01, "estimate": -0.02}})
    assert verdict["H1"]["confirmed"] is True
    verdict = confirmation_verdict(res, {"H1": {"p_value": 0.01, "estimate": +0.02}})
    assert verdict["H1"]["confirmed"] is False


# ============================================================== T11 — coleta do backtest

def _market(mid, g, prices, question=None, outcomes='["Team A", "Team B"]'):
    return {"id": mid, "question": question or f"Game {g} Winner", "slug": f"dota2-a-b-game{g}" if g else "dota2-a-b",
            "outcomes": outcomes, "clobTokenIds": f'["tok{mid}a", "tok{mid}b"]',
            "outcomePrices": json.dumps([str(p) for p in prices]), "closed": True, "volumeNum": 1234.5}


def test_backtest_horizons_merge_and_helpers():
    bt = _load_backtest()
    assert bt.merge_histories([{"t": 2, "p": 0.1}, {"t": 1, "p": 0.2}], [{"t": 2, "p": 0.3}]) == \
        [{"t": 1, "p": 0.2}, {"t": 2, "p": 0.3}]
    hist = [{"t": 0, "p": 0.02}, {"t": 100, "p": 0.5}, {"t": 200, "p": 0.98}]
    assert bt.decided_at(hist) == 0 and bt.decided_at(hist, after_ts=50) == 200
    assert bt.parse_best_of("A vs B (BO3) - PGL") == 3 and bt.parse_best_of("A vs B", 5) == 5
    assert bt.estimate_horn(10_000, 2_000) == 8_000 and bt.estimate_horn(None, 10) is None

    start = bt.parse_iso("2026-01-01T12:00:00Z")
    events = [{"id": "e1", "title": "Team A vs Team B (BO3)", "startTime": "2026-01-01T12:00:00Z",
               "markets": [_market("m1", 1, [1, 0])]}]
    hist_m1 = [
        {"t": start - 30 * 3600, "p": 0.40}, {"t": start - 7 * 3600, "p": 0.45},
        {"t": start - 2 * 3600, "p": 0.50}, {"t": start - 300, "p": 0.55},
        {"t": start + 600, "p": 0.57}, {"t": start + 3000, "p": 0.995},
    ]
    cache = {}
    rows = bt.build_market_rows(events, lambda tok, s, e: hist_m1 if tok == "tokm1a" else [], history_cache=cache)
    r = rows.iloc[0]
    assert (r.p_open, r.p_h24, r.p_h6, r.p_h1, r.p_m10, r.p_t0) == (0.40, 0.40, 0.45, 0.50, 0.50, 0.55)
    assert r.best_of == 3 and r.decided_ts == start + 3000 and r.volume_usd == 1234.5
    assert "tokm1a" in cache

    # Team A jogou de Dire → preços na ótica do Radiant são 1 − p
    matches = [{"match_id": 9, "start_time": start + 100, "duration": 2000, "radiant_team_id": 8,
                "dire_team_id": 7, "radiant_win": False}]
    joined = bt.join_with_matches(rows, matches, {7: "Team A", 8: "Team B"})
    j = joined.iloc[0]
    assert not j.a_is_radiant and j.pr_h6 == pytest.approx(0.55) and j.p_market == pytest.approx(0.45)
    assert bool(j.outcome_consistent)

    joined = bt.add_draft_prices(joined, cache, horn_margin_s=0, sensitivity_s=(0,))
    j = joined.iloc[0]
    assert j.horn_est == start + 3000 - 2000
    assert j.draft_window_s == pytest.approx(900)
    assert j.p_pre_draft == pytest.approx(0.55)          # preço em start_time − 60s
    assert j.p_horn == pytest.approx(0.57)               # último preço até o horn estimado
    assert j.pr_horn == pytest.approx(0.43)


def test_backtest_series_rows_orientation():
    bt = _load_backtest()
    start = bt.parse_iso("2026-01-01T12:00:00Z")
    series_mkt = _market("s1", None, [0, 1], question="Team B vs Team A - Match Winner (BO3)",
                         outcomes='["Team B", "Team A"]')
    events = [{"id": "e1", "title": "Team A vs Team B (BO3)", "startTime": "2026-01-01T12:00:00Z",
               "markets": [_market("m1", 1, [1, 0]), series_mkt]}]
    hist = {"tokm1a": [{"t": start - 60, "p": 0.60}], "toks1a": [{"t": start - 60, "p": 0.35}]}
    fn = lambda tok, s, e: hist.get(tok, [])  # noqa: E731
    rows = bt.build_market_rows(events, fn)
    series = bt.build_series_rows(events, fn, rows)
    assert len(series) == 1
    s = series.iloc[0]
    assert s.p_series_t0 == pytest.approx(0.65)  # série cotada para Team B → invertida para Team A
    assert s.p_map1_t0 == pytest.approx(0.60) and s.series_a_won == 1 and s.best_of == 3


# ============================================================== T12 — pré-draft / OOS / máscara

def test_predraft_features_ignore_heroes(scene):
    b = ProFeatureBuilder()
    for m in scene[:300]:
        b.update_match(m)
    m = dict(scene[300])
    x1, _ = b.transform(m)
    m2 = dict(m, rad_heroes=[11, 12, 13, 14, 15], dire_heroes=[21, 22, 23, 24, 25])
    x2, _ = b.transform(m2)
    idx = list(PREDRAFT_FEATURE_IDX)
    assert np.allclose(x1[idx], x2[idx])
    assert not np.allclose(x1, x2)


def test_oos_multi_matches_single(scene):
    multi = oos_predictions_multi(scene, models=("pro_lr_full", "pro_lr_predraft"), min_train=300)
    single = oos_predictions(scene, model="pro_lr_full", min_train=300)
    assert np.allclose(multi["pro_lr_full"], single, equal_nan=True)
    ok = np.isfinite(multi["pro_lr_predraft"])
    assert ok.sum() > 100 and np.all((multi["pro_lr_predraft"][ok] > 0) & (multi["pro_lr_predraft"][ok] < 1))
    with pytest.raises(ValueError):
        oos_predictions_multi(scene[:400], models=("nao_existe",), min_train=300)


def test_eval_mask_and_premium_weight(scene, tmp_path):
    folds_all = monthly_folds(scene, min_train=300)
    mask = np.array([m["league_tier"] == "premium" for m in scene])
    folds_masked = monthly_folds(scene, min_train=300, eval_mask=mask, min_test=1)
    assert sum(len(f["test_idx"]) for f in folds_masked) < sum(len(f["test_idx"]) for f in folds_all)
    assert all(mask[f["test_idx"]].all() for f in folds_masked)

    csv = tmp_path / "pairs.csv"
    pd.DataFrame({"match_id": [scene[10]["match_id"]]}).to_csv(csv, index=False)
    m2 = eval_mask_from_pairs(scene, str(csv))
    teams = {scene[10]["radiant_team_id"], scene[10]["dire_team_id"]}
    assert m2[10] and all((s["radiant_team_id"] in teams and s["dire_team_id"] in teams) for s, k in zip(scene, m2) if k)
    assert eval_mask_from_pairs(scene) is None

    w1, w2 = sample_weights(scene), sample_weights(scene, premium_weight=2.0)
    assert np.allclose(w2[mask], 2 * w1[mask]) and np.allclose(w2[~mask], w1[~mask])


# ============================================================== T13 — CLV / horizontes

def _clv_frame(model_informative: bool, n_events: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 1.0, n_events)
    y = (rng.random(n_events) < sigmoid(z)).astype(float)
    p_model = sigmoid(z + rng.normal(0, 0.3, n_events)) if model_informative else sigmoid(rng.normal(0, 1.0, n_events))
    return pd.DataFrame({
        "event_id": np.arange(n_events), "game_number": 1, "y": y,
        "pr_h6": sigmoid(z + rng.normal(0, 0.8, n_events)),   # preço cedo ruidoso
        "pr_t0": sigmoid(z + rng.normal(0, 0.15, n_events)),  # fechamento eficiente
        "p_model_predraft": p_model,
    })


def test_clv_positive_when_model_knows_more():
    df = _clv_frame(True)
    h1 = clv.h1_statistic(df, n_boot=300)
    assert h1["estimate"] < 0 and h1["p_value"] < 0.05
    h1b = clv.h1b_statistic(df, n_boot=300, n_perm=200)
    assert h1b["n"] > 20 and h1b["estimate"] > 0 and h1b["p_value"] < 0.05


def test_clv_not_significant_for_noise_model():
    df = _clv_frame(False, seed=1)
    h1b = clv.h1b_statistic(df, n_boot=300, n_perm=200)
    # O CLV bruto é positivo mesmo com modelo aleatório (o preço cedo reverte à média)...
    assert h1b["raw_clv"]["estimate"] > 0 and h1b["placebo_mean_clv"] > 0
    # ...mas não supera o placebo: é isso que o H1b testa.
    assert h1b["p_value"] > 0.05
    tab = clv.horizon_table(df, horizons=("h6", "t0"), n_boot=200)
    assert tab["horizons"]["t0"]["estimate"] > 0  # ruído perde do fechamento


def test_clv_entries_respect_side_guard():
    df = pd.DataFrame({"event_id": [1], "game_number": [1], "y": [1.0], "pr_h6": [0.30], "pr_t0": [0.35],
                       "p_model_predraft": [0.45]})
    # edge de 15 pp no Radiant, mas o modelo não o favorece (0,45 < 0,5) → sem entrada
    assert clv.clv_entries(df).empty
    assert len(clv.clv_entries(df, require_model_favors=False)) == 1


# ============================================================== T14 — contexto / roster / patch

def _team_match(mid, ts, ra, da, rad_win=True, patch=58, rt=1, dt=2):
    return {"match_id": mid, "start_time": ts, "radiant_win": rad_win, "dataset": "pro", "league_tier": "premium",
            "radiant_team_id": rt, "dire_team_id": dt, "rad_account_ids": ra, "dire_account_ids": da,
            "rad_heroes": [1, 2, 3, 4, 5], "dire_heroes": [6, 7, 8, 9, 10], "patch_id": patch}


def test_roster_tracker_detects_standin_and_core_change():
    rt = RosterTracker(core_window=10, core_min_games=2, min_history=3)
    core = [101, 102, 103, 104, 105]
    for i in range(4):
        rt.update(1, core, i * DAY)
    assert rt.state(1, core, 5 * DAY)["non_core"] == 0
    assert rt.state(1, [101, 102, 103, 104, 999], 5 * DAY)["non_core"] == 1
    new = [101, 102, 103, 104, 106]
    for i in range(4, 7):
        rt.update(1, new, i * DAY)
    st = rt.state(1, new, 7 * DAY)
    assert st["non_core"] == 0 and st["days_since_core_change"] <= 2.0


def test_match_context_columns_patch_days_and_no_accounts():
    ra, da = [11, 12, 13, 14, 15], [21, 22, 23, 24, 25]
    ms = [_team_match(i, i * DAY, ra, da, patch=58 if i < 5 else 59) for i in range(8)]
    ms.append(_team_match(8, 8 * DAY, [11, 12, 13, 14, 99], da, patch=59))
    ctx = build_match_context(ms)
    assert list(ctx.columns) == list(CONTEXT_COLUMNS)
    assert not any("account" in c for c in ctx.columns)
    assert ctx.loc[ctx.match_id == 5, "days_since_patch_start"].iloc[0] == 0
    assert ctx.loc[ctx.match_id == 7, "days_since_patch_start"].iloc[0] == pytest.approx(2.0)
    last = ctx[ctx.match_id == 8].iloc[0]
    assert last.rad_non_core == 1 and last.dire_non_core == 0
    assert ctx.max_rd.iloc[0] == pytest.approx(350.0) and ctx.max_rd.iloc[-1] < 350
    pairs = pd.DataFrame({"match_id": [8], "y": [1.0], "start_time": [1]})
    att = attach_context(pairs, ctx)
    assert att["rad_non_core"].iloc[0] == 1 and "start_time" in att.columns
    assert standin_indicator(att)[0] == -1.0


def test_glicko_patch_bump():
    base = dict(_team_match(1, 0, [1, 2, 3, 4, 5], [6, 7, 8, 9, 10], patch=58))
    g0, g1 = GlickoTracker(), GlickoTracker(patch_rd_bump=100)
    for g in (g0, g1):
        for i in range(10):
            g.update_match(dict(base, match_id=i, start_time=i * DAY))
    s_same0 = g0.side_states(1, 2, current_ts=10 * DAY, patch_id=58)["radiant_team"][1]
    s_same1 = g1.side_states(1, 2, current_ts=10 * DAY, patch_id=58)["radiant_team"][1]
    s_new0 = g0.side_states(1, 2, current_ts=10 * DAY, patch_id=59)["radiant_team"][1]
    s_new1 = g1.side_states(1, 2, current_ts=10 * DAY, patch_id=59)["radiant_team"][1]
    assert s_same0 == pytest.approx(s_same1) and s_new0 == pytest.approx(s_same0)
    assert s_new1 > s_same1
    restored = GlickoTracker.from_dict(json.loads(json.dumps(g1.to_dict())))
    assert restored.patch_rd_bump == 100 and restored.team_patch == {1: 58, 2: 58}
    legacy = g0.to_dict()
    legacy["params"].pop("patch_rd_bump")
    legacy.pop("team_patch")
    assert GlickoTracker.from_dict(legacy).patch_rd_bump == 0.0


def test_h3_detects_underpriced_standin_penalty():
    rng = np.random.default_rng(2)
    n = 800
    z = rng.normal(0, 0.8, n)
    stand_rad = rng.random(n) < 0.3
    penalty = np.where(stand_rad, -0.8, 0.0)
    y = (rng.random(n) < sigmoid(z + penalty)).astype(float)
    df = pd.DataFrame({"event_id": np.arange(n), "y": y, "p_market": sigmoid(z),  # mercado ignora o stand-in
                       "rad_non_core": stand_rad.astype(float), "dire_non_core": 0.0,
                       "p_model": sigmoid(z)})
    res = roster_patch.h3_standin_test(df, n_boot=300)
    assert res["n"] == stand_rad.sum() and res["estimate"] < -0.05 and res["p_value"] < 0.05


def test_h8_patch_window_runs_and_handles_missing():
    rng = np.random.default_rng(3)
    n = 400
    z = rng.normal(0, 1, n)
    y = (rng.random(n) < sigmoid(z)).astype(float)
    days = rng.uniform(0, 60, n)
    early = days <= 14
    p_market = sigmoid(z + np.where(early, rng.normal(0, 1.0, n), 0.0))  # mercado erra no começo do patch
    df = pd.DataFrame({"event_id": np.arange(n), "y": y, "p_market": p_market, "p_model": sigmoid(z * 0.9),
                       "days_since_patch_start": days})
    res = roster_patch.h8_patch_window_test(df, n_boot=300)
    assert res["estimate"] < 0 and res["n_early"] == early.sum()
    assert roster_patch.h8_patch_window_test(df.drop(columns=["days_since_patch_start"]))["estimate"] is None


# ============================================================== T16 — blend estendido

def test_blend_extended_term_informative_vs_noise():
    rng = np.random.default_rng(4)
    n = 1500
    zm = rng.normal(0, 1, n)
    x = rng.normal(0, 1, n)
    noise = rng.normal(0, 1, n)
    y = (rng.random(n) < sigmoid(zm + 0.8 * x)).astype(float)
    groups = np.repeat(np.arange(n // 2), 2)
    res = fit_market_blend(sigmoid(zm), sigmoid(zm + rng.normal(0, 1, n)), y, n_boot=200,
                           extra={"x": x, "noise": noise}, groups=groups)
    assert res["bootstrap"] == "cluster"
    assert res["extra_coefs"]["x"]["ci95"][0] > 0
    lo, hi = res["extra_coefs"]["noise"]["ci95"]
    assert lo < 0 < hi
    assert res["use_for_trading"] is False
    with pytest.raises(ValueError):
        save_blend(res, DEFAULT_BLEND_PATH)
    assert confidence_from_rd([350, 45, 500]).tolist() == pytest.approx([0.0, 1 - 45 / 350, 0.0])


# ============================================================== T17 — reação ao draft

def _draft_frame(market_prices_draft: bool, n: int = 1500, seed: int = 6) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    z_pre = rng.normal(0, 0.8, n)
    d_true = rng.normal(0, 0.6, n)
    y = (rng.random(n) < sigmoid(z_pre + d_true)).astype(float)
    horn = z_pre + (d_true if market_prices_draft else 0.0) + rng.normal(0, 0.1, n)
    return pd.DataFrame({
        "event_id": np.arange(n), "y": y, "draft_window_s": 600.0,
        "pr_pre_draft": sigmoid(z_pre + rng.normal(0, 0.1, n)), "pr_horn": sigmoid(horn),
        "p_model_predraft": sigmoid(z_pre), "p_model": sigmoid(z_pre + d_true + rng.normal(0, 0.1, n)),
    })


def test_h4_gamma_positive_when_market_ignores_draft():
    res = draft_reaction.h4_draft_test(_draft_frame(False), n_boot=200)
    assert res["estimate"] > 0.5 and res["p_value"] < 0.05
    assert res["beta_market_on_model"] == pytest.approx(0.0, abs=0.1)


def test_h4_gamma_null_when_market_prices_draft():
    res = draft_reaction.h4_draft_test(_draft_frame(True), n_boot=200)
    assert res["ci95"][0] < 0.3 and res["beta_market_on_model"] > 0.8


def test_h4_filters_bad_draft_windows():
    df = _draft_frame(False, n=200)
    df["draft_window_s"] = 5.0  # timestamps incoerentes → tudo descartado
    res = draft_reaction.h4_draft_test(df)
    assert res["n"] == 0 and res["estimate"] is None


# ============================================================== T18 — série × mapa

def test_implied_series_prob():
    assert float(series_coherence.implied_series_prob(0.6, 3)) == pytest.approx(0.648)
    assert float(series_coherence.implied_series_prob(0.6, 5)) == pytest.approx(0.68256)
    assert float(series_coherence.implied_series_prob(0.37, 1)) == pytest.approx(0.37)
    p = np.linspace(0.05, 0.95, 7)
    assert np.allclose(series_coherence.implied_series_prob(1 - p, 3), 1 - series_coherence.implied_series_prob(p, 3))
    with pytest.raises(ValueError):
        series_coherence.implied_series_prob(0.5, 2)


def test_h7_runs_on_series_frame():
    rng = np.random.default_rng(7)
    n = 300
    p1 = rng.uniform(0.2, 0.8, n)
    implied = series_coherence.implied_series_prob(p1, 3)
    y = (rng.random(n) < implied).astype(int)
    df = pd.DataFrame({"best_of": 3, "p_series_t0": sigmoid(logit(implied) + rng.normal(0, 0.4, n)),
                       "p_map1_t0": p1, "series_a_won": y})
    res = series_coherence.h7_series_test(df, n_boot=200)
    assert res["n"] == n and res["estimate"] > 0 and res["ll_implied_from_map1"] < res["ll_series_price"]
    assert series_coherence.h7_series_test(df.head(5))["estimate"] is None


# ============================================================== T19 — pares de heróis

def test_hero_pairs_antisymmetric_and_learns_synergy():
    hp = HeroPairStats(half_life_days=1000, prior=5)
    rng = np.random.default_rng(8)
    for i in range(400):
        others = list(rng.choice(np.arange(10, 60), 8, replace=False))
        with_combo = [1, 2] + others[:3]
        without = others[3:8]
        rad_first = i % 2 == 0
        rad, dire = (with_combo, without) if rad_first else (without, with_combo)
        hp.update(rad, dire, radiant_win=rad_first, ts=i * 3600)
    syn, cnt = hp.features([1, 2, 30, 31, 32], [40, 41, 42, 43, 44], ts=400 * 3600)
    syn_r, cnt_r = hp.features([40, 41, 42, 43, 44], [1, 2, 30, 31, 32], ts=400 * 3600)
    assert syn > 0.1 and syn == pytest.approx(-syn_r) and cnt == pytest.approx(-cnt_r)
    restored = HeroPairStats.from_dict(json.loads(json.dumps(hp.to_dict())))
    assert restored.features([1, 2, 30, 31, 32], [40, 41, 42, 43, 44], ts=400 * 3600)[0] == pytest.approx(syn, rel=1e-3)


def test_builder_with_hero_pairs_is_optional(scene, tmp_path):
    off = ProFeatureBuilder()
    on = ProFeatureBuilder(use_hero_pairs=True)
    assert off.dense_feature_names == BASE_DENSE_FEATURES
    assert on.dense_feature_names == BASE_DENSE_FEATURES + HERO_PAIR_FEATURES
    Xoff, _ = off.compute_expanding(scene[:500])
    Xon, _ = on.compute_expanding(scene[:500])
    assert np.allclose(Xon[:, :len(BASE_DENSE_FEATURES)], Xoff)
    assert np.abs(Xon[200:, len(BASE_DENSE_FEATURES):]).sum() > 0
    path = tmp_path / "state.json"
    on.save(str(path))
    loaded = ProFeatureBuilder.load(str(path))
    assert loaded.use_hero_pairs and len(loaded.hero_pairs.synergy) == len(on.hero_pairs.synergy)
    assert ProFeatureBuilder.from_dict(off.to_dict()).use_hero_pairs is False


# ============================================================== T20 — diagnósticos e orquestrador

def test_research_orchestrator_end_to_end_synthetic(tmp_path):
    import importlib.util
    path = os.path.join(os.path.dirname(__file__), "..", "scripts", "run_research.py")
    spec = importlib.util.spec_from_file_location("run_research", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    report = mod.main(["--synthetic", "--synthetic-days", "120", "--out-dir", str(tmp_path), "--n-boot", "100"])
    assert set(report["primary"]) == {"H1", "H1b", "H3", "H4", "H6", "H7", "H8"}
    for rec in report["primary"].values():
        assert "status" in rec
    assert (tmp_path / "research_synthetic.json").exists() and (tmp_path / "RESUMO_synthetic.md").exists()
    diag = report["secondary"]["diagnostics"]
    assert diag["overall"]["n"] == report["n_maps"] and "g1_reaction" in diag
    assert "Dados sintéticos" in (tmp_path / "RESUMO_synthetic.md").read_text(encoding="utf-8")


def test_confirmation_phase_requires_exploration(tmp_path):
    import importlib.util
    path = os.path.join(os.path.dirname(__file__), "..", "scripts", "run_research.py")
    spec = importlib.util.spec_from_file_location("run_research2", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    csv = tmp_path / "pairs.csv"
    pd.DataFrame({"start_time": [HOLDOUT_START_TS + 1], "p_market": [0.5], "p_model": [0.5], "y": [1.0],
                  "event_id": ["e"], "match_id": [1]}).to_csv(csv, index=False)
    with pytest.raises(SystemExit):
        mod.main(["--pairs", str(csv), "--phase", "confirmation", "--no-context", "--out-dir", str(tmp_path / "o")])
    (tmp_path / "o").mkdir(exist_ok=True)
    with open(tmp_path / "o" / "research_exploration.json", "w", encoding="utf-8") as f:
        json.dump({"primary": {"H1": {"survives": False}}}, f)
    rep = mod.main(["--pairs", str(csv), "--phase", "confirmation", "--no-context", "--out-dir", str(tmp_path / "o")])
    assert rep["candidates"] == [] and rep["verdict"] == {}


# ============================================================== premissas (scripts/research_robustness.py)

def _premise_frame(n_events=200, seed=11):
    rng = np.random.default_rng(seed)
    n = 2 * n_events
    k = np.arange(n) // 2
    z = rng.normal(0, 1, n)
    y = (rng.random(n) < sigmoid(z)).astype(float)
    teams = [f"T{i}" for i in range(12)]
    p_mkt = sigmoid(z + rng.normal(0, 0.3, n))
    return pd.DataFrame({
        "event_id": [f"e{i}" for i in k],
        "event_start": 1_760_000_000 + k * DAY // 2,
        "game_number": np.where(np.arange(n) % 2 == 0, 1, 2),
        "team_a": [teams[i % 12] for i in k],
        "team_b": [teams[(5 * i + 1) % 12] for i in k],
        "volume_usd": rng.lognormal(11, 1, n),
        "y": y, "a_won": y.astype(int),
        "p_t0": p_mkt, "pr_t0": p_mkt, "p_market": p_mkt,
        "p_model": sigmoid(z + rng.normal(0, 0.5, n)),
        "p_model_predraft": sigmoid(z + rng.normal(0, 0.6, n)),
        "pr_h6": sigmoid(z + rng.normal(0, 0.6, n)),
        "pr_pre_draft": sigmoid(z + rng.normal(0, 0.4, n)),
        "pr_horn": p_mkt,
        "draft_window_s": 600.0,
    })


def test_premise_checks_structure_and_fee_math():
    import importlib.util
    path = os.path.join(os.path.dirname(__file__), "..", "scripts", "research_robustness.py")
    spec = importlib.util.spec_from_file_location("research_robustness_t", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    df = _premise_frame()
    res = mod.premise_checks(df, float(df["event_start"].median()), n_boot=50)
    assert set(res) == {"popular_team_bias", "favorite_longshot", "since_cut_ll_by_volume_tercile",
                        "taker_fee_vs_clv_h6", "selective_rule_outcome_minus_price", "draft_beta"}
    assert res["popular_team_bias"]["all"]["n"] > 0
    for v in res["taker_fee_vs_clv_h6"].values():
        assert 0 < v["mean_taker_fee_pp"] <= 1.25  # máximo de 0,05·p·(1−p) é 1,25 pp
        assert v["clv_minus_fee_pp"] == pytest.approx(v["raw_clv_pp"] - v["mean_taker_fee_pp"], abs=0.02)
    assert set(res["since_cut_ll_by_volume_tercile"]) >= {"low", "mid", "high"}
    assert set(res["draft_beta"]) == {"before_cut", "since_cut"}


# ============================================================== E10–E13 (T24)

def test_e10_early_market_signal_vs_null():
    from src.research import early_market
    from src.research.preregistration import REGIME_START_TS

    rng = np.random.default_rng(7)
    n = 40
    t0_base = REGIME_START_TS + 5 * DAY
    pairs = []
    trades_sig = []
    trades_null = []
    for i in range(n):
        eid = f"ev_{i}"
        mid = f"m_{i}"
        t0 = t0_base + i * DAY
        open_ts = t0 - 30 * 3600
        # Modelo conhece o fechamento (pr_t0): fav = radiant quando p_mod > 0.5
        p_mod = 0.70 if i % 2 == 0 else 0.30
        pr_t0 = 0.68 if i % 2 == 0 else 0.32
        pairs.append({
            "market_id": mid, "event_id": eid, "game_number": 1,
            "start_time": t0, "event_start": t0, "open_ts": open_ts,
            "pr_t0": pr_t0, "p_model_asof_open": p_mod, "p_model_asof_h24": p_mod,
            "p_model_asof_h6": p_mod, "p_model_predraft": p_mod,
        })
        fav = "radiant" if p_mod >= 0.5 else "dire"
        other = "dire" if fav == "radiant" else "radiant"
        # Sinal: trade antes de T-6h (H10a) + trades nos dois lados em [T-6h, T-5h] (H10b)
        trades_sig.append({
            "market_id": mid, "event_id": eid, "ts": t0 - 7 * 3600,
            "side": "BUY", "outcome_side": fav, "price": 0.50, "size": 500.0, "size_usd": 250.0,
        })
        trades_sig.append({
            "market_id": mid, "event_id": eid, "ts": t0 - 6 * 3600 + 60,
            "side": "BUY", "outcome_side": fav, "price": 0.50, "size": 500.0, "size_usd": 250.0,
        })
        trades_sig.append({
            "market_id": mid, "event_id": eid, "ts": t0 - 6 * 3600 + 120,
            "side": "BUY", "outcome_side": other, "price": 0.50, "size": 500.0, "size_usd": 250.0,
        })
        # Nulo: preço de entrada igual ao fechamento (sem CLV líquido positivo)
        p_null = float(np.clip(rng.uniform(0.65, 0.72), 0.15, 0.85))
        trades_null.append({
            "market_id": mid, "event_id": eid, "ts": t0 - 6 * 3600 + 60,
            "side": "BUY", "outcome_side": fav, "price": p_null, "size": 500.0, "size_usd": 500.0 * p_null,
        })

    pdf = pd.DataFrame(pairs)
    res_sig = early_market.run_e10(pdf, pd.DataFrame(trades_sig), n_perm=50, n_boot=200)
    assert res_sig["H10a"]["passed"] is True
    assert res_sig["H10b"]["estimate"] > 0.05
    assert res_sig["H10b"]["p_value"] < 0.05

    res_null = early_market.run_e10(pdf, pd.DataFrame(trades_null), n_perm=50, n_boot=200)
    assert res_null["H10a"]["passed"] is False


def test_e11_maker_markout_and_simulation():
    from src.research import maker
    from src.research.preregistration import REGIME_START_TS

    rng = np.random.default_rng(19)
    n = 30
    t0_base = REGIME_START_TS + 5 * DAY
    maps = []
    trades = []
    histories = {}
    for i in range(n):
        eid = f"mk_e_{i}"
        mid = f"mk_m_{i}"
        t0 = t0_base + i * DAY
        horn = t0 + 600
        y = float(i % 2 == 0)
        p_horn = 0.55 if y == 1.0 else 0.45
        pm = 0.70 if y == 1.0 else 0.30
        maps.append({
            "market_id": mid, "event_id": eid, "start_time": t0, "event_start": t0,
            "horn_est": horn, "p_horn": p_horn, "y": y,
            "p_model_asof_h6": pm, "p_model_predraft": pm,
        })
        histories[mid] = [(t0 - 6 * 3600, 0.50), (t0 - 3 * 3600, 0.50), (horn, p_horn)]
        # Taker compra a 0.62 quando p_horn ~ 0.50 (maker vende caro -> markout positivo)
        trades.append({
            "market_id": mid, "event_id": eid, "ts": t0 - 3 * 3600,
            "side": "BUY", "outcome_side": "radiant", "price": 0.62, "size": 50.0, "size_usd": 31.0,
        })
        # Taker vende a 0.38 (maker compra barato -> markout positivo)
        trades.append({
            "market_id": mid, "event_id": eid, "ts": t0 - 2 * 3600,
            "side": "SELL", "outcome_side": "radiant", "price": 0.38, "size": 50.0, "size_usd": 19.0,
        })

    mdf = pd.DataFrame(maps)
    tdf = pd.DataFrame(trades)
    blend = {"a": 0.0, "b": 0.5, "c": 0.5, "fallback": False}
    res = maker.run_e11(tdf, mdf, histories, blend, n_boot=200)
    assert res["H11a"]["estimate"] > 0.05
    assert res["H11a"]["p_value"] < 0.05
    assert res["H11c"]["n"] == n
    assert res["H11c"]["estimate"] > 0.02


def test_e13_series_between_maps_convergence_vs_null():
    from src.research import series_between_maps
    from src.research.preregistration import REGIME_START_TS

    s_lo, s_hi = series_between_maps.implied_band(0.55)
    assert s_lo < s_hi
    assert series_between_maps.deviation_from_band((s_lo + s_hi) / 2, 0.55) == 0.0

    rows_conv = []
    rows_null = []
    base = REGIME_START_TS + DAY
    for i in range(12):
        eid = f"s_{i}"
        for m in range(15):
            ts = base + i * DAY + m * 60
            rows_conv.append({"event_id": eid, "ts": ts, "s_price": s_hi + (0.08 if m < 3 else 0.005), "p2": 0.55})
            rows_null.append({"event_id": eid, "ts": ts, "s_price": s_lo + 0.01, "p2": 0.55})

    res_conv = series_between_maps.run_e13(pd.DataFrame(rows_conv), n_boot=200)
    assert res_conv["H13a"]["passed"] is True
    assert res_conv["H13b"]["estimate"] > 0.5

    res_null = series_between_maps.run_e13(pd.DataFrame(rows_null), n_boot=200)
    assert res_null["H13a"]["passed"] is False


def test_run_research_e10_e13_synthetic(tmp_path):
    import importlib.util
    path = os.path.join(os.path.dirname(__file__), "..", "scripts", "run_research.py")
    spec = importlib.util.spec_from_file_location("run_research_e10", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rep = mod.main(["--family", "e10_e13", "--synthetic", "--out-dir", str(tmp_path), "--n-boot", "100"])
    assert rep["family"] == "e10_e13"
    assert set(rep["primary"]) == {"H10b", "H11a", "H11b", "H11c", "H13b"}
    assert (tmp_path / "research_e10_e13_synthetic.json").exists()
    assert (tmp_path / "RESUMO_e10_e13_synthetic.md").exists()


def test_t22_asof_no_leakage_after_entry():
    from src.evaluation.synthetic import generate_pro_scene
    from src.research.asof import compute_asof_predictions

    matches = generate_pro_scene(n_days=90, matches_per_day=8, seed=23)
    target = matches[-1]
    t0 = int(target["start_time"])
    t_entry = t0 - 6 * 3600

    # Adiciona uma partida que COMEÇA antes da entrada, mas TERMINA depois de t_entry
    mid_leak = 999_001
    leak_match = dict(target)
    leak_match["match_id"] = mid_leak
    leak_match["start_time"] = t_entry - 600
    leak_match["duration"] = 3600  # end_time = t_entry + 3000 > t_entry
    leak_match["radiant_win"] = not bool(target["radiant_win"])
    leak_match["rad_account_ids"] = [91, 92, 93, 94, 95]

    q = [{"match_id": int(target["match_id"]), "horizon": "h6", "t_entry": t_entry}]
    base_pred = compute_asof_predictions(matches, q, min_train=100)
    with_future = compute_asof_predictions(matches + [leak_match], q, min_train=100)
    key = (int(target["match_id"]), "h6")
    assert key in base_pred and key in with_future
    assert base_pred[key] == pytest.approx(with_future[key], abs=1e-12)


def test_fit_frozen_blend_pre_cutoff_reads_market_residual_keys():
    from src.research.maker import fit_frozen_blend_pre_cutoff
    from src.research.preregistration import REGIME_START_TS

    rng = np.random.default_rng(31)
    n = 150
    z = rng.normal(0, 1, n)
    p_mkt = sigmoid(z + rng.normal(0, 0.4, n))
    p_mod = sigmoid(z + rng.normal(0, 0.2, n))
    y = (rng.random(n) < sigmoid(z)).astype(float)
    df = pd.DataFrame({
        "event_id": [f"e_{i}" for i in range(n)],
        "event_start": REGIME_START_TS - (n - np.arange(n)) * DAY,
        "p_market": p_mkt,
        "p_model_predraft": p_mod,
        "y": y,
    })
    bp = fit_frozen_blend_pre_cutoff(df, cutoff_ts=REGIME_START_TS)
    assert bp["fallback"] is False
    assert bp["n_fit"] == n
    assert bp["c"] > 0.1
