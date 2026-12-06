"""Experimentos da fase Q (Q1–Q8 de ``docs/PLANO_FASE_Q.md``): registro, cortes, modelo em duas etapas e teste final.

Reusa o protocolo da fase P (``draft_experiments.run_experiment``: dobras mensais, bootstrap por série, regra de
manter, até 6 variantes) com:

* janelas da fase Q: desenvolvimento até 2026-12-02 (``Q_DEV_END`` exclusivo) e teste final congelado de
  2026-12-03 a 2027-02-28 (``Q_FINAL_END`` exclusivo), rodado uma vez;
* cortes novos: tier 1 × tier 1 (top 30 de um Elo de vitórias, recalculado no início de cada mês), com
  stand-in e com parse; sem o corte Polymarket;
* variantes com ``builder.horn_options`` (features de ``src/features/horn_features.py``) e o modelo
  ``two_stage`` (``src/model/offset_lr.py``);
* latência de parse única para todas as variantes (``detail_lag_hours``), gravada no relatório.
"""

from __future__ import annotations

import copy
from datetime import datetime, timezone
import json
import logging
import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..features.horn_features import HornOptions, HornState
from ..features.pro_features import PREDRAFT_FEATURES
from .draft_eval import DAY, HOLDOUT_START
from .draft_experiments import (
    FULL, MAX_VARIANTS, FeatureCache, _json_default, check_final_lock, config_hash, make_fit_predict,
    run_experiment, select_columns, strip_private, train_weights,
)
from .offset_lr import TwoStageModel

logger = logging.getLogger(__name__)

REPORT_DIR = os.path.join("reports", "q")
FINAL_LOCK = os.path.join(REPORT_DIR, "FINAL_LOCK.json")
Q_DEV_END = HOLDOUT_START                                                   # 2026-12-03
Q_FINAL_END = int(datetime(2027, 3, 1, tzinfo=timezone.utc).timestamp())   # exclusivo
Q_TARGET_DELTA_LL = -0.005
DEFAULT_DETAIL_LAG_HOURS = 6.0
TOP_N = 30


def qv(horn: Optional[Dict[str, Any]] = None, model: Optional[Dict[str, Any]] = None,
       builder: Optional[Dict[str, Any]] = None, weights: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Variante = linha de base com os campos indicados; com ``horn``, as features novas entram somadas (``all``)."""
    v = copy.deepcopy(FULL)
    v["builder"].update(builder or {})
    if horn:
        v["builder"]["horn_options"] = dict(horn)
        v["model"]["features"] = "all"
    v["model"].update(model or {})
    v["weights"].update(weights or {})
    v["needs_pubs"] = False
    return v


_COMFORT = ["hero_comfort_diff", "hero_player_wr_diff"]

Q_EXPERIMENTS: Dict[str, Dict[str, Any]] = {
    "Q1": {
        "title": "Referência: a escada no desenvolvimento estendido (até 2026-12-02)",
        "variants": {
            "glicko_only": qv(model={"kind": "glicko"}),
            "predraft": qv(model={"features": "predraft", "use_heroes": False}),
            "predraft_heroes": qv(model={"features": "predraft", "use_heroes": True}),
            "dense": qv(model={"use_heroes": False}),
        },
    },
    "Q2": {
        "title": "Elo de time com margem (ouro, kills) contra o Elo só de vitórias",
        "variants": {src: qv(horn={"team_margin": src}) for src in ("win", "gold10", "gold20", "gold_end", "kills", "mix20")},
    },
    "Q3": {
        "title": "Elo por jogador e continuidade do elenco",
        "variants": {
            "player_win": qv(horn={"player_margin": "win"}),
            "player_gold20": qv(horn={"player_margin": "gold20"}),
            "player_mix20": qv(horn={"player_margin": "mix20"}),
            "roster": qv(horn={"roster": True}),
            "player_mix20_roster": qv(horn={"player_margin": "mix20", "roster": True}),
            "team_player_mix20_roster": qv(horn={"team_margin": "mix20", "player_margin": "mix20", "roster": True}),
        },
    },
    "Q4": {
        "title": "Posições inferidas e duelos de rota",
        "variants": {
            "positions": qv(horn={"positions": True}),
            "lanes": qv(horn={"lanes": "all"}),
            "lanes_players": qv(horn={"lanes": "players"}),
            "lanes_heroes": qv(horn={"lanes": "heroes"}),
            "positions_lanes": qv(horn={"positions": True, "lanes": "all"}),
        },
    },
    "Q5": {
        "title": "Domínio do herói (rendimento, não só contagem)",
        "variants": {
            "mastery_k3": qv(horn={"mastery": True, "mastery_k": 3.0}),
            "mastery_k10": qv(horn={"mastery": True, "mastery_k": 10.0}),
            "mastery_k30": qv(horn={"mastery": True, "mastery_k": 30.0}),
            "mastery_no_comfort": qv(horn={"mastery": True, "mastery_k": 10.0}, model={"drop": _COMFORT}),
        },
    },
    "Q6": {
        "title": "Série (margem do mapa anterior), descanso, cansaço e região",
        "variants": {
            "series_ctx": qv(horn={"series_ctx": True}),
            "rest_fatigue": qv(horn={"rest_fatigue": True}),
            "region": qv(horn={"region": True}),
            "context_all": qv(horn={"series_ctx": True, "rest_fatigue": True, "region": True}),
        },
    },
    "Q7": {
        "title": "Meta recente dentro do patch",
        "variants": {
            "window30": qv(horn={"meta_window_days": 30.0}),
            "window60": qv(horn={"meta_window_days": 60.0}),
            "hl30": qv(horn={"meta_half_life_days": 30.0}),
            "hl60": qv(horn={"meta_half_life_days": 60.0}),
            "letters": qv(horn={"meta_letters": True}),
        },
    },
    "Q8": {
        "title": "Duas etapas: força como offset, draft no resíduo",
        "variants": {
            "two_stage": qv(model={"kind": "two_stage"}),
            "two_stage_tier": qv(model={"kind": "two_stage", "scale_by": "tier"}),
            "two_stage_even": qv(model={"kind": "two_stage", "scale_by": "even"}),
            "two_stage_no_crossfit": qv(model={"kind": "two_stage", "crossfit": 0}),
        },
    },
}

for _name, _exp in Q_EXPERIMENTS.items():
    assert len(_exp["variants"]) <= MAX_VARIANTS, f"{_name}: no máximo {MAX_VARIANTS} variantes"


def resolve_q_variant(ref: Any) -> Tuple[str, Dict[str, Any]]:
    """``"baseline"``, ``"Q3:roster"`` ou dicionário ``{"name", "builder", "model", "weights"}``."""
    if isinstance(ref, dict):
        v = copy.deepcopy(FULL)
        v["builder"].update(ref.get("builder") or {})
        v["model"].update(ref.get("model") or {})
        v["weights"].update(ref.get("weights") or {})
        v["needs_pubs"] = False
        return str(ref.get("name", "custom")), v
    if ref in ("baseline", "full"):
        return "baseline", qv()
    exp, _, name = str(ref).partition(":")
    if exp not in Q_EXPERIMENTS or name not in Q_EXPERIMENTS[exp]["variants"]:
        raise KeyError(f"variante desconhecida: {ref}")
    return str(ref), copy.deepcopy(Q_EXPERIMENTS[exp]["variants"][name])


# ------------------------------------------------------------------ preparação das variantes

def detail_coverage(matches: Sequence[Dict[str, Any]]) -> float:
    if not matches:
        return 0.0
    return sum(1 for m in matches if m.get("player_stats") or (m.get("detail") or {}).get("parsed")) / len(matches)


def prepare_variant(spec: Dict[str, Any], detail_lag_hours: float, coverage: float,
                    constants_dir: Optional[str] = None) -> Dict[str, Any]:
    """Aplica a latência única e marca ``skip_reason`` se faltarem dados ou arquivos para a variante."""
    spec = copy.deepcopy(spec)
    horn = spec["builder"].get("horn_options")
    if not horn:
        return spec
    horn["detail_lag_hours"] = float(detail_lag_hours)
    opts = HornOptions.from_dict(horn)
    if opts.needs_details and coverage <= 0:
        spec["skip_reason"] = "sem estatísticas detalhadas no banco (rode Q0b: src.opendota.detail_ingest)"
        return spec
    state = HornState(opts, constants_dir=constants_dir) if constants_dir else HornState(opts)
    missing = state.missing_requirements()
    if missing:
        spec["skip_reason"] = "faltam arquivos: " + "; ".join(missing)
    return spec


def prepare_experiment(name: str, detail_lag_hours: float, coverage: float,
                       constants_dir: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    return {k: prepare_variant(v, detail_lag_hours, coverage, constants_dir)
            for k, v in Q_EXPERIMENTS[name]["variants"].items()}


# ------------------------------------------------------------------ modelo em duas etapas

def make_fit_predict_q(spec: Dict[str, Any], matches: Sequence[Dict[str, Any]], cache: FeatureCache,
                       y: np.ndarray, hero_idx: Tuple[np.ndarray, np.ndarray]) -> Callable:
    model_cfg = spec["model"]
    if model_cfg.get("kind") != "two_stage":
        return make_fit_predict(spec, matches, cache, y, hero_idx)
    dense, hero, names = cache.get(spec["builder"])
    cols = select_columns(names, model_cfg)
    strength = [names.index(n) for n in PREDRAFT_FEATURES if n in names]
    draft = [c for c in cols if c not in strength]
    tiers = np.array([str(m.get("league_tier") or "").lower() for m in matches])
    base_w = train_weights(matches, spec["weights"])
    ts = np.array([float(m.get("start_time") or 0) for m in matches])
    hl = float(spec["weights"].get("recency_half_life_days") or 0.0)
    use_heroes = bool(model_cfg.get("use_heroes", True))

    def fit_predict(tr, te):
        w = base_w[tr].copy()
        if hl > 0:
            w *= 0.5 ** (np.maximum(0.0, (ts[te].min() - ts[tr]) / DAY) / hl)
        m = TwoStageModel(strength, draft, c_strength=float(model_cfg.get("c_strength", 1.0)),
                          c_draft=float(model_cfg.get("c_dense", 1.0)), c_hero=float(model_cfg.get("c_hero", 0.003)),
                          use_heroes=use_heroes, crossfit=int(model_cfg.get("crossfit", 3)),
                          scale_by=model_cfg.get("scale_by"))
        m.fit(dense[tr], hero[tr] if use_heroes else None, y[tr], sample_weight=w, tiers=tiers[tr])
        return m.predict_proba(dense[te], hero[te] if use_heroes else None, tiers=tiers[te])
    return fit_predict


# ------------------------------------------------------------------ cortes da fase Q

def q_cut_masks(matches: Sequence[Dict[str, Any]], top_n: int = TOP_N, active_days: int = 180) -> Dict[str, np.ndarray]:
    """Cortes calculados só com o passado: tier 1 × tier 1, com stand-in e com parse."""
    from .walk_forward import month_key

    n = len(matches)
    rating: Dict[int, float] = {}
    last_seen: Dict[int, float] = {}
    member: Dict[Tuple[int, int], int] = {}
    team_n: Dict[int, int] = {}
    top: set = set()
    cur_month = None
    tier1 = np.zeros(n, dtype=bool)
    standin = np.zeros(n, dtype=bool)
    parsed = np.zeros(n, dtype=bool)
    for i, m in enumerate(matches):
        ts = float(m.get("start_time") or 0)
        mk = month_key(m.get("start_time"))
        if mk != cur_month:
            cur_month = mk
            active = [t for t, s in last_seen.items() if ts - s <= active_days * DAY]
            top = set(sorted(active, key=lambda t: -rating.get(t, 0.0))[:top_n])
        rt, dt = m.get("radiant_team_id"), m.get("dire_team_id")
        rt = int(rt) if rt else None
        dt = int(dt) if dt else None
        tier1[i] = bool(rt and dt and rt in top and dt in top)
        for team, key in ((rt, "rad_account_ids"), (dt, "dire_account_ids")):
            if team and team_n.get(team, 0) >= 10:
                if any(member.get((team, int(a)), 0) < 3 for a in (m.get(key) or []) if a):
                    standin[i] = True
        parsed[i] = bool(m.get("player_stats")) or bool((m.get("detail") or {}).get("parsed"))
        if m.get("radiant_win") is None:
            continue
        if rt and dt:
            ra, rd = rating.get(rt, 0.0), rating.get(dt, 0.0)
            e = 1.0 / (1.0 + 10 ** ((rd - ra) / 400.0))
            d = 32.0 * ((1.0 if m["radiant_win"] else 0.0) - e)
            rating[rt], rating[dt] = ra + d, rd - d
        for team, key in ((rt, "rad_account_ids"), (dt, "dire_account_ids")):
            if team:
                last_seen[team] = ts
                team_n[team] = team_n.get(team, 0) + 1
                for a in m.get(key) or []:
                    if a:
                        member[(team, int(a))] = member.get((team, int(a)), 0) + 1
    return {"tier1_x_tier1": tier1, "standin": standin, "parsed": parsed}


# ------------------------------------------------------------------ execução

def drop_from(matches: Sequence[Dict[str, Any]], end_ts: int) -> List[Dict[str, Any]]:
    """Remove tudo a partir de ``end_ts``: no desenvolvimento, o teste final nunca entra (nem nas features)."""
    return [m for m in matches if int(m.get("start_time") or 0) < end_ts]


def make_cache(matches: Sequence[Dict[str, Any]], cache_dir: Optional[str] = None) -> FeatureCache:
    cache = FeatureCache(matches, None, cache_dir=cache_dir)
    n_det = sum(1 for m in matches if m.get("player_stats") or m.get("detail"))
    cache.fp += f"-q{n_det}"
    return cache


def run_q_experiment(name: str, matches: Sequence[Dict[str, Any]], detail_lag_hours: float = DEFAULT_DETAIL_LAG_HOURS,
                     cache: Optional[FeatureCache] = None, constants_dir: Optional[str] = None, top_n: int = TOP_N,
                     dev_end: int = Q_DEV_END, **kwargs: Any) -> Dict[str, Any]:
    matches = drop_from(matches, dev_end)
    if cache is not None and len(cache.matches) != len(matches):
        raise ValueError("O cache de features foi montado com outra lista de partidas (use drop_from com o mesmo corte).")
    cov = detail_coverage(matches)
    variants = prepare_experiment(name, detail_lag_hours, cov, constants_dir)
    only = kwargs.pop("only", None)
    if only:
        variants = {k: v for k, v in variants.items() if k in only}
    res = run_experiment(name, matches, phase="dev", variants=variants, baseline=qv(), experiments=Q_EXPERIMENTS,
                         fit_predict_factory=make_fit_predict_q, windows={"dev_end": dev_end, "holdout_start": dev_end},
                         extra_cuts=q_cut_masks(matches, top_n), cache=cache or make_cache(matches), **kwargs)
    res["detail_lag_hours"] = float(detail_lag_hours)
    res["detail_coverage"] = round(cov, 4)
    return res


def run_q_final(config: Dict[str, Any], matches: Sequence[Dict[str, Any]], detail_lag_hours: float,
                lock_path: str = FINAL_LOCK, force: bool = False, dev_end: int = Q_DEV_END,
                final_end: int = Q_FINAL_END, allow_incomplete: bool = False, cache_dir: Optional[str] = None,
                constants_dir: Optional[str] = None, top_n: int = TOP_N, **kwargs: Any) -> Dict[str, Any]:
    """Teste final congelado: linha de base contra candidata em [dev_end, final_end), uma única vez."""
    check_final_lock(lock_path, force)
    matches = drop_from(matches, final_end)
    last = max((int(m.get("start_time") or 0) for m in matches), default=0)
    if last < final_end - 2 * DAY and not allow_incomplete:
        raise RuntimeError(
            f"Os dados vão só até {datetime.fromtimestamp(last, timezone.utc):%Y-%m-%d}; o teste final cobre até "
            f"{datetime.fromtimestamp(final_end - 1, timezone.utc):%Y-%m-%d}. Espere a janela fechar e reingira."
        )
    cov = detail_coverage(matches)
    base_name, base_spec = resolve_q_variant(config.get("baseline", "baseline"))
    cand_name, cand_spec = resolve_q_variant(config["candidate"])
    base_spec = prepare_variant(base_spec, detail_lag_hours, cov, constants_dir)
    cand_spec = prepare_variant(cand_spec, detail_lag_hours, cov, constants_dir)
    for nm, sp in ((base_name, base_spec), (cand_name, cand_spec)):
        if sp.get("skip_reason"):
            raise RuntimeError(f"{nm}: {sp['skip_reason']}")
    res = run_experiment("FINAL_Q", matches, phase="final", variants={cand_name: cand_spec}, baseline=base_spec,
                         experiments=Q_EXPERIMENTS, fit_predict_factory=make_fit_predict_q,
                         windows={"dev_end": dev_end, "holdout_start": final_end},
                         extra_cuts=q_cut_masks(matches, top_n), cache=make_cache(matches, cache_dir), **kwargs)
    res["title"] = "Teste final congelado da fase Q (2026-12-03 a 2027-02-28)"
    res["config"] = config
    res["config_hash"] = config_hash(config)
    res["detail_lag_hours"] = float(detail_lag_hours)
    res["detail_coverage"] = round(cov, 4)
    d = res["variants"][cand_name]["vs_baseline"]["delta_log_loss"]
    res["target"] = {
        "delta_log_loss": d["mean"], "ci_low": d["ci_low"], "ci_high": d["ci_high"], "target": Q_TARGET_DELTA_LL,
        "target_met": bool(d["mean"] is not None and d["mean"] <= Q_TARGET_DELTA_LL),
        "confirmed": bool(d["mean"] is not None and d["mean"] <= Q_TARGET_DELTA_LL and d["ci_high"] < 0),
    }
    os.makedirs(os.path.dirname(lock_path) or ".", exist_ok=True)
    with open(lock_path, "w", encoding="utf-8") as f:
        json.dump({"ran_at": res["generated_at"], "config_hash": res["config_hash"], "config": config,
                   "detail_lag_hours": float(detail_lag_hours), "forced": bool(force)}, f, indent=2, ensure_ascii=False)
    return res


def save_q_result(result: Dict[str, Any], report_dir: str = REPORT_DIR, suffix: Optional[str] = None) -> str:
    os.makedirs(report_dir, exist_ok=True)
    path = os.path.join(report_dir, f"{result['experiment'].lower()}_{suffix or result['phase']}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(strip_private(result), f, indent=2, ensure_ascii=False, default=_json_default)
    return path


# ------------------------------------------------------------------ resumo

def _fmt(x: Any) -> str:
    return "—" if x is None else str(x)


def write_q_summary(report_dir: str = REPORT_DIR, path: Optional[str] = None) -> str:
    import glob

    path = path or os.path.join(report_dir, "RESUMO_q.md")
    lines = ["# Resumo dos experimentos da fase Q", "",
             "Gerado por `scripts/run_q_experiments.py`. ΔLL = variante − linha de base (negativo = melhor), IC95 por "
             "bootstrap pareado por série. Regra de manter: ΔLL ≤ −0,001 com IC95 < 0, ΔECE ≤ 0,002 e premium não "
             "piora mais que 0,003. Plano: `docs/PLANO_FASE_Q.md`.", ""]
    for fp in sorted(glob.glob(os.path.join(report_dir, "*.json"))):
        with open(fp, "r", encoding="utf-8") as f:
            try:
                r = json.load(f)
            except json.JSONDecodeError:
                continue
        if not isinstance(r, dict) or "variants" not in r or "baseline" not in r:
            continue
        b = r["baseline"]["summary"]
        lines += [f"## {r['experiment']} ({r['phase']}): {r.get('title', '')}", "",
                  f"{r['n_eval']} partidas avaliadas em {r['n_folds']} dobras; latência de parse "
                  f"{r.get('detail_lag_hours')} h; cobertura de parse {r.get('detail_coverage')}. Linha de base: "
                  f"LL {b['log_loss']}, AUC {b.get('auc')}, ECE {b['ece']}.", "",
                  "| Variante | LL | ΔLL | IC95 | ΔECE | Premium | Tier 1 × tier 1 | Com stand-in | Manter |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for vname, v in r["variants"].items():
            c = v["vs_baseline"]
            d = c["delta_log_loss"]
            cut = lambda k: (c["by_cut"].get(k) or {}).get("mean")  # noqa: E731
            lines.append(f"| {vname} | {v['summary']['log_loss']} | {_fmt(d['mean'])} | [{_fmt(d['ci_low'])}; "
                         f"{_fmt(d['ci_high'])}] | {_fmt(c['delta_ece'])} | {_fmt(cut('tier=premium'))} | "
                         f"{_fmt(cut('tier1_x_tier1'))} | {_fmt(cut('standin'))} | {'sim' if c['keep']['keep'] else 'não'} |")
        for vname, why in (r.get("skipped") or {}).items():
            lines.append(f"| {vname} | — | — | — | — | — | — | — | pulada: {why} |")
        if r.get("target"):
            t = r["target"]
            lines += ["", f"Meta do teste final: ΔLL ≤ {t['target']}. Resultado {t['delta_log_loss']} "
                          f"[{t['ci_low']}; {t['ci_high']}]: {'atingida' if t['target_met'] else 'não atingida'}"
                          f"{' e confirmada' if t['confirmed'] else ''}."]
        lines.append("")
    os.makedirs(report_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return path
