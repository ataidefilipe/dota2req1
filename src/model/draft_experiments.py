"""Experimentos da fase P (D1–D9 de ``docs/PLANO_PREDICAO_DRAFT.md``): registro, execução e relatórios.

Cada experimento compara até 6 variantes contra uma linha de base (o ``pro_lr_full`` de produção) nas dobras
mensais de desenvolvimento (até 2026-08). O teste final congelado (set–nov/2026) roda uma única vez com
``run_final`` e grava uma trava em ``reports/draft/FINAL_LOCK.json``.

Uma variante é um dicionário com três partes:

* ``builder``: argumentos do ``ProFeatureBuilder`` (``draft_options``, ``use_hero_pairs``, ``meta_prior``…);
* ``model``: ``kind`` (``glicko``, ``lr``, ``hgb``, ``fm``), ``features`` (``base``, ``all``, ``predraft``),
  ``drop`` (colunas removidas), ``use_heroes``, ``c_hero`` e parâmetros do FM;
* ``weights``: ``community`` (peso das ligas community), ``premium`` e ``recency_half_life_days``.
"""

from __future__ import annotations

import copy
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..features.pro_features import BASE_DENSE_FEATURES, PREDRAFT_FEATURES, ProFeatureBuilder
from .draft_eval import (
    DAY, compare_predictions, cut_masks, series_groups, summarize, window_mask,
)
from .fm_draft import DraftFM, hero_index_matrix
from .pro_model import ProWinModel
from .walk_forward import monthly_folds

logger = logging.getLogger(__name__)

REPORT_DIR = os.path.join("reports", "draft")
FINAL_LOCK = os.path.join(REPORT_DIR, "FINAL_LOCK.json")
MAX_VARIANTS = 6

FULL = {
    "builder": {},
    "model": {"kind": "lr", "features": "base", "use_heroes": True, "c_hero": 0.003},
    "weights": {"community": 0.5, "premium": 1.0, "recency_half_life_days": 0.0},
}


def variant(builder: Optional[Dict[str, Any]] = None, model: Optional[Dict[str, Any]] = None,
            weights: Optional[Dict[str, Any]] = None, needs_pubs: bool = False) -> Dict[str, Any]:
    """Variante = FULL com os campos indicados sobrescritos."""
    v = copy.deepcopy(FULL)
    v["builder"].update(builder or {})
    v["model"].update(model or {})
    v["weights"].update(weights or {})
    v["needs_pubs"] = bool(needs_pubs)
    return v


def _opts(**kw: Any) -> Dict[str, Any]:
    return {"draft_options": kw}


EXPERIMENTS: Dict[str, Dict[str, Any]] = {
    "D1": {
        "title": "Ablação: quanto do sinal vem de cada bloco",
        "variants": {
            "glicko_only": variant(model={"kind": "glicko"}),
            "predraft": variant(model={"features": "predraft", "use_heroes": False}),
            "predraft_heroes": variant(model={"features": "predraft", "use_heroes": True}),
            "no_comfort": variant(model={"drop": ["hero_comfort_diff", "hero_player_wr_diff"]}),
            "no_meta": variant(model={"drop": ["meta_wr_diff", "meta_contest_diff"]}),
            "dense": variant(model={"use_heroes": False}),
        },
    },
    "D2": {
        "title": "Familiaridade v2: meia-vida, peso do patch atual e bans que tiram conforto",
        "variants": {
            "hl90": variant(builder=_opts(comfort_half_life_days=90)),
            "hl180": variant(builder=_opts(comfort_half_life_days=180)),
            "hl365": variant(builder=_opts(comfort_half_life_days=365)),
            "patch_w2": variant(builder=_opts(comfort_patch_weight=2.0)),
            "ban_denial": variant(builder=_opts(ban_denial=True), model={"features": "all"}),
            "combo": variant(builder=_opts(comfort_half_life_days=180, comfort_patch_weight=2.0, ban_denial=True),
                             model={"features": "all"}),
        },
    },
    "D3": {
        "title": "Meta hierárquica: patch anterior e pubs de rank alto como ponto de partida",
        "variants": {
            "hier_c05": variant(builder=_opts(meta_prior_mode="hier", meta_carry=0.5)),
            "hier_c08": variant(builder=_opts(meta_prior_mode="hier", meta_carry=0.8)),
            "hier_pubs_k2000": variant(builder=_opts(meta_prior_mode="hier", pub_prior_k=2000.0), needs_pubs=True),
            "hier_pubs_k500": variant(builder=_opts(meta_prior_mode="hier", pub_prior_k=500.0), needs_pubs=True),
            "flat_k10": variant(builder={"meta_prior": 10.0}),
            "flat_k40": variant(builder={"meta_prior": 40.0}),
        },
    },
    "D5": {
        "title": "Interações com força compartilhada (factorization machine)",
        "variants": {
            "fm_r4": variant(model={"kind": "fm", "rank": 4}),
            "fm_r8": variant(model={"kind": "fm", "rank": 8}),
            "fm_r16": variant(model={"kind": "fm", "rank": 16}),
            "fm_r8_reg": variant(model={"kind": "fm", "rank": 8, "l2_factor": 1e-2}),
            "fm_r8_pubs": variant(model={"kind": "fm", "rank": 8, "pretrain_pubs": True}, needs_pubs=True),
            "lr_pair_counts": variant(builder={"use_hero_pairs": True}, model={"features": "all"}),
        },
    },
    "D6": {
        "title": "Composição, curva de tempo e encaixe com o estilo do time",
        "variants": {
            "composition": variant(builder=_opts(composition=True), model={"features": "all"}),
            "tempo": variant(builder=_opts(tempo=True), model={"features": "all"}),
            "tempo_style": variant(builder=_opts(tempo=True, style_fit=True), model={"features": "all"}),
            "comp_tempo_style": variant(builder=_opts(composition=True, tempo=True, style_fit=True),
                                        model={"features": "all"}),
            "hgb_comp_tempo": variant(builder=_opts(composition=True, tempo=True, style_fit=True),
                                      model={"kind": "hgb", "features": "all", "use_heroes": False}),
        },
    },
    "D7": {
        "title": "Ordem do draft, lado por patch e counter do último pick",
        "variants": {
            "draft_order": variant(builder={"use_draft_order": True}, model={"features": "all"}),
            "patch_side": variant(builder=_opts(patch_side=True), model={"features": "all"}),
            "lastpick_counter": variant(builder=_opts(lastpick_counter=True), model={"features": "all"}),
            "order_lastpick": variant(builder={"use_draft_order": True, **_opts(lastpick_counter=True)},
                                      model={"features": "all"}),
        },
    },
    "D9": {
        "title": "Pesos de treino, regularização e classe de modelo",
        "variants": {
            "community_025": variant(weights={"community": 0.25}),
            "community_100": variant(weights={"community": 1.0}),
            "recency_365": variant(weights={"recency_half_life_days": 365.0}),
            "c_hero_001": variant(model={"c_hero": 0.001}),
            "c_hero_010": variant(model={"c_hero": 0.01}),
            "hgb_dense": variant(model={"kind": "hgb", "use_heroes": False}),
        },
    },
}

for _name, _exp in EXPERIMENTS.items():
    assert len(_exp["variants"]) <= MAX_VARIANTS, f"{_name}: no máximo {MAX_VARIANTS} variantes"


def resolve_variant(ref: Any) -> Tuple[str, Dict[str, Any]]:
    """Aceita ``"baseline"``, ``"D2:hl180"`` ou um dicionário de variante (com ``name`` opcional)."""
    if isinstance(ref, dict):
        spec = variant(ref.get("builder"), ref.get("model"), ref.get("weights"), ref.get("needs_pubs", False))
        return str(ref.get("name", "custom")), spec
    if ref in ("baseline", "full"):
        return "baseline", copy.deepcopy(variant())
    exp, _, name = str(ref).partition(":")
    if exp not in EXPERIMENTS or name not in EXPERIMENTS[exp]["variants"]:
        raise KeyError(f"variante desconhecida: {ref}")
    return str(ref), copy.deepcopy(EXPERIMENTS[exp]["variants"][name])


# ------------------------------------------------------------------ cache de features

def data_fingerprint(matches: Sequence[Dict[str, Any]]) -> str:
    if not matches:
        return "empty"
    h = hashlib.sha1()
    h.update(str(len(matches)).encode())
    for m in (matches[0], matches[len(matches) // 2], matches[-1]):
        h.update(f"{m.get('match_id')}:{m.get('start_time')}".encode())
    return h.hexdigest()[:12]


class FeatureCache:
    """Features expanding por configuração de builder (memória e, opcionalmente, disco em ``cache_dir``)."""

    def __init__(self, matches: Sequence[Dict[str, Any]], pub_stats: Any = None, cache_dir: Optional[str] = None,
                 hero_profiles: Optional[Dict[int, Dict[str, float]]] = None):
        self.matches = matches
        self.pub_stats = pub_stats
        self.cache_dir = cache_dir
        self.hero_profiles = hero_profiles
        self.fp = data_fingerprint(matches) + (f"-pubs{len(pub_stats)}" if pub_stats is not None else "")
        self._mem: Dict[str, Tuple[np.ndarray, np.ndarray, Tuple[str, ...]]] = {}

    def key(self, builder_cfg: Dict[str, Any], with_pubs: bool) -> str:
        raw = json.dumps(builder_cfg, sort_keys=True) + ("|pubs" if with_pubs else "") + "|" + self.fp
        return hashlib.sha1(raw.encode()).hexdigest()[:16]

    def get(self, builder_cfg: Dict[str, Any], with_pubs: bool = False) -> Tuple[np.ndarray, np.ndarray, Tuple[str, ...]]:
        k = self.key(builder_cfg, with_pubs)
        if k in self._mem:
            return self._mem[k]
        path = os.path.join(self.cache_dir, f"feat_{k}.npz") if self.cache_dir else None
        if path and os.path.exists(path):
            z = np.load(path, allow_pickle=False)
            out = (z["dense"], z["hero"], tuple(str(n) for n in z["names"]))
        else:
            t0 = time.time()
            b = ProFeatureBuilder(**builder_cfg, pub_stats=self.pub_stats if with_pubs else None,
                                  hero_profiles=self.hero_profiles)
            dense, hero = b.compute_expanding(self.matches)
            out = (dense, hero, tuple(b.dense_feature_names))
            logger.info(f"[features] {builder_cfg or 'padrão'}: {dense.shape} em {time.time() - t0:.1f}s")
            if path:
                os.makedirs(self.cache_dir, exist_ok=True)
                np.savez_compressed(path, dense=dense, hero=hero, names=np.array(out[2]))
        self._mem[k] = out
        return out


# ------------------------------------------------------------------ modelos

def select_columns(names: Sequence[str], model_cfg: Dict[str, Any]) -> List[int]:
    feats = model_cfg.get("features", "base")
    if feats == "predraft":
        wanted = list(PREDRAFT_FEATURES)
    elif feats == "base":
        wanted = list(BASE_DENSE_FEATURES)
    elif feats == "all":
        wanted = list(names)
    else:
        wanted = list(feats)
    drop = set(model_cfg.get("drop") or [])
    return [names.index(n) for n in wanted if n not in drop]


def train_weights(matches: Sequence[Dict[str, Any]], weights_cfg: Dict[str, Any]) -> np.ndarray:
    comm = float(weights_cfg.get("community", 0.5))
    prem = float(weights_cfg.get("premium", 1.0))
    w = np.array([1.0 if m.get("dataset") == "pro" else comm for m in matches], dtype=np.float64)
    if prem != 1.0:
        w[np.array([str(m.get("league_tier") or "").lower() == "premium" for m in matches])] *= prem
    return w


def make_fit_predict(spec: Dict[str, Any], matches: Sequence[Dict[str, Any]], cache: FeatureCache,
                     y: np.ndarray, hero_idx: Tuple[np.ndarray, np.ndarray]) -> Callable:
    model_cfg, weights_cfg = spec["model"], spec["weights"]
    dense, hero, names = cache.get(spec["builder"], with_pubs=bool(spec.get("needs_pubs")) and not model_cfg.get("pretrain_pubs"))
    kind = model_cfg.get("kind", "lr")
    ts = np.array([float(m.get("start_time") or 0) for m in matches])
    base_w = train_weights(matches, weights_cfg)
    hl = float(weights_cfg.get("recency_half_life_days") or 0.0)

    def weights_for(tr: np.ndarray, te: np.ndarray) -> np.ndarray:
        w = base_w[tr].copy()
        if hl > 0:
            age = np.maximum(0.0, (ts[te].min() - ts[tr]) / DAY)
            w *= 0.5 ** (age / hl)
        return w

    if kind == "glicko":
        i1, i3 = names.index("team_glicko_logit"), names.index("roster_glicko_logit")
        prob = 1.0 / (1.0 + np.exp(-(0.5 * dense[:, i1] + 0.5 * dense[:, i3])))
        return lambda tr, te: prob[te]

    cols = select_columns(names, model_cfg)
    X = dense[:, cols]
    if kind in ("lr", "hgb"):
        use_heroes = bool(model_cfg.get("use_heroes", True)) and kind == "lr"

        def fit_predict(tr, te):
            m = ProWinModel(model_type=kind, c_hero=float(model_cfg.get("c_hero", 0.003)), use_heroes=use_heroes,
                            c_dense=float(model_cfg.get("c_dense", 1.0)))
            m.fit(X[tr], hero[tr] if use_heroes else None, y[tr], sample_weight=weights_for(tr, te))
            return m.predict_proba(X[te], hero[te] if use_heroes else None)
        return fit_predict

    if kind == "fm":
        R, D = hero_idx
        fm_keys = ("rank", "l2_hero", "l2_factor", "l2_dense", "epochs", "lr", "batch_size", "patience", "seed")
        fm_cfg = {k: model_cfg[k] for k in fm_keys if k in model_cfg}
        pretrain = bool(model_cfg.get("pretrain_pubs")) and cache.pub_stats is not None
        max_pub = int(model_cfg.get("pretrain_max_rows", 200_000))

        def fit_predict(tr, te):
            fm = DraftFM(**fm_cfg)
            if pretrain:
                rows = cache.pub_stats.rows_before(ts[te].min())[-max_pub:]
                if rows:
                    pr, pd_ = hero_index_matrix(rows)
                    py = np.array([1.0 if r["radiant_win"] else 0.0 for r in rows])
                    fm.pretrain(pr, pd_, py)
            fm.fit(X[tr], R[tr], D[tr], y[tr], sample_weight=weights_for(tr, te))
            return fm.predict_proba(X[te], R[te], D[te])
        return fit_predict

    raise ValueError(f"modelo desconhecido: {kind}")


# ------------------------------------------------------------------ execução

def _oos(fit_predict: Callable, folds: Sequence[Dict[str, Any]]) -> np.ndarray:
    return np.concatenate([np.asarray(fit_predict(f["train_idx"], f["test_idx"]), dtype=np.float64) for f in folds])


def run_experiment(
    name: str,
    matches: Sequence[Dict[str, Any]],
    phase: str = "dev",
    min_train: int = 500,
    pub_stats: Any = None,
    patch_dates: Optional[Dict[int, float]] = None,
    polymarket_mask: Optional[np.ndarray] = None,
    n_boot: int = 2000,
    cache: Optional[FeatureCache] = None,
    variants: Optional[Dict[str, Dict[str, Any]]] = None,
    baseline: Optional[Dict[str, Any]] = None,
    only: Optional[Sequence[str]] = None,
    experiments: Optional[Dict[str, Dict[str, Any]]] = None,
    fit_predict_factory: Optional[Callable] = None,
    windows: Optional[Dict[str, int]] = None,
    extra_cuts: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Roda um experimento. ``experiments``/``fit_predict_factory``/``windows``/``extra_cuts`` permitem reusar o
    protocolo em outras fases (fase Q); com os padrões, é exatamente o runner da fase P."""
    registry = experiments if experiments is not None else EXPERIMENTS
    factory = fit_predict_factory or make_fit_predict
    exp = registry.get(name, {"title": name, "variants": {}})
    variants = dict(variants if variants is not None else exp["variants"])
    if only:
        variants = {k: v for k, v in variants.items() if k in only}
    baseline = baseline or variant()
    matches = list(matches)
    cache = cache or FeatureCache(matches, pub_stats)
    y = np.array([1.0 if m["radiant_win"] else 0.0 for m in matches])
    folds = monthly_folds(matches, min_train=min_train, eval_mask=window_mask(matches, phase, **(windows or {})))
    if not folds:
        raise ValueError(f"Nenhuma dobra válida na fase {phase}.")
    te_all = np.concatenate([f["test_idx"] for f in folds])
    y_te = y[te_all]
    eval_matches = [matches[i] for i in te_all]
    groups = series_groups(matches)[te_all]
    cuts_all = cut_masks(matches, patch_dates, polymarket_mask)
    if extra_cuts:
        cuts_all.update({k: np.asarray(v, dtype=bool) for k, v in extra_cuts.items()})
    cuts = {k: v[te_all] for k, v in cuts_all.items()}
    hero_idx = hero_index_matrix(matches)

    t0 = time.time()
    p_base = _oos(factory(baseline, matches, cache, y, hero_idx), folds)
    result: Dict[str, Any] = {
        "experiment": name,
        "title": exp.get("title", name),
        "phase": phase,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_matches": len(matches),
        "n_folds": len(folds),
        "months": [f["month"] for f in folds],
        "n_eval": int(len(te_all)),
        "eval_from": int(min(m["start_time"] for m in eval_matches)),
        "eval_to": int(max(m["start_time"] for m in eval_matches)),
        "baseline": {"spec": baseline, "summary": summarize(y_te, p_base),
                     "by_cut_log_loss": {k: _cut_ll(y_te, p_base, m) for k, m in cuts.items()}},
        "variants": {},
        "skipped": {},
    }
    logger.info(f"[{name}] baseline LL={result['baseline']['summary']['log_loss']} ({time.time() - t0:.0f}s)")
    preds = {"baseline": p_base}
    for vname, spec in variants.items():
        if spec.get("needs_pubs") and pub_stats is None:
            result["skipped"][vname] = "sem pubs de rank alto (rode scripts/collect_pubs_high_rank.py)"
            continue
        if spec.get("skip_reason"):
            result["skipped"][vname] = spec["skip_reason"]
            continue
        t0 = time.time()
        p = _oos(factory(spec, matches, cache, y, hero_idx), folds)
        preds[vname] = p
        result["variants"][vname] = {
            "spec": spec,
            "summary": summarize(y_te, p),
            "vs_baseline": compare_predictions(y_te, p_base, p, groups, cuts, n_boot=n_boot),
        }
        d = result["variants"][vname]["vs_baseline"]["delta_log_loss"]
        logger.info(f"[{name}] {vname}: ΔLL={d['mean']} [{d['ci_low']}; {d['ci_high']}] ({time.time() - t0:.0f}s)")
    result["_preds"] = preds
    result["_eval_idx"] = te_all
    return result


def _cut_ll(y: np.ndarray, p: np.ndarray, m: np.ndarray) -> Optional[float]:
    from .walk_forward import log_loss

    return round(log_loss(y[m], p[m]), 5) if m.sum() >= 30 else None


def strip_private(result: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in result.items() if not k.startswith("_")}


def save_result(result: Dict[str, Any], report_dir: str = REPORT_DIR, suffix: Optional[str] = None) -> str:
    os.makedirs(report_dir, exist_ok=True)
    path = os.path.join(report_dir, f"{result['experiment'].lower()}_{suffix or result['phase']}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(strip_private(result), f, indent=2, ensure_ascii=False, default=_json_default)
    return path


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


# ------------------------------------------------------------------ teste final (uma vez)

def config_hash(config: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def check_final_lock(lock_path: str = FINAL_LOCK, force: bool = False) -> None:
    if os.path.exists(lock_path) and not force:
        with open(lock_path, "r", encoding="utf-8") as f:
            lock = json.load(f)
        raise RuntimeError(
            f"O teste final já rodou em {lock.get('ran_at')} (config {lock.get('config_hash', '')[:12]}). "
            "O protocolo permite uma única execução; use --force-final só com justificativa registrada."
        )


def run_final(config: Dict[str, Any], matches: Sequence[Dict[str, Any]], lock_path: str = FINAL_LOCK,
              force: bool = False, **kwargs: Any) -> Dict[str, Any]:
    """Teste final congelado: predraft, linha de base e candidata no período set–nov/2026, uma vez."""
    check_final_lock(lock_path, force)
    base_name, base_spec = resolve_variant(config.get("baseline", "baseline"))
    cand_name, cand_spec = resolve_variant(config["candidate"])
    variants = {cand_name: cand_spec, "D1:predraft": resolve_variant("D1:predraft")[1]}
    res = run_experiment("FINAL", matches, phase="final", variants=variants, baseline=base_spec, **kwargs)
    res["title"] = "Teste final congelado (set–nov/2026)"
    res["config"] = config
    res["config_hash"] = config_hash(config)
    res["baseline_name"] = base_name
    res["candidate_name"] = cand_name
    ll_pre = res["variants"]["D1:predraft"]["summary"]["log_loss"]
    ll_base = res["baseline"]["summary"]["log_loss"]
    ll_cand = res["variants"][cand_name]["summary"]["log_loss"]
    res["draft_lift"] = {
        "baseline": round(ll_pre - ll_base, 5),
        "candidate": round(ll_pre - ll_cand, 5),
        "target": 0.008,
        "target_met": bool(ll_pre - ll_cand >= 0.008),
    }
    os.makedirs(os.path.dirname(lock_path) or ".", exist_ok=True)
    with open(lock_path, "w", encoding="utf-8") as f:
        json.dump({"ran_at": res["generated_at"], "config_hash": res["config_hash"], "config": config,
                   "forced": bool(force)}, f, indent=2, ensure_ascii=False)
    return res


# ------------------------------------------------------------------ resumo

def _fmt(x: Any) -> str:
    return "—" if x is None else str(x)


def write_summary(report_dir: str = REPORT_DIR, path: Optional[str] = None) -> str:
    """Gera ``RESUMO_draft.md`` a partir de todos os ``*_dev.json``/``final_final.json`` do diretório."""
    import glob

    path = path or os.path.join(report_dir, "RESUMO_draft.md")
    lines = ["# Resumo dos experimentos de draft (fase P)", "",
             "Gerado por `scripts/run_draft_experiments.py`. ΔLL = variante − linha de base (negativo = melhor), "
             "IC95 por bootstrap pareado por série. Regra de manter: ΔLL ≤ −0,001 com IC95 < 0, ΔECE ≤ 0,002 e "
             "premium não piora mais que 0,003.", ""]
    for fp in sorted(glob.glob(os.path.join(report_dir, "*.json"))):
        if os.path.basename(fp) in ("FINAL_LOCK.json", "pubs_coverage.json", "p1_data_availability.json"):
            continue
        with open(fp, "r", encoding="utf-8") as f:
            r = json.load(f)
        if "variants" not in r or "baseline" not in r:
            continue
        b = r["baseline"]["summary"]
        lines += [f"## {r['experiment']} ({r['phase']}): {r.get('title', '')}", "",
                  f"{r['n_eval']} partidas avaliadas em {r['n_folds']} dobras. Linha de base: LL {b['log_loss']}, "
                  f"AUC {b.get('auc')}, ECE {b['ece']}.", "",
                  "| Variante | LL | ΔLL | IC95 | ΔECE | Premium ΔLL | Polymarket ΔLL | Manter |",
                  "|---|---|---|---|---|---|---|---|"]
        for vname, v in r["variants"].items():
            c = v["vs_baseline"]
            d = c["delta_log_loss"]
            prem = (c["by_cut"].get("tier=premium") or {}).get("mean")
            poly = (c["by_cut"].get("polymarket") or {}).get("mean")
            lines.append(f"| {vname} | {v['summary']['log_loss']} | {_fmt(d['mean'])} | [{_fmt(d['ci_low'])}; "
                         f"{_fmt(d['ci_high'])}] | {_fmt(c['delta_ece'])} | {_fmt(prem)} | {_fmt(poly)} | "
                         f"{'sim' if c['keep']['keep'] else 'não'} |")
        for vname, why in (r.get("skipped") or {}).items():
            lines.append(f"| {vname} | — | — | — | — | — | — | pulada: {why} |")
        if r.get("draft_lift"):
            dl = r["draft_lift"]
            lines += ["", f"Ganho do draft (LL predraft − LL modelo): linha de base {dl['baseline']}, candidata "
                          f"{dl['candidate']}; meta {dl['target']} {'atingida' if dl['target_met'] else 'não atingida'}."]
        lines.append("")
    os.makedirs(report_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return path
