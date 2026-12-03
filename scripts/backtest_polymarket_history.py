"""Backtest histórico modelo × Polymarket (Fase 4).

1. Lista eventos de Dota 2 já encerrados na Gamma API (tag oficial) e seus mercados de mapa.
2. Para cada mapa, busca o histórico de preços no CLOB (``/prices-history``) e toma o preço
   PRÉ-JOGO: início do evento para o mapa 1; para o mapa k>1, o instante em que o mapa k−1 foi
   decidido (preço ≥ 0.97), i.e. durante o intervalo/draft do mapa seguinte.
3. Associa cada mapa a uma partida do banco (nomes dos times + janela de tempo + ordem na série).
4. Calcula a previsão do modelo pro estritamente fora da amostra (walk-forward mensal) e ajusta o
   modelo residual ``logit p = a·logit p_mkt + b·logit p_model + c`` (``src/model/market_residual``).

Coleta ampliada para a pesquisa E1–E9 (T11, ``docs/TASKS_PESQUISA_T10_T20.md``):
* trajetória de preço do outcome ``team_a`` em T−24h/−6h/−1h/−10min/T0 do evento + preço de abertura
  (E1, CLV); histórico em duas resoluções (10 min até T−1h, 1 min depois);
* preço antes do draft (``start_time − 60s``) e perto do horn (``decided_ts − duration + margem``),
  para medir a reação ao draft (E4);
* mercados de série (``series_pairs.csv``) para a coerência série × mapa (E7);
* previsões OOS de vários modelos (``pro_lr_full``, ``pro_lr_predraft``, opcional ``pro_lr_pairs``).

Requer rede liberada para gamma-api.polymarket.com, clob.polymarket.com e api.opendota.com.

Uso:
    python scripts/backtest_polymarket_history.py --pages 30 [--since 2025-01-01] [--with-hero-pairs] [--write-blend]
"""

import argparse
from datetime import datetime, timezone
import json
import os
import re
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.polymarket.client import DOTA2_TAG_ID, PolymarketClient  # noqa: E402
from src.polymarket.matcher import normalize_team_name, teams_match  # noqa: E402

DECIDED = 0.97
DECIDED_STRICT = 0.99
MATCH_WINDOW_S = 8 * 3600

# Horizontes (segundos antes do início do evento) para a trajetória de preço (E1)
HORIZONS_S: Dict[str, int] = {"h24": 24 * 3600, "h6": 6 * 3600, "h1": 3600, "m10": 600, "t0": 0}
HISTORY_BEFORE_S = 48 * 3600
HISTORY_AFTER_S = 10 * 3600
FINE_BEFORE_S = 3600
PRE_DRAFT_OFFSET_S = 60
# Margem após o horn estimado: conservadora (inclui um pouco de jogo, o que favorece o mercado em H4)
HORN_MARGIN_S = 300
HORN_SENSITIVITY_S = (0, 120, 600)
PRICE_COLS = ("p_open",) + tuple(f"p_{k}" for k in HORIZONS_S) + ("p_ref",)
_BO_RE = re.compile(r"\(\s*BO\s*(\d)\s*\)", re.I)


def parse_iso(ts: Optional[str]) -> Optional[int]:
    if not ts:
        return None
    try:
        return int(datetime.fromisoformat(str(ts).replace("Z", "+00:00")).astimezone(timezone.utc).timestamp())
    except ValueError:
        return None


# ---------------------------------------------------------------------- coleta

def list_closed_events(client: PolymarketClient, pages: int = 10, page_size: int = 100) -> List[Dict[str, Any]]:
    if pages > 20:
        out: List[Dict[str, Any]] = []
        cursor: Optional[str] = None
        for _ in range(pages):
            params: Dict[str, Any] = {"tag_id": DOTA2_TAG_ID, "closed": "true", "limit": page_size}
            if cursor:
                params["after_cursor"] = cursor
            resp = client.session.get(f"{client.gamma_url}/events/keyset", params=params, timeout=client.timeout)
            resp.raise_for_status()
            payload = resp.json() or {}
            batch = payload.get("events") or []
            out.extend(batch)
            cursor = payload.get("next_cursor")
            if not cursor or not batch:
                break
        out.sort(key=lambda e: str(e.get("startTime") or ""), reverse=True)
        return out

    out = []
    for page in range(pages):
        resp = client.session.get(
            f"{client.gamma_url}/events",
            params={"tag_id": DOTA2_TAG_ID, "closed": "true", "order": "startTime", "ascending": "false",
                    "limit": page_size, "offset": page * page_size},
            timeout=client.timeout,
        )
        resp.raise_for_status()
        batch = resp.json() or []
        out.extend(batch)
        if len(batch) < page_size:
            break
    return out


def fetch_price_history(client: PolymarketClient, token_id: str, start_ts: int, end_ts: int, fidelity: int = 1) -> List[Dict[str, float]]:
    for attempt in range(3):
        try:
            resp = client.session.get(
                f"{client.clob_url}/prices-history",
                params={"market": token_id, "startTs": int(start_ts), "endTs": int(end_ts), "fidelity": fidelity},
                timeout=max(client.timeout, 25),
            )
            resp.raise_for_status()
            return [{"t": int(h["t"]), "p": float(h["p"])} for h in (resp.json() or {}).get("history", [])]
        except requests.RequestException:
            if attempt == 2:
                return []
            time.sleep(1.0 * (attempt + 1))
    return []


def merge_histories(*histories: Sequence[Dict[str, float]]) -> List[Dict[str, float]]:
    """Une históricos de resoluções diferentes, ordenado por tempo (o último informado vence empates)."""
    by_t: Dict[int, float] = {}
    for hist in histories:
        for h in hist or []:
            by_t[int(h["t"])] = float(h["p"])
    return [{"t": t, "p": by_t[t]} for t in sorted(by_t)]


def fetch_price_history_window(
    client: PolymarketClient,
    token_id: str,
    start_ts: int,
    end_ts: int,
    fine_from_ts: Optional[int] = None,
) -> List[Dict[str, float]]:
    """Histórico grosso (10 min) até ``fine_from_ts`` e fino (1 min) depois.

    Consultas de 1 minuto em janelas longas tendem a ser recusadas/truncadas pela API.
    """
    if fine_from_ts is None or fine_from_ts <= start_ts:
        return fetch_price_history(client, token_id, start_ts, end_ts, fidelity=1)
    coarse = fetch_price_history(client, token_id, start_ts, fine_from_ts, fidelity=10)
    fine = fetch_price_history(client, token_id, fine_from_ts, end_ts, fidelity=1)
    return merge_histories(coarse, fine)


def price_at(history: Sequence[Dict[str, float]], ts: int) -> Optional[float]:
    """Último preço negociado até ``ts`` (inclusive)."""
    best = None
    for h in history:
        if h["t"] <= ts:
            best = h["p"]
        else:
            break
    return best


def decided_at(
    history: Sequence[Dict[str, float]],
    low: float = 1 - DECIDED,
    high: float = DECIDED,
    after_ts: Optional[int] = None,
) -> Optional[int]:
    for h in history:
        if after_ts is not None and h["t"] < after_ts:
            continue
        if h["p"] >= high or h["p"] <= low:
            return h["t"]
    return None


def parse_best_of(title: str, n_map_markets: int = 0) -> Optional[int]:
    m = _BO_RE.search(title or "")
    if m:
        return int(m.group(1))
    return n_map_markets or None


def estimate_horn(decided_ts: Optional[float], duration: Optional[float]) -> Optional[int]:
    """Horn ≈ instante em que o mercado decidiu − duração do jogo (o Ancient cai no fim).

    Se o preço cruzar o limiar antes do fim (GG antecipado), o horn estimado fica cedo demais;
    por isso o preço "no horn" é tomado com margem (``HORN_MARGIN_S``) e há análise de sensibilidade.
    """
    try:
        d, dur = float(decided_ts), float(duration)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(d) or not np.isfinite(dur) or dur <= 0:
        return None
    return int(d - dur)


def build_market_rows(
    events: Sequence[Dict[str, Any]],
    history_fn: Callable[[str, int, int], List[Dict[str, float]]],
    pre_game_offset_s: int = 120,
    history_cache: Optional[Dict[str, List[Dict[str, float]]]] = None,
) -> pd.DataFrame:
    """Uma linha por mapa: preço pré-jogo do outcome[0], trajetória, vencedor e metadados.

    ``history_cache`` (opcional) recebe ``token_id → histórico`` para os cálculos que dependem da
    partida associada (preço antes do draft e perto do horn).
    """
    rows = []
    for raw in events:
        ev = PolymarketClient.parse_event_payload(raw)
        start = parse_iso(ev.start_time)
        maps = sorted((m for m in ev.markets if m.market_type == "map_winner" and m.game_number and len(m.token_ids) == 2),
                      key=lambda m: m.game_number)
        if start is None or not maps:
            continue
        best_of = parse_best_of(ev.title, len(maps))
        prev_decided: Optional[int] = None
        for m in maps:
            winner_idx = next((i for i, p in enumerate(m.outcome_prices) if p >= 0.99), None)
            hist = history_fn(m.token_ids[0], start - HISTORY_BEFORE_S, start + HISTORY_AFTER_S)
            if history_cache is not None:
                history_cache[m.token_ids[0]] = hist
            if m.game_number == 1:
                ref_ts = start
            elif prev_decided is not None:
                ref_ts = prev_decided + pre_game_offset_s
            else:
                ref_ts = None
            p0 = price_at(hist, ref_ts) if (hist and ref_ts is not None) else None
            decided = decided_at(hist, after_ts=start) if hist else None
            decided_strict = decided_at(hist, 1 - DECIDED_STRICT, DECIDED_STRICT, after_ts=start) if hist else None
            prev_decided = decided
            if winner_idx is None or p0 is None:
                continue
            rec = {
                "event_id": ev.event_id,
                "market_id": m.market_id,
                "token_a": m.token_ids[0],
                "title": ev.title,
                "event_start": start,
                "ref_ts": ref_ts,
                "game_number": m.game_number,
                "best_of": best_of,
                "team_a": m.outcomes[0],
                "team_b": m.outcomes[1],
                "p_a": p0,
                "p_ref": p0,
                "p_open": hist[0]["p"] if hist else None,
                "decided_ts": decided,
                "decided_ts_strict": decided_strict,
                "volume_usd": m.volume_usd,
                "liquidity_usd": m.liquidity_usd,
                "a_won": int(winner_idx == 0),
                "unplayed_suspect": abs(m.outcome_prices[0] - 0.5) < 0.02,
            }
            for name, offset in HORIZONS_S.items():
                rec[f"p_{name}"] = price_at(hist, start - offset) if hist else None
            rows.append(rec)
    return pd.DataFrame(rows)


def build_series_rows(
    events: Sequence[Dict[str, Any]],
    history_fn: Callable[[str, int, int], List[Dict[str, float]]],
    map_rows: pd.DataFrame,
) -> pd.DataFrame:
    """Uma linha por evento com mercado de série: preço da série e do mapa 1 na mesma orientação (E7)."""
    if map_rows is None or map_rows.empty:
        return pd.DataFrame()
    g1 = map_rows[map_rows["game_number"] == 1].drop_duplicates("event_id").set_index("event_id")
    out = []
    for raw in events:
        ev = PolymarketClient.parse_event_payload(raw)
        if ev.event_id not in g1.index:
            continue
        start = parse_iso(ev.start_time)
        series = next((m for m in ev.markets if m.market_type == "series_winner" and len(m.token_ids) == 2
                       and len(m.outcomes) >= 2), None)
        if start is None or series is None:
            continue
        winner_idx = next((i for i, p in enumerate(series.outcome_prices) if p >= 0.99), None)
        if winner_idx is None:
            continue
        m1 = g1.loc[ev.event_id]
        if normalize_team_name(series.outcomes[0]) == normalize_team_name(m1["team_a"]) or (
            teams_match(series.outcomes[0], m1["team_a"]) and not teams_match(series.outcomes[0], m1["team_b"])
        ):
            flip = False
        elif teams_match(series.outcomes[0], m1["team_b"]):
            flip = True
        else:
            continue
        hist = history_fn(series.token_ids[0], start - HISTORY_BEFORE_S, start + HISTORY_AFTER_S)
        rec = {
            "event_id": ev.event_id,
            "title": ev.title,
            "event_start": start,
            "best_of": parse_best_of(ev.title, int(m1.get("best_of") or 0)),
            "team_a": m1["team_a"],
            "team_b": m1["team_b"],
            "series_a_won": int((winner_idx == 0) != flip),
            "series_volume_usd": series.volume_usd,
        }
        for name in ("t0", "h6"):
            ps = price_at(hist, start - HORIZONS_S[name]) if hist else None
            rec[f"p_series_{name}"] = None if ps is None else (1.0 - ps if flip else ps)
            rec[f"p_map1_{name}"] = m1.get(f"p_{name}")
        out.append(rec)
    return pd.DataFrame(out)


def add_draft_prices(
    joined: pd.DataFrame,
    history_cache: Dict[str, List[Dict[str, float]]],
    horn_margin_s: int = HORN_MARGIN_S,
    sensitivity_s: Sequence[int] = HORN_SENSITIVITY_S,
) -> pd.DataFrame:
    """Preço antes do draft e perto do horn (também na ótica do Radiant), via histórico em cache (E4)."""
    if joined.empty:
        return joined
    joined = joined.copy()
    cols: Dict[str, List[Optional[float]]] = {"horn_est": [], "draft_window_s": [], "p_pre_draft": [], "p_horn": []}
    for m in sensitivity_s:
        cols[f"p_horn_m{m}"] = []
    for _, r in joined.iterrows():
        hist = history_cache.get(str(r.get("token_a"))) or []
        decided = r.get("decided_ts_strict")
        if decided is None or not np.isfinite(float(decided)):
            decided = r.get("decided_ts")
        horn = estimate_horn(decided, r.get("duration"))
        st = r.get("start_time")
        st = None if st is None or not np.isfinite(float(st)) else int(st)
        cols["horn_est"].append(horn)
        cols["draft_window_s"].append(None if horn is None or st is None else float(horn - st))
        cols["p_pre_draft"].append(price_at(hist, st - PRE_DRAFT_OFFSET_S) if (hist and st is not None) else None)
        cols["p_horn"].append(price_at(hist, horn + horn_margin_s) if (hist and horn is not None) else None)
        for m in sensitivity_s:
            cols[f"p_horn_m{m}"].append(price_at(hist, horn + m) if (hist and horn is not None) else None)
    for k, v in cols.items():
        joined[k] = v
    a_rad = joined["a_is_radiant"].astype(bool).values
    for c in ["p_pre_draft", "p_horn"] + [f"p_horn_m{m}" for m in sensitivity_s]:
        vals = pd.to_numeric(joined[c], errors="coerce").values
        joined["pr_" + c[2:]] = np.where(a_rad, vals, 1.0 - vals)
    return joined


# ------------------------------------------------------------------ associação

def _build_series_finder(
    matches: Sequence[Dict[str, Any]],
    team_names: Dict[int, str],
    window_s: int = MATCH_WINDOW_S,
):
    by_pair: Dict[frozenset, List[Dict[str, Any]]] = {}
    for m in matches:
        rt, dt = m.get("radiant_team_id"), m.get("dire_team_id")
        if rt and dt:
            by_pair.setdefault(frozenset((rt, dt)), []).append(m)
    norm_teams = [(tid, tn, normalize_team_name(tn)) for tid, tn in team_names.items() if tn]

    def find_team(name: str) -> List[int]:
        norm = normalize_team_name(name)
        return [tid for tid, tn, n_tn in norm_teams if n_tn == norm or teams_match(tn, name)]

    def find_series(team_a: str, team_b: str, event_start: int):
        for ta in find_team(team_a):
            for tb in find_team(team_b):
                games = [m for m in by_pair.get(frozenset((ta, tb)), [])
                         if abs(int(m["start_time"]) - int(event_start)) <= window_s]
                if games:
                    return ta, tb, sorted(games, key=lambda g: g["start_time"])
        return None

    return find_series


def join_with_matches(
    rows: pd.DataFrame,
    matches: Sequence[Dict[str, Any]],
    team_names: Dict[int, str],
    window_s: int = MATCH_WINDOW_S,
) -> pd.DataFrame:
    """Associa cada mapa à partida do banco dos mesmos times, na mesma ordem dentro da série."""
    if rows.empty:
        return rows
    find_series = _build_series_finder(matches, team_names, window_s=window_s)

    out = []
    for _, grp in rows.groupby("event_id"):
        grp = grp.sort_values("game_number")
        first = grp.iloc[0]
        series = find_series(first["team_a"], first["team_b"], int(first["event_start"]))
        if not series:
            continue
        ta, _, games = series
        for _, r in grp.iterrows():
            k = int(r["game_number"]) - 1
            if k >= len(games):
                continue
            g = games[k]
            a_is_rad = g["radiant_team_id"] == ta
            rec = r.to_dict()
            rec.update({
                "match_id": g["match_id"],
                "start_time": g["start_time"],
                "duration": g.get("duration"),
                "a_is_radiant": bool(a_is_rad),
                "p_market": float(r["p_a"]) if a_is_rad else 1.0 - float(r["p_a"]),
                "y": 1.0 if g["radiant_win"] else 0.0,
                "outcome_consistent": bool((r["a_won"] == 1) == (g["radiant_win"] == a_is_rad)),
            })
            # Trajetória na ótica do Radiant (pr_open, pr_h24, ..., pr_t0, pr_ref)
            for col in PRICE_COLS:
                v = r.get(col)
                try:
                    v = float(v)
                except (TypeError, ValueError):
                    v = float("nan")
                rec["pr_" + col[2:]] = (v if a_is_rad else 1.0 - v) if np.isfinite(v) else None
            out.append(rec)
    return pd.DataFrame(out)


def load_team_names(path: Optional[str] = None) -> Dict[int, str]:
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return {int(k): v for k, v in json.load(f).items()}
    from src.opendota.client import OpenDotaClient

    names: Dict[int, str] = {}
    for t in OpenDotaClient().get("/teams") or []:
        if t.get("team_id") and t.get("name"):
            names[int(t["team_id"])] = t["name"]
    if path:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(names, f)
    return names


def main():
    from src.features.pro_dataset import load_pro_matches
    from src.model.market_residual import fit_market_blend, save_blend
    from src.model.walk_forward import oos_predictions_multi

    parser = argparse.ArgumentParser(description="Backtest histórico modelo × Polymarket (Fase 4 + pesquisa E1–E9)")
    parser.add_argument("--pages", type=int, default=30)
    parser.add_argument("--since", default=None, help="Ignora eventos antes desta data (YYYY-MM-DD)")
    parser.add_argument("--team-names", default=os.path.join("data", "team_names.json"))
    parser.add_argument("--out-dir", default="reports")
    parser.add_argument("--with-hero-pairs", action="store_true", help="Também calcula p_model_pairs (E9)")
    parser.add_argument("--write-blend", action="store_true", help="Grava models/market_blend.json (só opera se passar no teste)")
    args = parser.parse_args()

    client = PolymarketClient()
    matches = load_pro_matches()
    team_names = load_team_names(args.team_names)
    find_series = _build_series_finder(matches, team_names)
    since_ts = parse_iso(f"{args.since}T00:00:00Z") if args.since else None

    events = list_closed_events(client, pages=args.pages)
    candidate_events = []
    for raw in events:
        ev = PolymarketClient.parse_event_payload(raw)
        start = parse_iso(ev.start_time)
        if start is None or (since_ts is not None and start < since_ts):
            continue
        maps = [m for m in ev.markets if m.market_type == "map_winner" and m.game_number and len(m.token_ids) == 2 and len(m.outcomes) >= 2]
        if maps and find_series(maps[0].outcomes[0], maps[0].outcomes[1], start):
            candidate_events.append(raw)
    print(f"Eventos encerrados: {len(events)} | com candidato no banco: {len(candidate_events)}", flush=True)

    def history_fn(tok: str, s: int, e: int) -> List[Dict[str, float]]:
        return fetch_price_history_window(client, tok, s, e, fine_from_ts=e - HISTORY_AFTER_S - FINE_BEFORE_S)

    cache: Dict[str, List[Dict[str, float]]] = {}
    rows = build_market_rows(candidate_events, history_fn, history_cache=cache)
    print(f"Mapas com preço pré-jogo: {len(rows)}", flush=True)
    series_rows = build_series_rows(candidate_events, history_fn, rows)
    print(f"Eventos com mercado de série: {len(series_rows)}", flush=True)

    joined = join_with_matches(rows, matches, team_names)
    print(f"Mapas associados a partidas do banco: {len(joined)}", flush=True)
    if joined.empty:
        return
    joined = joined[joined["outcome_consistent"] & ~joined["unplayed_suspect"]]
    joined = add_draft_prices(joined, cache)

    models = ["pro_lr_full", "pro_lr_predraft"] + (["pro_lr_pairs"] if args.with_hero_pairs else [])
    preds = oos_predictions_multi(matches, models=models)
    col_for = {"pro_lr_full": "p_model", "pro_lr_predraft": "p_model_predraft", "pro_lr_pairs": "p_model_pairs"}
    ids = [m["match_id"] for m in matches]
    for name, p in preds.items():
        joined[col_for[name]] = joined["match_id"].map(dict(zip(ids, p)))
    joined = joined.dropna(subset=["p_model"]).sort_values("start_time")

    os.makedirs(args.out_dir, exist_ok=True)
    joined.to_csv(os.path.join(args.out_dir, "market_model_pairs.csv"), index=False)
    if not series_rows.empty:
        series_rows.to_csv(os.path.join(args.out_dir, "series_pairs.csv"), index=False)
    print(f"Pares gravados: {len(joined)} mapas | {len(series_rows)} séries", flush=True)
    result = fit_market_blend(joined["p_market"], joined["p_model"], joined["y"], groups=joined["event_id"])
    with open(os.path.join(args.out_dir, "market_blend_backtest.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    if args.write_blend:
        save_blend(result)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
