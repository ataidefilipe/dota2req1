"""Backtest histórico modelo × Polymarket (Fase 4).

1. Lista eventos de Dota 2 já encerrados na Gamma API (tag oficial) e seus mercados de mapa.
2. Para cada mapa, busca o histórico de preços no CLOB (``/prices-history``) e toma o preço
   PRÉ-JOGO: início do evento para o mapa 1; para o mapa k>1, o instante em que o mapa k−1 foi
   decidido (preço ≥ 0.97), i.e. durante o intervalo/draft do mapa seguinte.
3. Associa cada mapa a uma partida do banco (nomes dos times + janela de tempo + ordem na série).
4. Calcula a previsão do modelo pro estritamente fora da amostra (walk-forward mensal) e ajusta o
   modelo residual ``logit p = a·logit p_mkt + b·logit p_model + c`` (``src/model/market_residual``).

Requer rede liberada para gamma-api.polymarket.com, clob.polymarket.com e api.opendota.com.

Uso:
    python scripts/backtest_polymarket_history.py --pages 20 [--write-blend]
"""

import argparse
from datetime import datetime, timezone
import json
import os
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
MATCH_WINDOW_S = 8 * 3600


def parse_iso(ts: Optional[str]) -> Optional[int]:
    if not ts:
        return None
    try:
        return int(datetime.fromisoformat(str(ts).replace("Z", "+00:00")).astimezone(timezone.utc).timestamp())
    except ValueError:
        return None


# ---------------------------------------------------------------------- coleta

def list_closed_events(client: PolymarketClient, pages: int = 10, page_size: int = 100) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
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


def price_at(history: Sequence[Dict[str, float]], ts: int) -> Optional[float]:
    """Último preço negociado até ``ts`` (inclusive)."""
    best = None
    for h in history:
        if h["t"] <= ts:
            best = h["p"]
        else:
            break
    return best


def decided_at(history: Sequence[Dict[str, float]], low: float = 1 - DECIDED, high: float = DECIDED) -> Optional[int]:
    for h in history:
        if h["p"] >= high or h["p"] <= low:
            return h["t"]
    return None


def build_market_rows(
    events: Sequence[Dict[str, Any]],
    history_fn: Callable[[str, int, int], List[Dict[str, float]]],
    pre_game_offset_s: int = 120,
) -> pd.DataFrame:
    """Uma linha por mapa: preço pré-jogo do outcome[0], vencedor e metadados."""
    rows = []
    for raw in events:
        ev = PolymarketClient.parse_event_payload(raw)
        start = parse_iso(ev.start_time)
        maps = sorted((m for m in ev.markets if m.market_type == "map_winner" and m.game_number and len(m.token_ids) == 2),
                      key=lambda m: m.game_number)
        if start is None or not maps:
            continue
        prev_decided: Optional[int] = None
        for m in maps:
            winner_idx = next((i for i, p in enumerate(m.outcome_prices) if p >= 0.99), None)
            hist = history_fn(m.token_ids[0], start - 3600, start + 8 * 3600)
            if m.game_number == 1:
                ref_ts = start
            elif prev_decided is not None:
                ref_ts = prev_decided + pre_game_offset_s
            else:
                ref_ts = None
            p0 = price_at(hist, ref_ts) if (hist and ref_ts is not None) else None
            prev_decided = decided_at(hist)
            if winner_idx is None or p0 is None:
                continue
            rows.append({
                "event_id": ev.event_id,
                "market_id": m.market_id,
                "title": ev.title,
                "event_start": start,
                "ref_ts": ref_ts,
                "game_number": m.game_number,
                "team_a": m.outcomes[0],
                "team_b": m.outcomes[1],
                "p_a": p0,
                "a_won": int(winner_idx == 0),
                "unplayed_suspect": abs(m.outcome_prices[0] - 0.5) < 0.02,
            })
    return pd.DataFrame(rows)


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
                "p_market": float(r["p_a"]) if a_is_rad else 1.0 - float(r["p_a"]),
                "y": 1.0 if g["radiant_win"] else 0.0,
                "outcome_consistent": bool((r["a_won"] == 1) == (g["radiant_win"] == a_is_rad)),
            })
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
    from src.model.walk_forward import oos_predictions

    parser = argparse.ArgumentParser(description="Backtest histórico modelo × Polymarket (Fase 4)")
    parser.add_argument("--pages", type=int, default=10)
    parser.add_argument("--team-names", default=os.path.join("data", "team_names.json"))
    parser.add_argument("--out-dir", default="reports")
    parser.add_argument("--write-blend", action="store_true", help="Grava models/market_blend.json (só opera se passar no teste)")
    args = parser.parse_args()

    client = PolymarketClient()
    matches = load_pro_matches()
    team_names = load_team_names(args.team_names)
    find_series = _build_series_finder(matches, team_names)

    events = list_closed_events(client, pages=args.pages)
    candidate_events = []
    for raw in events:
        ev = PolymarketClient.parse_event_payload(raw)
        start = parse_iso(ev.start_time)
        maps = [m for m in ev.markets if m.market_type == "map_winner" and m.game_number and len(m.token_ids) == 2 and len(m.outcomes) >= 2]
        if start is not None and maps and find_series(maps[0].outcomes[0], maps[0].outcomes[1], start):
            candidate_events.append(raw)
    print(f"Eventos encerrados: {len(events)} | com candidato no banco: {len(candidate_events)}", flush=True)

    rows = build_market_rows(candidate_events, lambda tok, s, e: fetch_price_history(client, tok, s, e))
    print(f"Mapas com preço pré-jogo: {len(rows)}", flush=True)

    joined = join_with_matches(rows, matches, team_names)
    print(f"Mapas associados a partidas do banco: {len(joined)}", flush=True)
    if joined.empty:
        return
    joined = joined[joined["outcome_consistent"] & ~joined["unplayed_suspect"]]
    preds = oos_predictions(matches, model="pro_lr_full")
    p_by_id = {m["match_id"]: p for m, p in zip(matches, preds)}
    joined["p_model"] = joined["match_id"].map(p_by_id)
    joined = joined.dropna(subset=["p_model"]).sort_values("start_time")

    os.makedirs(args.out_dir, exist_ok=True)
    joined.to_csv(os.path.join(args.out_dir, "market_model_pairs.csv"), index=False)
    result = fit_market_blend(joined["p_market"], joined["p_model"], joined["y"])
    with open(os.path.join(args.out_dir, "market_blend_backtest.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    if args.write_blend:
        save_blend(result)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
