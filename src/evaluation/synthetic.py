"""Gerador sintético de cenário pro de Dota 2 + preços de mercado (para avaliar as fases sem rede).

NÃO substitui dados reais: serve para verificar que cada componente se comporta como esperado
quando o sinal existe (e que as travas funcionam quando não existe). O processo gerador tem:

* times em 3 tiers (premium/professional/amateur) com força latente que deriva no tempo;
* 5 jogadores por time com habilidade própria; trocas de elenco e stand-ins ocasionais;
* heróis com força por patch (meta) e heróis "assinatura" por jogador (comfort picks);
* séries BO1/BO3/BO5 no mesmo dia; pequeno efeito de momentum dentro da série;
* duração dependente da margem: favoritos fortes vencem rápido (o filtro de 30 min remove
  justamente esses jogos);
* preço de mercado = probabilidade verdadeira com ruído (mercado bom, mas imperfeito).

Saída: lista de dicts no mesmo formato de ``load_pro_matches`` + ``true_prob`` e ``p_market``.
"""

from typing import Any, Dict, List, Optional

import numpy as np

TIERS = (("premium", 1.0, 16), ("professional", 0.3, 24), ("amateur", -0.6, 30))
N_HEROES = 124
PATCH_DAYS = 75
DAY = 86400


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def generate_pro_scene(
    n_days: int = 540,
    matches_per_day: float = 14.0,
    seed: int = 7,
    start_ts: int = 1_700_000_000,
    hero_meta_sd: float = 0.12,
    comfort_bonus: float = 0.25,
    team_drift_sd: float = 0.02,
    market_noise_sd: float = 0.30,
    momentum: float = 0.10,
    with_details: bool = False,
) -> List[Dict[str, Any]]:
    """``with_details`` (fase Q) acrescenta ``detail`` e ``player_stats`` no formato de ``load_pro_matches``.

    Usa um gerador aleatório separado, então as partidas, os drafts e os resultados são os mesmos com ou sem
    detalhes. Posições: o jogador i do elenco joga na posição i+1; o ouro aos 10 min depende da habilidade do
    jogador e da meta do herói (sinal para rotas), e as margens dependem da diferença de força.
    """
    rng = np.random.default_rng(seed)
    drng = np.random.default_rng(seed + 101) if with_details else None
    next_account = [100_000]

    def new_player(tier_mean: float) -> Dict[str, Any]:
        next_account[0] += 1
        return {
            "id": next_account[0],
            "skill": rng.normal(0, 0.15),
            "signature": set(int(h) for h in rng.choice(np.arange(1, N_HEROES + 1), 4, replace=False)),
        }

    teams: List[Dict[str, Any]] = []
    tid = 1000
    for tier, mean, count in TIERS:
        for _ in range(count):
            tid += 1
            teams.append({
                "id": tid,
                "tier": tier,
                "strength": rng.normal(mean, 0.35),
                "players": [new_player(mean) for _ in range(5)],
            })
    by_tier = {t: [x for x in teams if x["tier"] == t] for t, _, _ in TIERS}
    region_of = {t["id"]: int(drng.integers(1, 4)) for t in teams} if with_details else {}
    leagues = {"premium": 9001, "professional": 9002, "amateur": 9003}

    hero_meta: Dict[int, np.ndarray] = {}
    matches: List[Dict[str, Any]] = []
    match_id = 7_000_000_000
    series_id = 500_000

    def team_logit(team: Dict[str, Any], lineup: List[Dict[str, Any]], heroes: List[int], patch: int) -> float:
        meta = hero_meta[patch]
        z = team["strength"] + float(np.mean([p["skill"] for p in lineup]))
        z += float(sum(meta[h] for h in heroes))
        z += comfort_bonus * sum(1 for p, h in zip(lineup, heroes) if h in p["signature"]) / 5.0
        return z

    def draft(lineups, patch):
        meta = hero_meta[patch]
        taken: set = set()
        bans: List[List[int]] = [[], []]
        picks: List[List[int]] = [[], []]
        # 7 bans por time, depois picks alternados; times preferem heróis fortes no meta e assinaturas
        for side in (0, 1):
            pool = [h for h in np.argsort(-meta[1:])[:30] + 1 if h not in taken]
            for h in rng.choice(pool, 7, replace=False):
                bans[side].append(int(h))
                taken.add(int(h))
        order = [0, 1, 1, 0, 0, 1, 1, 0, 0, 1]
        for side in order:
            player = lineups[side][len(picks[side])]
            sig = [h for h in player["signature"] if h not in taken]
            if sig and rng.random() < 0.45:
                h = int(rng.choice(sig))
            else:
                cand = [h for h in range(1, N_HEROES + 1) if h not in taken]
                w = np.exp(4.0 * meta[cand])
                h = int(rng.choice(cand, p=w / w.sum()))
            picks[side].append(h)
            taken.add(h)
        events = []
        k = 0
        for side in (0, 1):
            for h in bans[side]:
                events.append((k, False, side, h))
                k += 1
        counters = [0, 0]
        for side in order:
            events.append((k, True, side, picks[side][counters[side]]))
            counters[side] += 1
            k += 1
        return picks, bans, events

    for day in range(n_days):
        patch = day // PATCH_DAYS + 50
        if patch not in hero_meta:
            meta = np.zeros(N_HEROES + 1)
            meta[1:] = rng.normal(0, hero_meta_sd, N_HEROES)
            hero_meta[patch] = meta
        for t in teams:
            t["strength"] += rng.normal(0, team_drift_sd)
            if rng.random() < 0.004:  # troca de elenco permanente
                i = int(rng.integers(0, 5))
                t["players"][i] = new_player(0)
        n_series = rng.poisson(matches_per_day / 2.2)
        for _ in range(n_series):
            tier = rng.choice(["premium", "professional", "amateur"], p=[0.35, 0.40, 0.25])
            pool = by_tier[tier] + (by_tier["professional"] if tier == "premium" and rng.random() < 0.3 else [])
            a, b = rng.choice(len(pool), 2, replace=False)
            ta, tb = pool[a], pool[b]
            if ta["id"] == tb["id"]:
                continue
            bo = int(rng.choice([1, 3, 5], p=[0.2, 0.7, 0.1]))
            series_id += 1
            wins = {ta["id"]: 0, tb["id"]: 0}
            last_winner: Optional[int] = None
            ts = start_ts + day * DAY + int(rng.integers(0, 14 * 3600))
            game = 0
            while max(wins.values()) < (bo // 2 + 1):
                game += 1
                rad, dire = (ta, tb) if rng.random() < 0.5 else (tb, ta)
                lineups = []
                for t in (rad, dire):
                    lu = list(t["players"])
                    if rng.random() < 0.04:  # stand-in pontual
                        lu[int(rng.integers(0, 5))] = new_player(0)
                    lineups.append(lu)
                picks, bans, events = draft(lineups, patch)
                z = team_logit(rad, lineups[0], picks[0], patch) - team_logit(dire, lineups[1], picks[1], patch)
                z += 0.08  # leve vantagem Radiant
                if last_winner is not None:
                    z += momentum if last_winner == rad["id"] else -momentum
                p_true = float(_sigmoid(z))
                rad_win = bool(rng.random() < p_true)
                margin = (z if rad_win else -z)
                duration = int(np.clip(rng.normal(2350 - 420 * margin, 420), 900, 4800))
                p_mkt = float(np.clip(_sigmoid(z + rng.normal(0, market_noise_sd)), 0.02, 0.98))
                match_id += 1
                winner = rad["id"] if rad_win else dire["id"]
                matches.append({
                    "match_id": match_id,
                    "start_time": ts,
                    "duration": duration,
                    "radiant_win": rad_win,
                    "dataset": "community" if tier == "amateur" else "pro",
                    "patch_id": patch,
                    "leagueid": leagues[tier],
                    "league_tier": tier,
                    "series_id": series_id,
                    "series_type": {1: 0, 3: 1, 5: 2}[bo],
                    "series_game_number": game,
                    "radiant_team_id": rad["id"],
                    "dire_team_id": dire["id"],
                    "rad_heroes": picks[0],
                    "dire_heroes": picks[1],
                    "rad_bans": bans[0],
                    "dire_bans": bans[1],
                    "draft": events,
                    "rad_account_ids": [p["id"] for p in lineups[0]],
                    "dire_account_ids": [p["id"] for p in lineups[1]],
                    "rad_hero_by_account": {p["id"]: h for p, h in zip(lineups[0], picks[0])},
                    "dire_hero_by_account": {p["id"]: h for p, h in zip(lineups[1], picks[1])},
                    "true_prob": p_true,
                    "p_market": p_mkt,
                })
                if with_details:
                    det, pst = _synthetic_details(drng, match_id, z, rad_win, lineups, picks, hero_meta[patch],
                                                  10 * region_of[rad["id"]] + 1)
                    matches[-1]["detail"] = det
                    matches[-1]["player_stats"] = pst
                wins[winner] += 1
                last_winner = winner
                ts += int(duration + 900)
    matches.sort(key=lambda m: (m["start_time"], m["match_id"]))
    return matches


_POS_GPM = (640.0, 600.0, 520.0, 330.0, 270.0)
_POS_LANE_ROLE = (1, 2, 3, 3, 1)


def _synthetic_details(drng, match_id: int, z: float, rad_win: bool, lineups, picks, meta, cluster: int):
    """Detalhes sintéticos de uma partida (8% sem parse, como na vida real)."""
    if drng.random() < 0.08:
        return {"match_id": match_id, "parsed": 0, "cluster": cluster}, []
    sign = 1.0 if rad_win else -1.0
    detail = {
        "match_id": match_id, "parsed": 1, "parse_version": 21, "cluster": cluster,
        "gold_adv_10": float(900 * z + drng.normal(0, 1500)),
        "gold_adv_20": float(2500 * z + drng.normal(0, 3500)),
        "gold_adv_end": float(sign * 8000 + 2000 * z + drng.normal(0, 3000)),
        "xp_adv_10": float(800 * z + drng.normal(0, 1500)),
        "xp_adv_20": float(2200 * z + drng.normal(0, 3500)),
        "radiant_score": int(drng.poisson(max(1.0, 22 + 4 * z + (6 if rad_win else 0)))),
        "dire_score": int(drng.poisson(max(1.0, 22 - 4 * z + (0 if rad_win else 6)))),
        "first_blood_time": int(drng.integers(30, 300)),
    }
    stats = []
    for side in (0, 1):
        sz = z if side == 0 else -z
        for i, (p, h) in enumerate(zip(lineups[side], picks[side])):
            core = i < 3
            stats.append({
                "match_id": match_id, "player_slot": i if side == 0 else 128 + i, "account_id": p["id"], "hero_id": int(h),
                "is_radiant": side == 0,
                "gold_per_min": float(_POS_GPM[i] + 60 * sz + 150 * p["skill"] + drng.normal(0, 40)),
                "xp_per_min": float(_POS_GPM[i] * 1.1 + 50 * sz + drng.normal(0, 40)),
                "gold_10": float(_POS_GPM[i] * 4.5 + 300 * sz + 600 * p["skill"] + 1500 * meta[h] + drng.normal(0, 250)),
                "lh_10": float(max(0, (60 if core else 10) + 10 * p["skill"] + drng.normal(0, 8))),
                "kills": int(drng.poisson(max(0.2, (6 if core else 3) + 2 * sz))),
                "deaths": int(drng.poisson(max(0.2, 5 - 2 * sz))),
                "assists": int(drng.poisson(max(0.2, (8 if core else 13) + 2 * sz))),
                "lane_role": _POS_LANE_ROLE[i], "is_roaming": int(i == 3 and drng.random() < 0.15),
                "last_hits": None, "denies": None, "hero_damage": None, "tower_damage": None, "hero_healing": None,
                "xp_10": None, "lane": None, "obs_placed": None, "sen_placed": None,
            })
    return detail, stats
