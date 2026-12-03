"""Features densas para partidas profissionais (Fase 3), todas estritamente past-only.

Substitui as features derivadas de pubs (sinergias de Ranked AP, curvas de duração globais,
atributos estáticos, MMR/rank) por sinais relevantes no cenário pro:

* Glicko de time e de roster com incerteza e prior por tier (``ratings.GlickoTracker``);
* proficiência jogador×herói (jogos e win rate com shrinkage) — "comfort/signature picks";
* meta pro do patch: win rate com shrinkage e taxa de contestação (pick+ban) por herói;
* contexto de série: placar da série e vencedor do jogo anterior (orientados ao Radiant);
* ordem do draft (first/last pick) — opcional, pois os provedores ao vivo não a informam;
* codificação simétrica de heróis (+1 Radiant, −1 Dire), uma coluna por herói.

Todas as features densas são antissimétricas: trocar Radiant e Dire inverte o sinal.
"""

from collections import defaultdict
import json
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .hero_pairs import HeroPairStats
from .ratings import GLICKO_FEATURE_NAMES, GlickoTracker

MAX_HERO_ID = 160

BASE_DENSE_FEATURES = GLICKO_FEATURE_NAMES + (
    "hero_comfort_diff",
    "hero_player_wr_diff",
    "meta_wr_diff",
    "meta_contest_diff",
    "series_score_diff",
    "series_prev_winner",
)
DRAFT_ORDER_FEATURES = ("first_pick_side", "last_pick_side")
HERO_PAIR_FEATURES = ("hero_synergy_diff", "hero_counter_diff")

# Features conhecidas ANTES do draft (E1/E4): ratings de time/roster e contexto de série.
# Assume a escalação conhecida (anunciada) — stand-ins de última hora são justamente o E3.
PREDRAFT_FEATURES = GLICKO_FEATURE_NAMES + ("series_score_diff", "series_prev_winner")
PREDRAFT_FEATURE_IDX = tuple(BASE_DENSE_FEATURES.index(n) for n in PREDRAFT_FEATURES)


def _ids(values: Optional[Sequence[Any]]) -> List[int]:
    out = []
    for v in values or []:
        try:
            iv = int(v)
        except (TypeError, ValueError):
            continue
        if iv > 0:
            out.append(iv)
    return out


class ProFeatureBuilder:
    def __init__(
        self,
        glicko: Optional[GlickoTracker] = None,
        use_draft_order: bool = False,
        player_hero_prior: float = 10.0,
        meta_prior: float = 20.0,
        include_datasets: Sequence[str] = ("pro", "community"),
        use_hero_pairs: bool = False,
        hero_pairs: Optional[HeroPairStats] = None,
    ):
        self.glicko = glicko or GlickoTracker()
        self.use_draft_order = bool(use_draft_order)
        self.player_hero_prior = float(player_hero_prior)
        self.meta_prior = float(meta_prior)
        self.include_datasets = tuple(include_datasets)
        self.use_hero_pairs = bool(use_hero_pairs)
        self.hero_pairs = hero_pairs or HeroPairStats()
        self.player_hero: Dict[Tuple[int, int], List[int]] = {}
        self.hero_meta: Dict[Tuple[int, int], List[int]] = {}
        self.patch_games: Dict[int, int] = defaultdict(int)
        self.series: Dict[int, Dict[str, Any]] = {}
        self.latest_patch: Optional[int] = None

    @property
    def dense_feature_names(self) -> Tuple[str, ...]:
        # Ordem fixa: base, (draft order), (pares de heróis) — o slice [:len(BASE)] é sempre a base
        return (BASE_DENSE_FEATURES
                + (DRAFT_ORDER_FEATURES if self.use_draft_order else ())
                + (HERO_PAIR_FEATURES if self.use_hero_pairs else ()))

    def reset(self) -> None:
        self.glicko.reset()
        self.hero_pairs.reset()
        self.player_hero.clear()
        self.hero_meta.clear()
        self.patch_games.clear()
        self.series.clear()
        self.latest_patch = None

    # ------------------------------------------------------------- componentes

    def _team_hero_comfort(self, heroes: Sequence[int], accounts: Sequence[int]) -> Tuple[float, float]:
        """Para cada herói, usa o jogador do time com mais jogos nele (atribuição sem precisar do par ao vivo)."""
        if not heroes:
            return 0.0, 0.0
        comforts, wrs = [], []
        k = self.player_hero_prior
        for h in heroes:
            best_n, best_w = 0, 0
            for a in accounts:
                n, w = self.player_hero.get((a, h), (0, 0))
                if n > best_n:
                    best_n, best_w = n, w
            comforts.append(math.log1p(best_n))
            wrs.append((best_w + 0.5 * k) / (best_n + k) - 0.5)
        return float(np.mean(comforts)), float(np.mean(wrs))

    def _team_meta(self, heroes: Sequence[int], patch: Optional[int]) -> Tuple[float, float]:
        if patch is None:
            patch = self.latest_patch
        games = max(1, self.patch_games.get(patch, 0)) if patch is not None else 1
        k = self.meta_prior
        wr, contest = 0.0, 0.0
        for h in heroes:
            picks, wins, bans = self.hero_meta.get((patch, h), (0, 0, 0)) if patch is not None else (0, 0, 0)
            wr += (wins + 0.5 * k) / (picks + k) - 0.5
            contest += (picks + bans) / games
        return wr, contest

    def _series_features(self, match: Dict[str, Any]) -> Tuple[float, float]:
        if match.get("series_score_diff") is not None or match.get("series_prev_winner") is not None:
            return float(match.get("series_score_diff") or 0.0), float(match.get("series_prev_winner") or 0.0)
        sid = match.get("series_id")
        rt, dt = match.get("radiant_team_id"), match.get("dire_team_id")
        if not sid or sid not in self.series or not rt or not dt:
            return 0.0, 0.0
        st = self.series[sid]
        wins = st.get("wins", {})
        diff = float(wins.get(str(rt), 0) - wins.get(str(dt), 0))
        last = st.get("last_winner")
        prev = 1.0 if str(last) == str(rt) else (-1.0 if str(last) == str(dt) else 0.0)
        return diff, prev

    @staticmethod
    def _draft_order(match: Dict[str, Any]) -> Tuple[float, float]:
        if match.get("first_pick_side") is not None:
            return float(match["first_pick_side"]), float(match.get("last_pick_side") or 0.0)
        picks = [e for e in (match.get("draft") or []) if e[1]]
        if len(picks) < 2:
            return 0.0, 0.0
        first = 1.0 if picks[0][2] == 0 else -1.0
        last = 1.0 if picks[-1][2] == 0 else -1.0
        return first, last

    # ---------------------------------------------------------------- transform

    def transform(self, match: Dict[str, Any], current_ts: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        rad_heroes = _ids(match.get("rad_heroes") or match.get("radiant_heroes"))
        dire_heroes = _ids(match.get("dire_heroes"))
        rad_accs = _ids(match.get("rad_account_ids"))
        dire_accs = _ids(match.get("dire_account_ids"))
        ts = current_ts if current_ts is not None else match.get("start_time")

        glicko = self.glicko.transform(
            radiant_team_id=match.get("radiant_team_id"),
            dire_team_id=match.get("dire_team_id"),
            rad_account_ids=rad_accs,
            dire_account_ids=dire_accs,
            current_ts=ts,
            league_tier=match.get("league_tier"),
            patch_id=match.get("patch_id"),
        )
        rc, rw = self._team_hero_comfort(rad_heroes, rad_accs)
        dc, dw = self._team_hero_comfort(dire_heroes, dire_accs)
        patch = match.get("patch_id")
        rmw, rmc = self._team_meta(rad_heroes, patch)
        dmw, dmc = self._team_meta(dire_heroes, patch)
        s_diff, s_prev = self._series_features(match)
        dense = list(glicko) + [rc - dc, rw - dw, rmw - dmw, rmc - dmc, s_diff, s_prev]
        if self.use_draft_order:
            dense.extend(self._draft_order(match))
        if self.use_hero_pairs:
            dense.extend(self.hero_pairs.features(rad_heroes, dire_heroes, ts))

        hero_vec = np.zeros(MAX_HERO_ID, dtype=np.float32)
        for h in rad_heroes:
            if h < MAX_HERO_ID:
                hero_vec[h] += 1.0
        for h in dire_heroes:
            if h < MAX_HERO_ID:
                hero_vec[h] -= 1.0
        return np.asarray(dense, dtype=np.float32), hero_vec

    # ------------------------------------------------------------------- update

    def update_match(self, match: Dict[str, Any]) -> None:
        dataset = match.get("dataset", "pro")
        if dataset not in self.include_datasets or match.get("radiant_win") is None:
            return
        rad_win = bool(match["radiant_win"])
        self.glicko.update_match(match)
        if self.use_hero_pairs:
            self.hero_pairs.update(_ids(match.get("rad_heroes")), _ids(match.get("dire_heroes")), rad_win,
                                   match.get("start_time"))

        rad_pairs = match.get("rad_hero_by_account") or {}
        dire_pairs = match.get("dire_hero_by_account") or {}
        for pairs, won in ((rad_pairs, rad_win), (dire_pairs, not rad_win)):
            for acc, hero in pairs.items():
                key = (int(acc), int(hero))
                n, w = self.player_hero.get(key, (0, 0))
                self.player_hero[key] = [n + 1, w + (1 if won else 0)]

        patch = match.get("patch_id")
        if patch is not None:
            patch = int(patch)
            self.latest_patch = patch if self.latest_patch is None else max(self.latest_patch, patch)
            self.patch_games[patch] += 1
            for heroes, won in ((_ids(match.get("rad_heroes")), rad_win), (_ids(match.get("dire_heroes")), not rad_win)):
                for h in heroes:
                    p, w, b = self.hero_meta.get((patch, h), (0, 0, 0))
                    self.hero_meta[(patch, h)] = [p + 1, w + (1 if won else 0), b]
            for h in _ids(match.get("rad_bans")) + _ids(match.get("dire_bans")):
                p, w, b = self.hero_meta.get((patch, h), (0, 0, 0))
                self.hero_meta[(patch, h)] = [p, w, b + 1]

        sid = match.get("series_id")
        rt, dt = match.get("radiant_team_id"), match.get("dire_team_id")
        if sid and rt and dt:
            st = self.series.setdefault(sid, {"wins": {}, "last_winner": None})
            winner = rt if rad_win else dt
            st["wins"][str(winner)] = st["wins"].get(str(winner), 0) + 1
            st["last_winner"] = winner
            if len(self.series) > 20000:
                for old in list(self.series.keys())[: len(self.series) - 20000]:
                    del self.series[old]

    def compute_expanding(self, matches: Sequence[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
        self.reset()
        n_dense = len(self.dense_feature_names)
        X_dense = np.zeros((len(matches), n_dense), dtype=np.float32)
        X_hero = np.zeros((len(matches), MAX_HERO_ID), dtype=np.float32)
        for i, m in enumerate(matches):
            X_dense[i], X_hero[i] = self.transform(m)
            self.update_match(m)
        return X_dense, X_hero

    # ------------------------------------------------------------ serialização

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": "pro_features",
            "use_draft_order": self.use_draft_order,
            "player_hero_prior": self.player_hero_prior,
            "meta_prior": self.meta_prior,
            "include_datasets": list(self.include_datasets),
            "glicko": self.glicko.to_dict(),
            "player_hero": [[a, h, n, w] for (a, h), (n, w) in self.player_hero.items()],
            "hero_meta": [[p, h, *v] for (p, h), v in self.hero_meta.items()],
            "patch_games": {str(k): v for k, v in self.patch_games.items()},
            "series": {str(k): v for k, v in list(self.series.items())[-5000:]},
            "latest_patch": self.latest_patch,
            "use_hero_pairs": self.use_hero_pairs,
            "hero_pairs": self.hero_pairs.to_dict() if self.use_hero_pairs else None,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ProFeatureBuilder":
        b = cls(
            glicko=GlickoTracker.from_dict(data.get("glicko") or {}),
            use_draft_order=bool(data.get("use_draft_order", False)),
            player_hero_prior=float(data.get("player_hero_prior", 10.0)),
            meta_prior=float(data.get("meta_prior", 20.0)),
            include_datasets=tuple(data.get("include_datasets") or ("pro", "community")),
            use_hero_pairs=bool(data.get("use_hero_pairs", False)),
            hero_pairs=HeroPairStats.from_dict(data.get("hero_pairs")),
        )
        b.player_hero = {(int(a), int(h)): [int(n), int(w)] for a, h, n, w in data.get("player_hero") or []}
        b.hero_meta = {(int(row[0]), int(row[1])): [int(x) for x in row[2:5]] for row in data.get("hero_meta") or []}
        b.patch_games = defaultdict(int, {int(k): int(v) for k, v in (data.get("patch_games") or {}).items()})
        b.series = {int(k): v for k, v in (data.get("series") or {}).items()}
        b.latest_patch = data.get("latest_patch")
        return b

    def save(self, path: str) -> None:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, separators=(",", ":"))

    @classmethod
    def load(cls, path: str) -> "ProFeatureBuilder":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
