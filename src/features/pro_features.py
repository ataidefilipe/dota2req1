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

from .draft_extras import (
    EARLY_GAME_S, LATE_GAME_S, DraftOptions, composition_vector, decay_factor, heroes_from_draft,
    load_static_profiles, shrunk_rate,
)
from .hero_pairs import HeroPairStats
from .horn_features import HornOptions, HornState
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
        draft_options: Optional[Any] = None,
        pub_stats: Optional[Any] = None,
        hero_profiles: Optional[Dict[int, Dict[str, float]]] = None,
        horn_options: Optional[Any] = None,
    ):
        self.glicko = glicko or GlickoTracker()
        self.use_draft_order = bool(use_draft_order)
        self.player_hero_prior = float(player_hero_prior)
        self.meta_prior = float(meta_prior)
        self.include_datasets = tuple(include_datasets)
        self.use_hero_pairs = bool(use_hero_pairs)
        self.hero_pairs = hero_pairs or HeroPairStats()
        self.opts = draft_options if isinstance(draft_options, DraftOptions) else DraftOptions.from_dict(draft_options)
        # Estatísticas de pubs de rank alto (D3), opcional e não serializada: objeto com hero_wr(h, patch, ts)
        self.pub_stats = pub_stats
        self._profiles = hero_profiles
        self.player_hero: Dict[Tuple[int, int], List[int]] = {}
        self.hero_meta: Dict[Tuple[int, int], List[int]] = {}
        self.patch_games: Dict[int, int] = defaultdict(int)
        self.series: Dict[int, Dict[str, Any]] = {}
        self.latest_patch: Optional[int] = None
        # Fase Q (docs/PLANO_FASE_Q.md): features do que se sabe antes do horn; desligadas por padrão
        self.horn = HornState(horn_options, meta_prior=self.meta_prior)
        self._init_extra_state()

    def _init_extra_state(self) -> None:
        # D2: contagens com decaimento [n, w, last_ts] e por patch [n, w]
        self.player_hero_dec: Dict[Tuple[int, int], List[float]] = {}
        self.player_hero_patch: Dict[Tuple[int, int, int], List[int]] = {}
        # D6: curva de força por patch [n_cedo, w_cedo, n_tarde, w_tarde]; estilo do time [n, soma dos desvios]
        self.hero_dur: Dict[Tuple[int, int], List[int]] = {}
        self.team_style: Dict[int, List[float]] = {}
        self.dur_stats: List[float] = [0.0, 0.0]
        # D7: [n, vitórias Radiant] por patch
        self.patch_side: Dict[int, List[int]] = {}

    @property
    def needs_pairs(self) -> bool:
        return self.use_hero_pairs or self.opts.needs_pairs

    @property
    def profiles(self) -> Dict[int, Dict[str, float]]:
        if self._profiles is None:
            self._profiles = load_static_profiles()
        return self._profiles

    @property
    def dense_feature_names(self) -> Tuple[str, ...]:
        # Ordem fixa: base, (draft order), (pares de heróis), (extras da fase P) — o slice [:len(BASE)] é sempre a base
        return (BASE_DENSE_FEATURES
                + (DRAFT_ORDER_FEATURES if self.use_draft_order else ())
                + (HERO_PAIR_FEATURES if self.use_hero_pairs else ())
                + self.opts.extra_feature_names()
                + self.horn.names)

    def reset(self) -> None:
        self.glicko.reset()
        self.hero_pairs.reset()
        self.player_hero.clear()
        self.hero_meta.clear()
        self.patch_games.clear()
        self.series.clear()
        self.latest_patch = None
        self._init_extra_state()
        self.horn.reset()
        if self.pub_stats is not None and hasattr(self.pub_stats, "reset"):
            self.pub_stats.reset()

    # ------------------------------------------------------------- componentes

    def _player_hero_counts(self, acc: int, hero: int, ts: Optional[int], patch: Optional[int]) -> Tuple[float, float]:
        if not self.opts.comfort_v2:
            n, w = self.player_hero.get((acc, hero), (0, 0))
            return float(n), float(w)
        rec = self.player_hero_dec.get((acc, hero))
        n = w = 0.0
        if rec is not None:
            f = decay_factor(rec[2], ts, self.opts.comfort_half_life_days)
            n, w = rec[0] * f, rec[1] * f
        if self.opts.comfort_patch_weight != 1.0 and patch is not None:
            pn, pw = self.player_hero_patch.get((acc, hero, int(patch)), (0, 0))
            extra = self.opts.comfort_patch_weight - 1.0
            n, w = max(0.0, n + extra * pn), max(0.0, w + extra * pw)
        return n, w

    def _team_hero_comfort(
        self, heroes: Sequence[int], accounts: Sequence[int], ts: Optional[int] = None, patch: Optional[int] = None,
    ) -> Tuple[float, float]:
        """Para cada herói, usa o jogador do time com mais jogos nele (atribuição sem precisar do par ao vivo)."""
        if not heroes:
            return 0.0, 0.0
        comforts, wrs = [], []
        k = self.player_hero_prior
        for h in heroes:
            best_n, best_w = 0.0, 0.0
            for a in accounts:
                n, w = self._player_hero_counts(a, h, ts, patch)
                if n > best_n:
                    best_n, best_w = n, w
            comforts.append(math.log1p(best_n))
            wrs.append((best_w + 0.5 * k) / (best_n + k) - 0.5)
        return float(np.mean(comforts)), float(np.mean(wrs))

    def _ban_denial(self, bans: Sequence[int], victim_accounts: Sequence[int], ts: Optional[int], patch: Optional[int]) -> float:
        """Familiaridade média (log1p jogos) que os ``bans`` tiraram dos jogadores ``victim_accounts``."""
        if not bans or not victim_accounts:
            return 0.0
        vals = []
        for h in bans:
            best = max((self._player_hero_counts(a, h, ts, patch)[0] for a in victim_accounts), default=0.0)
            vals.append(math.log1p(best))
        return float(np.mean(vals))

    def _previous_patch(self, patch: int) -> Optional[int]:
        older = [p for p in self.patch_games if p < patch]
        return max(older) if older else None

    def _meta_prior_mean(self, hero: int, patch: Optional[int], ts: Optional[int]) -> float:
        if self.opts.meta_prior_mode != "hier" or patch is None:
            return 0.5
        prior = 0.5
        prev = self._previous_patch(int(patch))
        if prev is not None:
            p, w, _ = self.hero_meta.get((prev, hero), (0, 0, 0))
            prior = 0.5 + self.opts.meta_carry * (shrunk_rate(w, p, self.meta_prior) - 0.5)
        if self.pub_stats is not None:
            wr_pub, n_pub = self.pub_stats.hero_wr(hero, int(patch), ts)
            if n_pub > 0:
                a = n_pub / (n_pub + self.opts.pub_prior_k)
                prior = a * wr_pub + (1.0 - a) * prior
        return prior

    def _team_meta(self, heroes: Sequence[int], patch: Optional[int], ts: Optional[int] = None) -> Tuple[float, float]:
        if patch is None:
            patch = self.latest_patch
        games = max(1, self.patch_games.get(patch, 0)) if patch is not None else 1
        k = self.meta_prior
        wr, contest = 0.0, 0.0
        for h in heroes:
            picks, wins, bans = self.hero_meta.get((patch, h), (0, 0, 0)) if patch is not None else (0, 0, 0)
            prior = self._meta_prior_mean(h, patch, ts)
            wr += (wins + prior * k) / (picks + k) - 0.5
            contest += (picks + bans) / games
        return wr, contest

    def _hero_scaling(self, hero: int, patch: Optional[int], k: float = 20.0) -> float:
        """Win rate em jogos longos − em jogos curtos (com shrinkage), no patch; > 0 = herói de jogo longo."""
        if patch is None:
            return 0.0
        ne, we, nl, wl = self.hero_dur.get((int(patch), hero), (0, 0, 0, 0))
        return shrunk_rate(wl, nl, k) - shrunk_rate(we, ne, k)

    def _team_style(self, team_id: Any, k: float = 10.0) -> float:
        """Desvio médio (min) da duração dos jogos do time em relação à média global, com shrinkage."""
        if not team_id:
            return 0.0
        n, s = self.team_style.get(int(team_id), (0.0, 0.0))
        return s / (n + k)

    def _extra_features(self, match: Dict[str, Any], rad_heroes, dire_heroes, rad_accs, dire_accs,
                        ts: Optional[int], patch: Optional[int], glicko: Sequence[float]) -> List[float]:
        o = self.opts
        out: List[float] = []
        if o.ban_denial:
            denied_dire = self._ban_denial(_ids(match.get("rad_bans")), dire_accs, ts, patch)
            denied_rad = self._ban_denial(_ids(match.get("dire_bans")), rad_accs, ts, patch)
            out.append(denied_dire - denied_rad)
        if o.composition:
            rv = composition_vector(rad_heroes, self.profiles)
            dv = composition_vector(dire_heroes, self.profiles)
            out.extend(a - b for a, b in zip(rv, dv))
        tempo_r = float(np.mean([self._hero_scaling(h, patch) for h in rad_heroes])) if rad_heroes else 0.0
        tempo_d = float(np.mean([self._hero_scaling(h, patch) for h in dire_heroes])) if dire_heroes else 0.0
        if o.tempo:
            rating_logit = 0.5 * (float(glicko[1]) + float(glicko[3]))
            out.extend([tempo_r - tempo_d, rating_logit * (tempo_r + tempo_d)])
        if o.style_fit:
            s_r = self._team_style(match.get("radiant_team_id"))
            s_d = self._team_style(match.get("dire_team_id"))
            out.append(tempo_r * s_r - tempo_d * s_d)
        if o.patch_side:
            n, w = self.patch_side.get(int(patch), (0, 0)) if patch is not None else (0, 0)
            out.append(shrunk_rate(w, n, 50.0) - 0.5)
        if o.lastpick_counter:
            out.append(self._lastpick_counter(match, rad_heroes, dire_heroes, ts))
        return out

    def _lastpick_counter(self, match: Dict[str, Any], rad_heroes, dire_heroes, ts: Optional[int]) -> float:
        rad_order, dire_order = heroes_from_draft(match.get("draft"))
        if not rad_order or not dire_order:
            return 0.0

        def counter(hero: int, enemies: Sequence[int]) -> float:
            return float(np.mean([self.hero_pairs._counter_value(hero, e, ts) for e in enemies])) if enemies else 0.0

        return counter(rad_order[-1], dire_heroes) - counter(dire_order[-1], rad_heroes)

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
        patch = match.get("patch_id")
        rc, rw = self._team_hero_comfort(rad_heroes, rad_accs, ts, patch)
        dc, dw = self._team_hero_comfort(dire_heroes, dire_accs, ts, patch)
        rmw, rmc = self._team_meta(rad_heroes, patch, ts)
        dmw, dmc = self._team_meta(dire_heroes, patch, ts)
        s_diff, s_prev = self._series_features(match)
        dense = list(glicko) + [rc - dc, rw - dw, rmw - dmw, rmc - dmc, s_diff, s_prev]
        if self.use_draft_order:
            dense.extend(self._draft_order(match))
        if self.use_hero_pairs:
            dense.extend(self.hero_pairs.features(rad_heroes, dire_heroes, ts))
        if self.opts.extra_feature_names():
            eff_patch = patch if patch is not None else self.latest_patch
            dense.extend(self._extra_features(match, rad_heroes, dire_heroes, rad_accs, dire_accs, ts, eff_patch, glicko))
        if self.horn.names:
            dense.extend(self.horn.features(match, ts, patch if patch is not None else self.latest_patch))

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
        ts = match.get("start_time")
        self.glicko.update_match(match)
        self.horn.update(match)
        if self.needs_pairs:
            self.hero_pairs.update(_ids(match.get("rad_heroes")), _ids(match.get("dire_heroes")), rad_win, ts)

        patch = match.get("patch_id")
        patch = int(patch) if patch is not None else None
        rad_pairs = match.get("rad_hero_by_account") or {}
        dire_pairs = match.get("dire_hero_by_account") or {}
        for pairs, won in ((rad_pairs, rad_win), (dire_pairs, not rad_win)):
            for acc, hero in pairs.items():
                key = (int(acc), int(hero))
                n, w = self.player_hero.get(key, (0, 0))
                self.player_hero[key] = [n + 1, w + (1 if won else 0)]
                if self.opts.comfort_v2:
                    self._update_comfort_v2(key, won, ts, patch)

        if patch is not None:
            self.latest_patch = patch if self.latest_patch is None else max(self.latest_patch, patch)
            self.patch_games[patch] += 1
            for heroes, won in ((_ids(match.get("rad_heroes")), rad_win), (_ids(match.get("dire_heroes")), not rad_win)):
                for h in heroes:
                    p, w, b = self.hero_meta.get((patch, h), (0, 0, 0))
                    self.hero_meta[(patch, h)] = [p + 1, w + (1 if won else 0), b]
            for h in _ids(match.get("rad_bans")) + _ids(match.get("dire_bans")):
                p, w, b = self.hero_meta.get((patch, h), (0, 0, 0))
                self.hero_meta[(patch, h)] = [p, w, b + 1]
            sn, sw = self.patch_side.get(patch, (0, 0))
            self.patch_side[patch] = [sn + 1, sw + (1 if rad_win else 0)]
        self._update_duration_stats(match, rad_win, patch)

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

    def _update_comfort_v2(self, key: Tuple[int, int], won: bool, ts: Optional[int], patch: Optional[int]) -> None:
        rec = self.player_hero_dec.get(key)
        if rec is None:
            self.player_hero_dec[key] = [1.0, 1.0 if won else 0.0, ts]
        else:
            f = decay_factor(rec[2], ts, self.opts.comfort_half_life_days)
            self.player_hero_dec[key] = [rec[0] * f + 1.0, rec[1] * f + (1.0 if won else 0.0),
                                         ts if ts is not None else rec[2]]
        if patch is not None:
            pk = (key[0], key[1], patch)
            n, w = self.player_hero_patch.get(pk, (0, 0))
            self.player_hero_patch[pk] = [n + 1, w + (1 if won else 0)]

    def _update_duration_stats(self, match: Dict[str, Any], rad_win: bool, patch: Optional[int]) -> None:
        """Curva cedo × tarde por herói/patch (D6 tempo) e estilo de duração por time (D6 style fit)."""
        try:
            dur = float(match.get("duration") or 0.0)
        except (TypeError, ValueError):
            dur = 0.0
        if dur <= 0:
            return
        if patch is not None:
            early, late = dur <= EARLY_GAME_S, dur > LATE_GAME_S
            if early or late:
                for heroes, won in ((_ids(match.get("rad_heroes")), rad_win), (_ids(match.get("dire_heroes")), not rad_win)):
                    for h in heroes:
                        rec = self.hero_dur.setdefault((patch, h), [0, 0, 0, 0])
                        i = 0 if early else 2
                        rec[i] += 1
                        rec[i + 1] += 1 if won else 0
        n, total = self.dur_stats
        if n > 0:
            dev_min = (dur - total / n) / 60.0
            for team in (match.get("radiant_team_id"), match.get("dire_team_id")):
                if team:
                    rec = self.team_style.setdefault(int(team), [0.0, 0.0])
                    rec[0] += 1.0
                    rec[1] += dev_min
        self.dur_stats = [n + 1.0, total + dur]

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
        out = {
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
            "hero_pairs": self.hero_pairs.to_dict() if self.needs_pairs else None,
        }
        if self.opts.to_dict() != DraftOptions().to_dict():
            # Só grava o estado extra quando alguma opção da fase P está ligada (artefato de produção inalterado)
            out["draft_options"] = self.opts.to_dict()
            out["player_hero_dec"] = [[a, h, *v] for (a, h), v in self.player_hero_dec.items()]
            out["player_hero_patch"] = [[a, h, p, *v] for (a, h, p), v in self.player_hero_patch.items()]
            out["hero_dur"] = [[p, h, *v] for (p, h), v in self.hero_dur.items()]
            out["team_style"] = {str(k): v for k, v in self.team_style.items()}
            out["dur_stats"] = list(self.dur_stats)
            out["patch_side"] = {str(k): v for k, v in self.patch_side.items()}
        if not self.horn.o.is_default:
            # O estado da fase Q não é serializado: só para experimentos (ver PLANO_FASE_Q.md §7)
            out["horn_options"] = self.horn.o.to_dict()
        return out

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
            draft_options=data.get("draft_options"),
            horn_options=data.get("horn_options"),
        )
        b.player_hero_dec = {(int(r[0]), int(r[1])): [float(r[2]), float(r[3]), r[4]] for r in data.get("player_hero_dec") or []}
        b.player_hero_patch = {(int(r[0]), int(r[1]), int(r[2])): [int(r[3]), int(r[4])]
                               for r in data.get("player_hero_patch") or []}
        b.hero_dur = {(int(r[0]), int(r[1])): [int(x) for x in r[2:6]] for r in data.get("hero_dur") or []}
        b.team_style = {int(k): [float(v[0]), float(v[1])] for k, v in (data.get("team_style") or {}).items()}
        b.dur_stats = [float(x) for x in (data.get("dur_stats") or [0.0, 0.0])]
        b.patch_side = {int(k): [int(v[0]), int(v[1])] for k, v in (data.get("patch_side") or {}).items()}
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
