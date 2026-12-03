"""Rating Glicko para times e jogadores profissionais (Fase 2).

Diferenças em relação ao ``EloTracker`` antigo:
- **Incerteza explícita (RD)**: times/jogadores com poucos jogos têm RD alto, o que reduz o
  peso do rating na probabilidade (fator ``g(RD)``) e permite bloquear apostas por cobertura.
- **Prior por tier da liga**: um time desconhecido estreando numa liga *amateur* não começa
  como um time pro mediano (1500). Os priors vêm de ``matches.league_tier``.
- **Prior pelo roster**: um stack novo formado por jogadores conhecidos herda a média dos
  ratings dos jogadores, em vez do prior genérico.
- **Inatividade aumenta a incerteza** (RD cresce com o tempo) em vez de puxar o rating para
  1500, que ignorava o tier do time.
- **Continuidade do roster**: fração dos 5 jogadores que fazem parte do núcleo recente do time
  (detecta stand-ins e trocas de elenco).
- **Salto de incerteza no patch novo** (E8, ``patch_rd_bump``): na primeira partida de um time num
  patch mais novo, ``RD² += bump²``. Default 0 = desligado (comportamento anterior).

A API (``update_match``, ``transform``, ``compute_expanding_features``, ``to_dict``/``from_dict``)
é compatível com o ``EloTracker`` para uso no pipeline de features e no worker ao vivo.
"""

from collections import deque
from dataclasses import dataclass
import json
import logging
import math
import os
from typing import Any, Deque, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

Q = math.log(10.0) / 400.0
PI2 = math.pi ** 2

GLICKO_FEATURE_NAMES = (
    "team_glicko_diff",
    "team_glicko_logit",
    "roster_glicko_diff",
    "roster_glicko_logit",
    "team_games_log_diff",
    "roster_continuity_diff",
)

DEFAULT_TIER_PRIORS = {
    "premium": 1650.0,
    "professional": 1550.0,
    "amateur": 1400.0,
}


def _g(rd: float) -> float:
    return 1.0 / math.sqrt(1.0 + 3.0 * (Q ** 2) * (rd ** 2) / PI2)


def _expected(r_a: float, r_b: float, rd_b: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-_g(rd_b) * (r_a - r_b) / 400.0))


def win_probability(r_a: float, rd_a: float, r_b: float, rd_b: float) -> float:
    """Probabilidade de A vencer B considerando a incerteza dos dois ratings."""
    combined = math.sqrt(rd_a ** 2 + rd_b ** 2)
    return 1.0 / (1.0 + 10.0 ** (-_g(combined) * (r_a - r_b) / 400.0))


def _logit(p: float) -> float:
    p = min(1 - 1e-6, max(1e-6, p))
    return math.log(p / (1 - p))


@dataclass
class _Rating:
    rating: float
    rd: float
    n: int = 0
    last_ts: Optional[int] = None


class GlickoTracker:
    """Rating Glicko-1 por partida para times (team_id) e jogadores (account_id), estritamente past-only."""

    def __init__(
        self,
        init_rd: float = 350.0,
        min_rd: float = 45.0,
        rd_growth_per_day: float = 15.0,
        tier_priors: Optional[Dict[str, float]] = None,
        default_prior: float = 1450.0,
        roster_prior_rd_factor: float = 0.8,
        min_known_players_for_roster_prior: int = 3,
        core_window: int = 10,
        core_min_games: int = 2,
        include_datasets: Sequence[str] = ("pro", "community"),
        dataset_rd_scale: Optional[Dict[str, float]] = None,
        patch_rd_bump: float = 0.0,
    ):
        self.init_rd = float(init_rd)
        self.min_rd = float(min_rd)
        self.rd_growth_per_day = float(rd_growth_per_day)
        self.tier_priors = dict(tier_priors or DEFAULT_TIER_PRIORS)
        self.default_prior = float(default_prior)
        self.roster_prior_rd_factor = float(roster_prior_rd_factor)
        self.min_known_players_for_roster_prior = int(min_known_players_for_roster_prior)
        self.core_window = int(core_window)
        self.core_min_games = int(core_min_games)
        self.include_datasets = tuple(include_datasets)
        # Partidas de ligas menores contam menos (equivalente a um RD maior do adversário)
        self.dataset_rd_scale = dict(dataset_rd_scale or {"pro": 1.0, "community": 1.25})
        self.patch_rd_bump = float(patch_rd_bump)
        self.team_patch: Dict[int, int] = {}
        self.teams: Dict[int, _Rating] = {}
        self.players: Dict[int, _Rating] = {}
        self.team_rosters: Dict[int, Deque[Tuple[int, ...]]] = {}

    # ------------------------------------------------------------------ helpers

    def params(self) -> Dict[str, Any]:
        return {
            "init_rd": self.init_rd,
            "min_rd": self.min_rd,
            "rd_growth_per_day": self.rd_growth_per_day,
            "tier_priors": self.tier_priors,
            "default_prior": self.default_prior,
            "roster_prior_rd_factor": self.roster_prior_rd_factor,
            "min_known_players_for_roster_prior": self.min_known_players_for_roster_prior,
            "core_window": self.core_window,
            "core_min_games": self.core_min_games,
            "include_datasets": list(self.include_datasets),
            "dataset_rd_scale": self.dataset_rd_scale,
            "patch_rd_bump": self.patch_rd_bump,
        }

    def reset(self) -> None:
        self.teams.clear()
        self.players.clear()
        self.team_rosters.clear()
        self.team_patch.clear()

    @staticmethod
    def _clean_id(value: Any) -> Optional[int]:
        try:
            v = int(value)
        except (TypeError, ValueError):
            return None
        return v if v > 0 else None

    @classmethod
    def _clean_ids(cls, values: Optional[Iterable[Any]]) -> List[int]:
        out: List[int] = []
        for v in values or []:
            c = cls._clean_id(v)
            if c is not None:
                out.append(c)
        return out

    def _tier_prior(self, league_tier: Optional[str]) -> float:
        if league_tier and str(league_tier).lower() in self.tier_priors:
            return self.tier_priors[str(league_tier).lower()]
        return self.default_prior

    def _inflate(self, st: _Rating, ts: Optional[int]) -> Tuple[float, float]:
        """Rating e RD no instante ``ts`` (RD cresce com inatividade)."""
        if ts is None or st.last_ts is None:
            return st.rating, st.rd
        days = max(0.0, (float(ts) - float(st.last_ts)) / 86400.0)
        rd = math.sqrt(st.rd ** 2 + (self.rd_growth_per_day ** 2) * days)
        return st.rating, min(rd, self.init_rd)

    def _player_state(self, acc: int, ts: Optional[int], fallback: float) -> Tuple[float, float, int]:
        st = self.players.get(acc)
        if st is None:
            return fallback, self.init_rd, 0
        r, rd = self._inflate(st, ts)
        return r, rd, st.n

    @staticmethod
    def _clean_patch(patch: Any) -> Optional[int]:
        try:
            return int(patch)
        except (TypeError, ValueError):
            return None

    def _patch_bump(self, team_id: Optional[int], rd: float, patch: Optional[int]) -> float:
        """Aumenta o RD se o time ainda não jogou neste patch (mais novo que o último visto)."""
        if self.patch_rd_bump <= 0 or team_id is None or patch is None:
            return rd
        last = self.team_patch.get(team_id)
        if last is None or patch <= last:
            return rd
        return min(math.sqrt(rd ** 2 + self.patch_rd_bump ** 2), self.init_rd)

    def _team_state(
        self,
        team_id: Optional[int],
        accounts: Sequence[int],
        ts: Optional[int],
        league_tier: Optional[str],
        patch: Optional[int] = None,
    ) -> Tuple[float, float, int]:
        if team_id is not None and team_id in self.teams:
            st = self.teams[team_id]
            r, rd = self._inflate(st, ts)
            return r, self._patch_bump(team_id, rd, patch), st.n
        known = [self.players[a] for a in accounts if a in self.players]
        if len(known) >= self.min_known_players_for_roster_prior:
            ratings = [self._inflate(p, ts)[0] for p in known]
            return float(np.mean(ratings)), self.init_rd * self.roster_prior_rd_factor, 0
        return self._tier_prior(league_tier), self.init_rd, 0

    def _roster_state(
        self,
        accounts: Sequence[int],
        ts: Optional[int],
        fallback: float,
    ) -> Tuple[float, float]:
        if not accounts:
            return fallback, self.init_rd
        states = [self._player_state(a, ts, fallback) for a in accounts]
        return float(np.mean([s[0] for s in states])), float(np.sqrt(np.mean([s[1] ** 2 for s in states])))

    def roster_continuity(self, team_id: Optional[int], accounts: Sequence[int]) -> float:
        """Fração dos jogadores atuais que pertencem ao núcleo recente do time (0.5 se desconhecido)."""
        if team_id is None or not accounts:
            return 0.5
        hist = self.team_rosters.get(team_id)
        if not hist or len(hist) < 3:
            return 0.5
        counts: Dict[int, int] = {}
        for roster in hist:
            for a in roster:
                counts[a] = counts.get(a, 0) + 1
        core = {a for a, c in counts.items() if c >= self.core_min_games}
        if not core:
            return 0.5
        return sum(1 for a in accounts if a in core) / float(len(accounts))

    # ----------------------------------------------------------------- features

    def side_states(
        self,
        radiant_team_id: Any = None,
        dire_team_id: Any = None,
        rad_account_ids: Optional[Sequence[Any]] = None,
        dire_account_ids: Optional[Sequence[Any]] = None,
        current_ts: Optional[int] = None,
        league_tier: Optional[str] = None,
        patch_id: Any = None,
    ) -> Dict[str, Any]:
        rt, dt = self._clean_id(radiant_team_id), self._clean_id(dire_team_id)
        ra, da = self._clean_ids(rad_account_ids), self._clean_ids(dire_account_ids)
        patch = self._clean_patch(patch_id)
        r_team = self._team_state(rt, ra, current_ts, league_tier, patch)
        d_team = self._team_state(dt, da, current_ts, league_tier, patch)
        r_roster = self._roster_state(ra, current_ts, r_team[0])
        d_roster = self._roster_state(da, current_ts, d_team[0])
        return {
            "radiant_team": r_team,
            "dire_team": d_team,
            "radiant_roster": r_roster,
            "dire_roster": d_roster,
            "radiant_continuity": self.roster_continuity(rt, ra),
            "dire_continuity": self.roster_continuity(dt, da),
            "radiant_team_known": rt is not None and rt in self.teams,
            "dire_team_known": dt is not None and dt in self.teams,
        }

    def transform(
        self,
        radiant_team_id: Any = None,
        dire_team_id: Any = None,
        rad_account_ids: Optional[Sequence[Any]] = None,
        dire_account_ids: Optional[Sequence[Any]] = None,
        current_ts: Optional[int] = None,
        league_tier: Optional[str] = None,
        patch_id: Any = None,
    ) -> np.ndarray:
        """Vetor antissimétrico (Radiant − Dire) com ``len(GLICKO_FEATURE_NAMES)`` features."""
        s = self.side_states(radiant_team_id, dire_team_id, rad_account_ids, dire_account_ids, current_ts, league_tier,
                             patch_id)
        (r_r, r_rd, r_n), (d_r, d_rd, d_n) = s["radiant_team"], s["dire_team"]
        (rr_r, rr_rd), (dr_r, dr_rd) = s["radiant_roster"], s["dire_roster"]
        p_team = win_probability(r_r, r_rd, d_r, d_rd)
        p_roster = win_probability(rr_r, rr_rd, dr_r, dr_rd)
        return np.array(
            [
                (r_r - d_r) / 400.0,
                _logit(p_team),
                (rr_r - dr_r) / 400.0,
                _logit(p_roster),
                math.log1p(r_n) - math.log1p(d_n),
                s["radiant_continuity"] - s["dire_continuity"],
            ],
            dtype=np.float32,
        )

    def predict_proba(self, *args, team_weight: float = 0.5, **kwargs) -> float:
        """Probabilidade prequencial do Radiant só com ratings (média logit time/roster)."""
        feats = self.transform(*args, **kwargs)
        return 1.0 / (1.0 + math.exp(-(team_weight * feats[1] + (1 - team_weight) * feats[3])))

    def coverage(
        self,
        radiant_team_id: Any = None,
        dire_team_id: Any = None,
        rad_account_ids: Optional[Sequence[Any]] = None,
        dire_account_ids: Optional[Sequence[Any]] = None,
        current_ts: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Cobertura de histórico (para travas de risco): jogos e RD de cada lado."""
        s = self.side_states(radiant_team_id, dire_team_id, rad_account_ids, dire_account_ids, current_ts)
        return {
            "radiant_team_games": s["radiant_team"][2],
            "dire_team_games": s["dire_team"][2],
            "min_team_games": min(s["radiant_team"][2], s["dire_team"][2]),
            "radiant_rd": round(s["radiant_team"][1], 1),
            "dire_rd": round(s["dire_team"][1], 1),
            "max_rd": round(max(s["radiant_team"][1], s["dire_team"][1]), 1),
        }

    # ------------------------------------------------------------------ updates

    def _glicko_update(self, r: float, rd: float, opp_r: float, opp_rd: float, score: float) -> Tuple[float, float]:
        g = _g(opp_rd)
        e = _expected(r, opp_r, opp_rd)
        d2 = 1.0 / ((Q ** 2) * (g ** 2) * e * (1.0 - e))
        denom = 1.0 / (rd ** 2) + 1.0 / d2
        new_r = r + (Q / denom) * g * (score - e)
        new_rd = max(self.min_rd, math.sqrt(1.0 / denom))
        return new_r, new_rd

    def update_match(self, match: Dict[str, Any]) -> None:
        dataset = match.get("dataset", "pro")
        if dataset not in self.include_datasets:
            return
        rad_win = match.get("radiant_win")
        if rad_win is None:
            return
        ts = match.get("start_time")
        ts = int(ts) if ts is not None else None
        tier = match.get("league_tier")
        rd_scale = self.dataset_rd_scale.get(dataset, 1.0)
        score_r = 1.0 if bool(rad_win) else 0.0
        patch = self._clean_patch(match.get("patch_id"))

        rt, dt = self._clean_id(match.get("radiant_team_id")), self._clean_id(match.get("dire_team_id"))
        ra, da = self._clean_ids(match.get("rad_account_ids")), self._clean_ids(match.get("dire_account_ids"))

        r_team = self._team_state(rt, ra, ts, tier, patch)
        d_team = self._team_state(dt, da, ts, tier, patch)
        r_roster = self._roster_state(ra, ts, r_team[0])
        d_roster = self._roster_state(da, ts, d_team[0])

        if rt is not None and dt is not None and rt != dt:
            nr, nrd = self._glicko_update(r_team[0], r_team[1], d_team[0], d_team[1] * rd_scale, score_r)
            ndr, ndrd = self._glicko_update(d_team[0], d_team[1], r_team[0], r_team[1] * rd_scale, 1.0 - score_r)
            self.teams[rt] = _Rating(nr, nrd, r_team[2] + 1, ts)
            self.teams[dt] = _Rating(ndr, ndrd, d_team[2] + 1, ts)
            if patch is not None:
                for tid in (rt, dt):
                    self.team_patch[tid] = max(patch, self.team_patch.get(tid, patch))
            for tid, accs in ((rt, ra), (dt, da)):
                if accs:
                    hist = self.team_rosters.setdefault(tid, deque(maxlen=self.core_window))
                    hist.append(tuple(sorted(accs)))

        if ra and da:
            for accs, own_team, opp_roster, score in (
                (ra, r_team, d_roster, score_r),
                (da, d_team, r_roster, 1.0 - score_r),
            ):
                for a in accs:
                    pr, prd, pn = self._player_state(a, ts, own_team[0])
                    npr, nprd = self._glicko_update(pr, prd, opp_roster[0], opp_roster[1] * rd_scale, score)
                    self.players[a] = _Rating(npr, nprd, pn + 1, ts)

    def compute_expanding_features(self, matches: Sequence[Dict[str, Any]]) -> np.ndarray:
        """Features past-only: pontua cada partida com o estado anterior e só então atualiza."""
        self.reset()
        out = np.zeros((len(matches), len(GLICKO_FEATURE_NAMES)), dtype=np.float32)
        for i, m in enumerate(matches):
            out[i] = self.transform(
                radiant_team_id=m.get("radiant_team_id"),
                dire_team_id=m.get("dire_team_id"),
                rad_account_ids=m.get("rad_account_ids"),
                dire_account_ids=m.get("dire_account_ids"),
                current_ts=m.get("start_time"),
                league_tier=m.get("league_tier"),
                patch_id=m.get("patch_id"),
            )
            self.update_match(m)
        return out

    def prequential_probabilities(self, matches: Sequence[Dict[str, Any]], team_weight: float = 0.5) -> np.ndarray:
        """P(Radiant) antes de cada partida usando só o passado (para tuning por log-loss)."""
        feats = self.compute_expanding_features(matches)
        z = team_weight * feats[:, 1] + (1.0 - team_weight) * feats[:, 3]
        return 1.0 / (1.0 + np.exp(-z))

    # -------------------------------------------------------------- serialização

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": "glicko",
            "params": self.params(),
            "teams": {str(k): [round(v.rating, 3), round(v.rd, 3), v.n, v.last_ts] for k, v in self.teams.items()},
            "players": {str(k): [round(v.rating, 3), round(v.rd, 3), v.n, v.last_ts] for k, v in self.players.items()},
            "team_rosters": {str(k): [list(r) for r in v] for k, v in self.team_rosters.items()},
            "team_patch": {str(k): v for k, v in self.team_patch.items()},
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GlickoTracker":
        params = dict(data.get("params") or {})
        tracker = cls(**params)
        tracker.teams = {int(k): _Rating(float(v[0]), float(v[1]), int(v[2]), v[3]) for k, v in (data.get("teams") or {}).items()}
        tracker.players = {int(k): _Rating(float(v[0]), float(v[1]), int(v[2]), v[3]) for k, v in (data.get("players") or {}).items()}
        tracker.team_rosters = {
            int(k): deque((tuple(r) for r in v), maxlen=tracker.core_window)
            for k, v in (data.get("team_rosters") or {}).items()
        }
        tracker.team_patch = {int(k): int(v) for k, v in (data.get("team_patch") or {}).items()}
        return tracker

    def save(self, filepath: str) -> None:
        parent = os.path.dirname(filepath)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, separators=(",", ":"))
        logger.info(f"GlickoTracker ({len(self.teams)} times, {len(self.players)} jogadores) salvo em {filepath}")

    @classmethod
    def load(cls, filepath: str) -> "GlickoTracker":
        with open(filepath, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
