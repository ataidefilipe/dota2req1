import json
import logging
import math
import os
from typing import Any, Dict, List, Optional, Sequence
import numpy as np

logger = logging.getLogger(__name__)

ELO_FEATURE_NAMES = (
    "team_elo_diff",
    "team_elo_win_prob_delta",
    "roster_elo_mean_diff",
    "roster_elo_max_diff",
    "team_recent_wr_diff",
    "roster_recent_wr_diff",
)


class EloTracker:
    """
    Rastreador temporal de Elo dinâmico por equipe (team_id) e por jogador (account_id),
    estritamente past-only (pontua cada partida antes de atualizar os ratings).
    Garante antissimetria perfeita na inversão Radiant <-> Dire.
    """

    DEFAULT_RATING = 1500.0
    ELO_SCALE = 400.0
    RECENT_WINDOW = 15
    PRIOR_C = 4.0
    DECAY_THRESHOLD_DAYS = 30.0
    DECAY_TAU_DAYS = 180.0
    DATASET_K = {
        "pro": (32.0, 24.0),
        "community": (20.0, 16.0),
    }

    def __init__(self):
        self.team_ratings: Dict[int, float] = {}
        self.team_recent: Dict[int, List[int]] = {}
        self.team_last_ts: Dict[int, int] = {}
        self.player_ratings: Dict[int, float] = {}
        self.player_recent: Dict[int, List[int]] = {}
        self.player_last_ts: Dict[int, int] = {}

    def reset(self) -> None:
        self.team_ratings.clear()
        self.team_recent.clear()
        self.team_last_ts.clear()
        self.player_ratings.clear()
        self.player_recent.clear()
        self.player_last_ts.clear()

    @classmethod
    def _decayed_rating(
        cls,
        rating: float,
        last_ts: Optional[int],
        current_ts: Optional[int],
    ) -> float:
        if last_ts is None or current_ts is None:
            return float(rating)
        dt_days = (float(current_ts) - float(last_ts)) / 86400.0
        if dt_days <= cls.DECAY_THRESHOLD_DAYS:
            return float(rating)
        decay = math.exp(-(dt_days - cls.DECAY_THRESHOLD_DAYS) / cls.DECAY_TAU_DAYS)
        return cls.DEFAULT_RATING + (float(rating) - cls.DEFAULT_RATING) * decay

    @classmethod
    def _recent_wr(cls, hist: Optional[Sequence[int]]) -> float:
        if not hist:
            return 0.5
        return float((sum(hist) + cls.PRIOR_C * 0.5) / (len(hist) + cls.PRIOR_C))

    @staticmethod
    def _clean_team_id(tid: Any) -> Optional[int]:
        if tid is None:
            return None
        try:
            val = int(tid)
        except (TypeError, ValueError):
            return None
        return val if val > 0 else None

    @staticmethod
    def _clean_account_ids(account_ids: Optional[Sequence[Any]]) -> List[int]:
        if not account_ids:
            return []
        cleaned: List[int] = []
        for acc in account_ids:
            if acc is None:
                continue
            try:
                val = int(acc)
            except (TypeError, ValueError):
                continue
            if val > 0:
                cleaned.append(val)
        return cleaned

    def _get_team_rating(self, team_id: int, current_ts: Optional[int] = None) -> float:
        raw = self.team_ratings.get(team_id, self.DEFAULT_RATING)
        return self._decayed_rating(raw, self.team_last_ts.get(team_id), current_ts)

    def _get_player_rating(self, account_id: int, current_ts: Optional[int] = None) -> float:
        raw = self.player_ratings.get(account_id, self.DEFAULT_RATING)
        return self._decayed_rating(raw, self.player_last_ts.get(account_id), current_ts)

    @staticmethod
    def _expected_score(rating_a: float, rating_b: float) -> float:
        diff = max(-4000.0, min(4000.0, rating_b - rating_a))
        return 1.0 / (1.0 + 10.0 ** (diff / EloTracker.ELO_SCALE))

    def transform(
        self,
        radiant_team_id: Optional[int] = None,
        dire_team_id: Optional[int] = None,
        rad_account_ids: Optional[Sequence[Any]] = None,
        dire_account_ids: Optional[Sequence[Any]] = None,
        current_ts: Optional[int] = None,
    ) -> np.ndarray:
        """
        Calcula vetor de 6 features diferenciais (Radiant - Dire) a partir do estado atual do tracker.
        Garante transform(dire, rad, dire_accs, rad_accs) == -transform(rad, dire, rad_accs, dire_accs).
        """
        rad_tid = self._clean_team_id(radiant_team_id)
        dire_tid = self._clean_team_id(dire_team_id)
        if rad_tid is not None and dire_tid is not None:
            r_t = self._get_team_rating(rad_tid, current_ts)
            d_t = self._get_team_rating(dire_tid, current_ts)
            team_elo_diff = (r_t - d_t) / self.ELO_SCALE
            team_prob_delta = self._expected_score(r_t, d_t) - 0.5
            team_rec_diff = self._recent_wr(self.team_recent.get(rad_tid)) - self._recent_wr(
                self.team_recent.get(dire_tid)
            )
        else:
            team_elo_diff = 0.0
            team_prob_delta = 0.0
            team_rec_diff = 0.0

        rad_accs = self._clean_account_ids(rad_account_ids)
        dire_accs = self._clean_account_ids(dire_account_ids)
        if rad_accs and dire_accs:
            r_p = [self._get_player_rating(a, current_ts) for a in rad_accs]
            d_p = [self._get_player_rating(a, current_ts) for a in dire_accs]
            roster_mean_diff = (float(np.mean(r_p)) - float(np.mean(d_p))) / self.ELO_SCALE
            roster_max_diff = (float(np.max(r_p)) - float(np.max(d_p))) / self.ELO_SCALE
            r_rec = [self._recent_wr(self.player_recent.get(a)) for a in rad_accs]
            d_rec = [self._recent_wr(self.player_recent.get(a)) for a in dire_accs]
            roster_rec_diff = float(np.mean(r_rec)) - float(np.mean(d_rec))
        else:
            roster_mean_diff = 0.0
            roster_max_diff = 0.0
            roster_rec_diff = 0.0

        return np.array(
            [
                team_elo_diff,
                team_prob_delta,
                roster_mean_diff,
                roster_max_diff,
                team_rec_diff,
                roster_rec_diff,
            ],
            dtype=np.float32,
        )

    def update_match(self, match: Dict[str, Any]) -> None:
        dataset = match.get("dataset")
        if dataset not in self.DATASET_K:
            return
        rad_win = match.get("radiant_win")
        if rad_win is None:
            return

        k_team, k_player = self.DATASET_K[dataset]
        score_rad = 1.0 if bool(rad_win) else 0.0
        score_dire = 1.0 - score_rad
        ts = match.get("start_time")
        current_ts = int(ts) if ts is not None else None

        rad_tid = self._clean_team_id(match.get("radiant_team_id"))
        dire_tid = self._clean_team_id(match.get("dire_team_id"))
        if rad_tid is not None and dire_tid is not None and rad_tid != dire_tid:
            r_t = self._get_team_rating(rad_tid, current_ts)
            d_t = self._get_team_rating(dire_tid, current_ts)
            exp_r = self._expected_score(r_t, d_t)
            delta_t = k_team * (score_rad - exp_r)
            self.team_ratings[rad_tid] = r_t + delta_t
            self.team_ratings[dire_tid] = d_t - delta_t

            hist_r = self.team_recent.setdefault(rad_tid, [])
            hist_r.append(1 if bool(rad_win) else 0)
            if len(hist_r) > self.RECENT_WINDOW:
                del hist_r[:-self.RECENT_WINDOW]

            hist_d = self.team_recent.setdefault(dire_tid, [])
            hist_d.append(0 if bool(rad_win) else 1)
            if len(hist_d) > self.RECENT_WINDOW:
                del hist_d[:-self.RECENT_WINDOW]

            if current_ts is not None:
                self.team_last_ts[rad_tid] = current_ts
                self.team_last_ts[dire_tid] = current_ts

        rad_accs = self._clean_account_ids(match.get("rad_account_ids"))
        dire_accs = self._clean_account_ids(match.get("dire_account_ids"))
        if rad_accs and dire_accs:
            r_ratings = {a: self._get_player_rating(a, current_ts) for a in rad_accs}
            d_ratings = {a: self._get_player_rating(a, current_ts) for a in dire_accs}
            mean_r = float(np.mean(list(r_ratings.values())))
            mean_d = float(np.mean(list(d_ratings.values())))

            for a in rad_accs:
                exp_p = self._expected_score(r_ratings[a], mean_d)
                self.player_ratings[a] = r_ratings[a] + k_player * (score_rad - exp_p)
                hist_p = self.player_recent.setdefault(a, [])
                hist_p.append(1 if bool(rad_win) else 0)
                if len(hist_p) > self.RECENT_WINDOW:
                    del hist_p[:-self.RECENT_WINDOW]
                if current_ts is not None:
                    self.player_last_ts[a] = current_ts

            for a in dire_accs:
                exp_p = self._expected_score(d_ratings[a], mean_r)
                self.player_ratings[a] = d_ratings[a] + k_player * (score_dire - exp_p)
                hist_p = self.player_recent.setdefault(a, [])
                hist_p.append(0 if bool(rad_win) else 1)
                if len(hist_p) > self.RECENT_WINDOW:
                    del hist_p[:-self.RECENT_WINDOW]
                if current_ts is not None:
                    self.player_last_ts[a] = current_ts

    def compute_expanding_features(self, matches: Sequence[Dict[str, Any]]) -> np.ndarray:
        """
        Percorre partidas cronologicamente: pontua cada partida com o estado passado
        e somente depois atualiza o Elo se dataset pertencer a ('pro', 'community').
        """
        self.reset()
        out = np.zeros((len(matches), len(ELO_FEATURE_NAMES)), dtype=np.float32)
        for i, m in enumerate(matches):
            if m.get("dataset") in self.DATASET_K:
                out[i] = self.transform(
                    radiant_team_id=m.get("radiant_team_id"),
                    dire_team_id=m.get("dire_team_id"),
                    rad_account_ids=m.get("rad_account_ids"),
                    dire_account_ids=m.get("dire_account_ids"),
                    current_ts=m.get("start_time"),
                )
            self.update_match(m)
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "team_ratings": {str(k): round(float(v), 4) for k, v in self.team_ratings.items()},
            "team_recent": {str(k): list(v) for k, v in self.team_recent.items()},
            "team_last_ts": {str(k): int(v) for k, v in self.team_last_ts.items()},
            "player_ratings": {str(k): round(float(v), 4) for k, v in self.player_ratings.items()},
            "player_recent": {str(k): list(v) for k, v in self.player_recent.items()},
            "player_last_ts": {str(k): int(v) for k, v in self.player_last_ts.items()},
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EloTracker":
        tracker = cls()
        tracker.team_ratings = {int(k): float(v) for k, v in (data.get("team_ratings") or {}).items()}
        tracker.team_recent = {int(k): [int(x) for x in v] for k, v in (data.get("team_recent") or {}).items()}
        tracker.team_last_ts = {int(k): int(v) for k, v in (data.get("team_last_ts") or {}).items()}
        tracker.player_ratings = {int(k): float(v) for k, v in (data.get("player_ratings") or {}).items()}
        tracker.player_recent = {int(k): [int(x) for x in v] for k, v in (data.get("player_recent") or {}).items()}
        tracker.player_last_ts = {int(k): int(v) for k, v in (data.get("player_last_ts") or {}).items()}
        return tracker

    def save(self, filepath: str) -> None:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, separators=(",", ":"))
        logger.info(
            f"Estado do EloTracker ({len(self.team_ratings)} times, {len(self.player_ratings)} jogadores) salvo em {filepath}"
        )

    @classmethod
    def load(cls, filepath: str) -> "EloTracker":
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        tracker = cls.from_dict(data)
        logger.info(
            f"EloTracker carregado de {filepath} ({len(tracker.team_ratings)} times, {len(tracker.player_ratings)} jogadores)."
        )
        return tracker
