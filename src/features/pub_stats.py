"""Agregados por herói de pubs de rank alto (fase P, item P4), consultados só com dados do passado.

As pubs entram no modelo pro apenas como **estatística agregada por herói e patch** (prior da meta no D3 e
curva cedo × tarde), nunca como linhas de treino nem com contas de jogador. Formato de cada linha
(``data/research/pubs/*.jsonl``, gerado por ``scripts/collect_pubs_high_rank.py``)::

    {"match_id": 1, "start_time": 1760000000, "duration": 2100, "radiant_win": true,
     "avg_rank_tier": 81, "game_mode": 22, "rad_heroes": [1, 2, 3, 4, 5], "dire_heroes": [6, 7, 8, 9, 10],
     "patch_id": 59, "source": "explorer"}

``PubHeroStats.hero_wr(h, patch, ts)`` só conta partidas com ``start_time < ts``: o cursor avança quando
``ts`` cresce e o estado é reconstruído se ``ts`` voltar no tempo (walk-forward com dobras).
"""

from bisect import bisect_left
import glob
import json
import logging
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .draft_extras import EARLY_GAME_S, LATE_GAME_S, load_patch_dates, patch_for_ts, shrunk_rate

logger = logging.getLogger(__name__)

DEFAULT_PUBS_DIR = os.path.join("data", "research", "pubs")


def _hero_list(value: Any) -> List[int]:
    """Aceita lista de ids ou string "1,2,3" (formatos antigos da OpenDota)."""
    if value is None:
        return []
    if isinstance(value, str):
        value = [v for v in value.replace("{", "").replace("}", "").split(",") if v.strip()]
    out = []
    for v in value:
        try:
            iv = int(v)
        except (TypeError, ValueError):
            continue
        if iv > 0:
            out.append(iv)
    return out


def normalize_pub_row(raw: Dict[str, Any], patch_dates: Optional[Dict[int, float]] = None,
                      source: str = "") -> Optional[Dict[str, Any]]:
    """Converte uma linha da OpenDota (publicMatches ou Explorer) no formato interno; None se inválida.

    Descarta qualquer campo de conta: só ficam ids de partida e de herói, resultado, duração e rank médio.
    """
    try:
        match_id = int(raw["match_id"])
        start_time = int(raw["start_time"])
    except (KeyError, TypeError, ValueError):
        return None
    if raw.get("radiant_win") is None:
        return None
    rad = _hero_list(raw.get("rad_heroes", raw.get("radiant_team")))
    dire = _hero_list(raw.get("dire_heroes", raw.get("dire_team")))
    if len(rad) != 5 or len(dire) != 5 or set(rad) & set(dire):
        return None
    try:
        duration = int(raw.get("duration") or 0)
    except (TypeError, ValueError):
        duration = 0
    patch = raw.get("patch_id", raw.get("patch"))
    if patch is None and patch_dates:
        patch = patch_for_ts(start_time, patch_dates)
    row = {
        "match_id": match_id,
        "start_time": start_time,
        "duration": duration,
        "radiant_win": bool(raw["radiant_win"]),
        "avg_rank_tier": int(raw["avg_rank_tier"]) if raw.get("avg_rank_tier") is not None else None,
        "game_mode": int(raw["game_mode"]) if raw.get("game_mode") is not None else None,
        "rad_heroes": rad,
        "dire_heroes": dire,
        "patch_id": int(patch) if patch is not None else None,
    }
    if source or raw.get("source"):
        row["source"] = source or raw.get("source")
    return row


def load_pub_rows(directory: str = DEFAULT_PUBS_DIR, patch_dates: Optional[Dict[int, float]] = None,
                  min_rank: int = 0, min_duration: int = 900) -> List[Dict[str, Any]]:
    """Lê todos os ``*.jsonl`` do diretório, sem duplicatas de ``match_id``, em ordem de ``start_time``."""
    if patch_dates is None:
        patch_dates = load_patch_dates()
    seen = set()
    rows: List[Dict[str, Any]] = []
    for path in sorted(glob.glob(os.path.join(directory, "*.jsonl"))):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = normalize_pub_row(json.loads(line), patch_dates)
                except json.JSONDecodeError:
                    continue
                if row is None or row["match_id"] in seen:
                    continue
                if (row.get("avg_rank_tier") or 0) < min_rank or row["duration"] < min_duration:
                    continue
                seen.add(row["match_id"])
                rows.append(row)
    rows.sort(key=lambda r: (r["start_time"], r["match_id"]))
    return rows


class PubHeroStats:
    """Win rate e curva de tempo por herói/patch em pubs de rank alto, com cursor as-of (sem vazamento)."""

    def __init__(self, rows: Sequence[Dict[str, Any]]):
        self.rows = sorted(rows, key=lambda r: (r["start_time"], r["match_id"]))
        self._times = [r["start_time"] for r in self.rows]
        self.reset()

    @classmethod
    def from_dir(cls, directory: str = DEFAULT_PUBS_DIR, **kwargs: Any) -> "PubHeroStats":
        rows = load_pub_rows(directory, **kwargs)
        logger.info(f"[pubs] {len(rows)} partidas de pub carregadas de {directory}")
        return cls(rows)

    def reset(self) -> None:
        self._cursor = 0
        self._last_ts: Optional[float] = None
        # (patch, herói) → [n, vitórias, n_cedo, v_cedo, n_tarde, v_tarde]
        self.counts: Dict[Tuple[int, int], List[int]] = {}
        self.patch_matches: Dict[int, int] = {}

    def __len__(self) -> int:
        return len(self.rows)

    def _advance(self, ts: Optional[float]) -> None:
        if ts is None:
            return
        if self._last_ts is not None and ts < self._last_ts:
            self.reset()
        self._last_ts = ts
        end = bisect_left(self._times, ts)  # só partidas com start_time < ts
        for r in self.rows[self._cursor:end]:
            patch = r.get("patch_id")
            if patch is None:
                continue
            self.patch_matches[patch] = self.patch_matches.get(patch, 0) + 1
            dur = r.get("duration") or 0
            early, late = 0 < dur <= EARLY_GAME_S, dur > LATE_GAME_S
            for heroes, won in ((r["rad_heroes"], r["radiant_win"]), (r["dire_heroes"], not r["radiant_win"])):
                for h in heroes:
                    c = self.counts.setdefault((patch, h), [0, 0, 0, 0, 0, 0])
                    c[0] += 1
                    c[1] += 1 if won else 0
                    if early:
                        c[2] += 1
                        c[3] += 1 if won else 0
                    elif late:
                        c[4] += 1
                        c[5] += 1 if won else 0
        self._cursor = max(self._cursor, end)

    def hero_wr(self, hero: int, patch: int, ts: Optional[float]) -> Tuple[float, int]:
        """(win rate bruto, jogos) do herói no patch com partidas anteriores a ``ts``; (0.5, 0) se não houver."""
        if ts is None:
            return 0.5, 0
        self._advance(ts)
        c = self.counts.get((int(patch), int(hero)))
        if not c or c[0] == 0:
            return 0.5, 0
        return c[1] / c[0], c[0]

    def hero_scaling(self, hero: int, patch: int, ts: Optional[float], k: float = 50.0) -> float:
        """Win rate em jogos longos − curtos (com shrinkage) nas pubs anteriores a ``ts``."""
        if ts is None:
            return 0.0
        self._advance(ts)
        c = self.counts.get((int(patch), int(hero)))
        if not c:
            return 0.0
        return shrunk_rate(c[5], c[4], k) - shrunk_rate(c[3], c[2], k)

    def rows_before(self, ts: float) -> List[Dict[str, Any]]:
        return self.rows[:bisect_left(self._times, ts)]


def coverage_report(rows: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Cobertura por patch (partidas, datas, jogos por herói), sem nenhum dado de jogador."""
    by_patch: Dict[Any, Dict[str, Any]] = {}
    for r in rows:
        p = r.get("patch_id")
        st = by_patch.setdefault(p, {"matches": 0, "first_ts": r["start_time"], "last_ts": r["start_time"],
                                     "hero_games": {}, "rank": []})
        st["matches"] += 1
        st["first_ts"] = min(st["first_ts"], r["start_time"])
        st["last_ts"] = max(st["last_ts"], r["start_time"])
        if r.get("avg_rank_tier") is not None:
            st["rank"].append(r["avg_rank_tier"])
        for h in r["rad_heroes"] + r["dire_heroes"]:
            st["hero_games"][h] = st["hero_games"].get(h, 0) + 1
    out = {}
    for p, st in sorted(by_patch.items(), key=lambda kv: (kv[0] is None, kv[0] or 0)):
        games = sorted(st["hero_games"].values())
        out[str(p)] = {
            "matches": st["matches"],
            "first_ts": st["first_ts"],
            "last_ts": st["last_ts"],
            "heroes_seen": len(games),
            "hero_games_min": games[0] if games else 0,
            "hero_games_median": games[len(games) // 2] if games else 0,
            "avg_rank_tier_mean": round(sum(st["rank"]) / len(st["rank"]), 2) if st["rank"] else None,
        }
    return out
