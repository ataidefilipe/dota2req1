"""Atualização online dos ratings (Elo/Glicko) no worker de produção — Fase 2.

Antes, o estado do Elo ficava congelado no momento do treino: resultados do torneio em
andamento nunca entravam. O ``RatingUpdater``:
1. aplica o resultado de cada mapa liquidado pelo próprio worker (``update_from_trade``);
2. a cada ``poll_interval_s`` busca partidas pro novas em ``/proMatches`` e seus jogadores em
   ``/matches/{id}`` (``sync``), cobrindo times que não tiveram mercado no Polymarket;
3. persiste o estado em ``kv_state`` (Postgres/SQLite) para sobreviver a redeploys.

Os trackers precisam expor ``update_match(dict)`` e ``to_dict()`` (``EloTracker`` e
``GlickoTracker`` seguem essa interface) e são compartilhados por referência com os preditores.
"""

from datetime import datetime, timezone
import json
import logging
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

STATE_KEY_PREFIX = "rating_state:"
PROCESSED_KEY = "rating_processed_match_ids"
MAX_PROCESSED_IDS = 5000


def _parse_ts(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return int(value)
    try:
        return int(datetime.strptime(str(value), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp())
    except ValueError:
        return None


def _json_list(value: Any) -> List[int]:
    if isinstance(value, list):
        return [int(x) for x in value if x]
    if isinstance(value, str) and value:
        try:
            return [int(x) for x in json.loads(value) if x]
        except (json.JSONDecodeError, TypeError, ValueError):
            return []
    return []


class RatingUpdater:
    def __init__(
        self,
        trackers: Dict[str, Any],
        storage: Any,
        opendota_client: Optional[Any] = None,
        poll_interval_s: float = 1800.0,
        max_details_per_sync: int = 40,
        clock: Callable[[], float] = time.time,
    ):
        self.trackers = trackers
        self.storage = storage
        self.client = opendota_client
        self.poll_interval_s = float(poll_interval_s)
        self.max_details_per_sync = int(max_details_per_sync)
        self.clock = clock
        self._last_sync = 0.0
        self.processed: List[int] = []
        self._processed_set: set = set()
        self._load_processed()

    # ---------------------------------------------------------------- persistence

    def _load_processed(self) -> None:
        raw = self.storage.get_state(PROCESSED_KEY) if self.storage is not None else None
        if raw:
            try:
                self.processed = [int(x) for x in json.loads(raw)][-MAX_PROCESSED_IDS:]
            except (json.JSONDecodeError, TypeError, ValueError):
                self.processed = []
        self._processed_set = set(self.processed)

    def restore_trackers(self, factories: Dict[str, Callable[[Dict[str, Any]], Any]]) -> None:
        """Substitui o estado em memória pelo estado persistido (se houver) para cada tracker."""
        for name, factory in factories.items():
            raw = self.storage.get_state(STATE_KEY_PREFIX + name)
            if not raw:
                continue
            try:
                restored = factory(json.loads(raw))
            except Exception as exc:
                logger.warning(f"Estado persistido de {name} inválido: {exc}")
                continue
            current = self.trackers.get(name)
            if current is not None and hasattr(current, "__dict__"):
                current.__dict__.update(restored.__dict__)
            else:
                self.trackers[name] = restored
            logger.info(f"Rating '{name}' restaurado do kv_state.")

    def persist(self) -> None:
        if self.storage is None:
            return
        for name, tracker in self.trackers.items():
            self.storage.set_state(STATE_KEY_PREFIX + name, json.dumps(tracker.to_dict(), separators=(",", ":")))
        self.storage.set_state(PROCESSED_KEY, json.dumps(self.processed[-MAX_PROCESSED_IDS:]))

    # -------------------------------------------------------------------- updates

    def state_cutoff_ts(self) -> Optional[int]:
        """Timestamp mais recente já incorporado ao estado (evita reaplicar partidas do treino)."""
        latest: Optional[int] = None
        for tracker in self.trackers.values():
            stamps: List[int] = []
            if hasattr(tracker, "team_last_ts"):
                stamps.extend(int(v) for v in tracker.team_last_ts.values() if v is not None)
            teams = getattr(tracker, "teams", None)
            if teams is None and hasattr(tracker, "glicko"):
                teams = tracker.glicko.teams
            if teams:
                stamps.extend(int(v.last_ts) for v in teams.values() if getattr(v, "last_ts", None) is not None)
            if stamps:
                latest = max(stamps) if latest is None else max(latest, max(stamps))
        return latest

    def _mark(self, match_id: int) -> None:
        self.processed.append(int(match_id))
        self._processed_set.add(int(match_id))
        if len(self.processed) > MAX_PROCESSED_IDS:
            drop = self.processed[: len(self.processed) - MAX_PROCESSED_IDS]
            self.processed = self.processed[-MAX_PROCESSED_IDS:]
            self._processed_set.difference_update(drop)

    def apply_match(self, match: Dict[str, Any], persist: bool = True) -> bool:
        mid = match.get("match_id")
        if mid is None or int(mid) in self._processed_set or match.get("radiant_win") is None:
            return False
        for tracker in self.trackers.values():
            tracker.update_match(match)
        self._mark(int(mid))
        if persist:
            self.persist()
        return True

    def update_from_trade(self, trade: Dict[str, Any], winner_side: str) -> bool:
        if winner_side not in ("radiant", "dire") or trade.get("match_id") is None:
            return False
        match = {
            "match_id": int(trade["match_id"]),
            "dataset": "pro",
            "radiant_win": winner_side == "radiant",
            "start_time": _parse_ts(trade.get("detected_at")),
            "radiant_team_id": trade.get("radiant_team_id"),
            "dire_team_id": trade.get("dire_team_id"),
            "rad_account_ids": _json_list(trade.get("radiant_account_ids_json")),
            "dire_account_ids": _json_list(trade.get("dire_account_ids_json")),
            "rad_heroes": _json_list(trade.get("radiant_heroes_json")),
            "dire_heroes": _json_list(trade.get("dire_heroes_json")),
            "rad_bans": _json_list(trade.get("radiant_bans_json")),
            "dire_bans": _json_list(trade.get("dire_bans_json")),
            "patch_id": trade.get("patch_id"),
            "league_tier": None,
        }
        return self.apply_match(match)

    @staticmethod
    def match_from_details(details: Dict[str, Any], summary: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        if not details or details.get("radiant_win") is None:
            return None
        players = details.get("players") or []
        rad = [p.get("account_id") for p in players if (p.get("player_slot") or 0) < 128 and p.get("account_id")]
        dire = [p.get("account_id") for p in players if (p.get("player_slot") or 0) >= 128 and p.get("account_id")]
        league = details.get("league") or {}
        picks = details.get("picks_bans") or []
        return {
            "match_id": int(details["match_id"]),
            "dataset": "pro",
            "radiant_win": bool(details["radiant_win"]),
            "start_time": details.get("start_time") or (summary or {}).get("start_time"),
            "radiant_team_id": details.get("radiant_team_id") or (summary or {}).get("radiant_team_id"),
            "dire_team_id": details.get("dire_team_id") or (summary or {}).get("dire_team_id"),
            "rad_account_ids": rad,
            "dire_account_ids": dire,
            "league_tier": league.get("tier") if isinstance(league, dict) else None,
            "patch_id": details.get("patch"),
            "series_id": details.get("series_id"),
            "rad_heroes": [p.get("hero_id") for p in players if (p.get("player_slot") or 0) < 128 and p.get("hero_id")],
            "dire_heroes": [p.get("hero_id") for p in players if (p.get("player_slot") or 0) >= 128 and p.get("hero_id")],
            "rad_bans": [e.get("hero_id") for e in picks if not e.get("is_pick") and e.get("team") == 0],
            "dire_bans": [e.get("hero_id") for e in picks if not e.get("is_pick") and e.get("team") == 1],
            "rad_hero_by_account": {
                int(p["account_id"]): int(p["hero_id"])
                for p in players if (p.get("player_slot") or 0) < 128 and p.get("account_id") and p.get("hero_id")
            },
            "dire_hero_by_account": {
                int(p["account_id"]): int(p["hero_id"])
                for p in players if (p.get("player_slot") or 0) >= 128 and p.get("account_id") and p.get("hero_id")
            },
        }

    def sync(self, force: bool = False) -> int:
        """Aplica partidas pro concluídas desde a última sincronização (ordem crescente de match_id)."""
        if self.client is None:
            return 0
        now = self.clock()
        if not force and (now - self._last_sync) < self.poll_interval_s:
            return 0
        self._last_sync = now
        recent = self.client.get("/proMatches") or []
        cutoff = self.state_cutoff_ts()
        pending = sorted(
            (
                m for m in recent
                if int(m.get("match_id", 0)) not in self._processed_set
                and (cutoff is None or int(m.get("start_time") or 0) > cutoff)
            ),
            key=lambda m: int(m["match_id"]),
        )[: self.max_details_per_sync]
        applied = 0
        for summary in pending:
            details = self.client.get(f"/matches/{int(summary['match_id'])}")
            match = self.match_from_details(details or {}, summary)
            if match and self.apply_match(match, persist=False):
                applied += 1
        if applied:
            self.persist()
            logger.info(f"[RATING] {applied} partidas pro novas aplicadas ao rating online.")
        return applied


def build_default_rating_updater(predictor: Any = None, storage: Any = None) -> Optional[RatingUpdater]:
    """Cria o updater ligado aos trackers do preditor carregado (Elo e/ou Glicko)."""
    from ..features.elo_features import EloTracker
    from ..features.pro_features import ProFeatureBuilder
    from ..features.ratings import GlickoTracker
    from ..opendota.client import OpenDotaClient

    trackers: Dict[str, Any] = {}
    factories: Dict[str, Callable[[Dict[str, Any]], Any]] = {}
    if predictor is not None:
        if getattr(predictor, "elo_tracker", None) is not None:
            trackers["elo"] = predictor.elo_tracker
            factories["elo"] = EloTracker.from_dict
        if getattr(predictor, "feature_builder", None) is not None:
            # Glicko + meta + proficiência + séries num único estado (evita atualizar o Glicko 2x)
            trackers["pro_features"] = predictor.feature_builder
            factories["pro_features"] = ProFeatureBuilder.from_dict
        elif getattr(predictor, "glicko_tracker", None) is not None:
            trackers["glicko"] = predictor.glicko_tracker
            factories["glicko"] = GlickoTracker.from_dict
    if not trackers:
        return None
    updater = RatingUpdater(trackers, storage, opendota_client=OpenDotaClient())
    updater.restore_trackers(factories)
    return updater
