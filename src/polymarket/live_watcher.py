"""Provedores multi-fonte para captura de partidas profissionais ao vivo de Dota 2."""

from dataclasses import dataclass, field
import logging
from typing import Any, Dict, List, Optional
import requests

from ..config import Config
from ..opendota.client import OpenDotaClient

logger = logging.getLogger(__name__)


@dataclass
class LiveDotaMatch:
    match_id: int
    source: str  # 'stratz', 'steam', 'opendota'
    league_id: int
    radiant_team: str
    dire_team: str
    radiant_heroes: List[int] = field(default_factory=list)
    dire_heroes: List[int] = field(default_factory=list)
    radiant_bans: List[int] = field(default_factory=list)
    dire_bans: List[int] = field(default_factory=list)
    game_time: int = 0
    radiant_lead: int = 0
    radiant_score: int = 0
    dire_score: int = 0
    delay: int = 0
    series_id: Optional[int] = None
    radiant_team_id: Optional[int] = None
    dire_team_id: Optional[int] = None
    radiant_account_ids: List[int] = field(default_factory=list)
    dire_account_ids: List[int] = field(default_factory=list)
    series_game_number: Optional[int] = None  # 1-based (vitórias Radiant + Dire + 1), quando a fonte informa
    series_type: Optional[int] = None  # 0=BO1, 1=BO3, 2=BO5 (convenção Valve)
    series_score_diff: Optional[int] = None  # vitórias na série do time Radiant − do time Dire


class StratzLiveProvider:
    """Provedor primário via STRATZ GraphQL API (requer STRATZ_API_TOKEN)."""

    ENDPOINT = "https://api.stratz.com/graphql"
    QUERY = """
    query {
      live {
        matches(request: { isCompleted: false, isLeague: true, take: 50 }) {
          matchId
          leagueId
          gameTime
          delay
          radiantScore
          direScore
          radiantLead
          radiantTeam { id name }
          direTeam { id name }
          players { heroId isRadiant steamAccountId }
          playbackData {
            pickBans { heroId bannedHeroId isPick isRadiant }
          }
        }
      }
    }
    """

    def __init__(self, api_token: Optional[str] = None, session: Optional[requests.Session] = None):
        self.api_token = api_token if api_token is not None else Config.STRATZ_API_TOKEN
        self.session = session or requests.Session()

    @property
    def enabled(self) -> bool:
        return bool(self.api_token)

    @staticmethod
    def parse_response(payload: Dict[str, Any]) -> List[LiveDotaMatch]:
        raw_matches = (((payload or {}).get("data") or {}).get("live") or {}).get("matches") or []
        results: List[LiveDotaMatch] = []
        for m in raw_matches:
            rad_heroes: List[int] = []
            dire_heroes: List[int] = []
            rad_accs: List[int] = []
            dire_accs: List[int] = []
            for p in m.get("players") or []:
                hid = int(p.get("heroId") or 0)
                if hid <= 0:
                    continue
                acc = int(p.get("steamAccountId") or 0)
                if p.get("isRadiant"):
                    rad_heroes.append(hid)
                    if acc > 0:
                        rad_accs.append(acc)
                else:
                    dire_heroes.append(hid)
                    if acc > 0:
                        dire_accs.append(acc)

            rad_bans: List[int] = []
            dire_bans: List[int] = []
            raw_pick_bans = ((m.get("playbackData") or {}).get("pickBans")) or m.get("pickBans") or []
            for pb in raw_pick_bans:
                if pb.get("isPick"):
                    continue
                hid = int(pb.get("bannedHeroId") or pb.get("heroId") or 0)
                if hid <= 0:
                    continue
                if pb.get("isRadiant"):
                    rad_bans.append(hid)
                else:
                    dire_bans.append(hid)

            if len(rad_heroes) != 5 or len(dire_heroes) != 5:
                continue

            rad_team_obj = m.get("radiantTeam") or {}
            dire_team_obj = m.get("direTeam") or {}
            rad_tid = int(rad_team_obj.get("id") or 0) or None
            dire_tid = int(dire_team_obj.get("id") or 0) or None

            results.append(LiveDotaMatch(
                match_id=int(m["matchId"]),
                source="stratz",
                league_id=int(m.get("leagueId") or 0),
                radiant_team=str(rad_team_obj.get("name") or ""),
                dire_team=str(dire_team_obj.get("name") or ""),
                radiant_heroes=rad_heroes,
                dire_heroes=dire_heroes,
                radiant_bans=rad_bans,
                dire_bans=dire_bans,
                game_time=int(m.get("gameTime") or 0),
                radiant_lead=int(m.get("radiantLead") or 0),
                radiant_score=int(m.get("radiantScore") or 0),
                dire_score=int(m.get("direScore") or 0),
                delay=int(m.get("delay") or 0),
                radiant_team_id=rad_tid,
                dire_team_id=dire_tid,
                radiant_account_ids=rad_accs,
                dire_account_ids=dire_accs,
            ))
        return results

    def fetch_live_matches(self) -> List[LiveDotaMatch]:
        if not self.enabled:
            return []
        resp = self.session.post(
            self.ENDPOINT,
            json={"query": self.QUERY},
            headers={
                "User-Agent": "STRATZ_API",
                "Authorization": f"Bearer {self.api_token}",
            },
            timeout=15,
        )
        if resp.status_code >= 400:
            logger.warning(f"STRATZ HTTP {resp.status_code}: {resp.text[:500]}")
        resp.raise_for_status()
        payload = resp.json()
        if isinstance(payload, dict) and payload.get("errors"):
            logger.warning(f"STRATZ GraphQL errors: {payload['errors']}")
        return self.parse_response(payload)


class SteamLiveProvider:
    """Provedor oficial via Steam Web API GetLiveLeagueGames (requer STEAM_API_KEY)."""

    ENDPOINT = "https://api.steampowered.com/IDOTA2Match_570/GetLiveLeagueGames/v1/"

    def __init__(self, api_key: Optional[str] = None, session: Optional[requests.Session] = None):
        self.api_key = api_key if api_key is not None else Config.STEAM_API_KEY
        self.session = session or requests.Session()

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    @staticmethod
    def parse_response(payload: Dict[str, Any]) -> List[LiveDotaMatch]:
        games = ((payload or {}).get("result") or {}).get("games") or []
        results: List[LiveDotaMatch] = []
        for g in games:
            sb = g.get("scoreboard") or {}
            rad_sb = sb.get("radiant") or {}
            dire_sb = sb.get("dire") or {}

            rad_heroes = [int(p.get("hero_id") or 0) for p in (rad_sb.get("players") or []) if int(p.get("hero_id") or 0) > 0]
            dire_heroes = [int(p.get("hero_id") or 0) for p in (dire_sb.get("players") or []) if int(p.get("hero_id") or 0) > 0]

            if len(rad_heroes) != 5 or len(dire_heroes) != 5:
                rad_heroes = [int(p.get("hero_id") or 0) for p in (g.get("players") or []) if p.get("team") == 0 and int(p.get("hero_id") or 0) > 0]
                dire_heroes = [int(p.get("hero_id") or 0) for p in (g.get("players") or []) if p.get("team") == 1 and int(p.get("hero_id") or 0) > 0]

            if len(rad_heroes) != 5 or len(dire_heroes) != 5:
                continue

            rad_bans = [int(b.get("hero_id") or 0) for b in (rad_sb.get("bans") or []) if int(b.get("hero_id") or 0) > 0]
            dire_bans = [int(b.get("hero_id") or 0) for b in (dire_sb.get("bans") or []) if int(b.get("hero_id") or 0) > 0]

            rad_nw = sum(int(p.get("net_worth") or 0) for p in (rad_sb.get("players") or []))
            dire_nw = sum(int(p.get("net_worth") or 0) for p in (dire_sb.get("players") or []))

            rad_accs = [int(p.get("account_id") or 0) for p in (rad_sb.get("players") or []) if int(p.get("account_id") or 0) > 0]
            dire_accs = [int(p.get("account_id") or 0) for p in (dire_sb.get("players") or []) if int(p.get("account_id") or 0) > 0]
            if not rad_accs or not dire_accs:
                rad_accs = [int(p.get("account_id") or 0) for p in (g.get("players") or []) if p.get("team") == 0 and int(p.get("account_id") or 0) > 0]
                dire_accs = [int(p.get("account_id") or 0) for p in (g.get("players") or []) if p.get("team") == 1 and int(p.get("account_id") or 0) > 0]

            rad_team_obj = g.get("radiant_team") or {}
            dire_team_obj = g.get("dire_team") or {}
            rad_tid = int(rad_team_obj.get("team_id") or 0) or None
            dire_tid = int(dire_team_obj.get("team_id") or 0) or None

            series_game_number = None
            series_score_diff = None
            if g.get("radiant_series_wins") is not None or g.get("dire_series_wins") is not None:
                rsw, dsw = int(g.get("radiant_series_wins") or 0), int(g.get("dire_series_wins") or 0)
                series_game_number = rsw + dsw + 1
                series_score_diff = rsw - dsw
            series_type = int(g["series_type"]) if g.get("series_type") is not None else None

            results.append(LiveDotaMatch(
                series_game_number=series_game_number,
                series_type=series_type,
                series_score_diff=series_score_diff,
                match_id=int(g["match_id"]),
                source="steam",
                league_id=int(g.get("league_id") or 0),
                radiant_team=str(rad_team_obj.get("team_name") or ""),
                dire_team=str(dire_team_obj.get("team_name") or ""),
                radiant_heroes=rad_heroes,
                dire_heroes=dire_heroes,
                radiant_bans=rad_bans,
                dire_bans=dire_bans,
                game_time=int(sb.get("duration") or 0),
                radiant_lead=rad_nw - dire_nw,
                radiant_score=int(rad_sb.get("score") or 0),
                dire_score=int(dire_sb.get("score") or 0),
                delay=int(g.get("stream_delay_s") or 0),
                series_id=g.get("series_id"),
                radiant_team_id=rad_tid,
                dire_team_id=dire_tid,
                radiant_account_ids=rad_accs,
                dire_account_ids=dire_accs,
            ))
        return results

    def fetch_live_matches(self) -> List[LiveDotaMatch]:
        if not self.enabled:
            return []
        resp = self.session.get(self.ENDPOINT, params={"key": self.api_key}, timeout=15)
        resp.raise_for_status()
        return self.parse_response(resp.json())


class OpenDotaLiveProvider:
    """Provedor fallback gratuito (zero-config) via OpenDota /live."""

    def __init__(self, client: Optional[OpenDotaClient] = None):
        self.client = client or OpenDotaClient()

    @property
    def enabled(self) -> bool:
        return True

    @staticmethod
    def parse_response(payload: List[Dict[str, Any]], require_league_or_teams: bool = True) -> List[LiveDotaMatch]:
        results: List[LiveDotaMatch] = []
        for g in payload or []:
            league_id = int(g.get("league_id") or 0)
            rad_name = str(g.get("team_name_radiant") or "").strip()
            dire_name = str(g.get("team_name_dire") or "").strip()
            if require_league_or_teams and league_id <= 0 and not (rad_name and dire_name):
                continue

            rad_heroes = [
                int(p.get("hero_id") or 0)
                for p in (g.get("players") or [])
                if p.get("team") == 0 and int(p.get("hero_id") or 0) > 0
            ]
            dire_heroes = [
                int(p.get("hero_id") or 0)
                for p in (g.get("players") or [])
                if p.get("team") == 1 and int(p.get("hero_id") or 0) > 0
            ]
            if len(rad_heroes) != 5 or len(dire_heroes) != 5:
                continue

            rad_accs = [
                int(p.get("account_id") or 0)
                for p in (g.get("players") or [])
                if p.get("team") == 0 and int(p.get("account_id") or 0) > 0
            ]
            dire_accs = [
                int(p.get("account_id") or 0)
                for p in (g.get("players") or [])
                if p.get("team") == 1 and int(p.get("account_id") or 0) > 0
            ]
            rad_tid = int(g.get("team_id_radiant") or 0) or None
            dire_tid = int(g.get("team_id_dire") or 0) or None

            results.append(LiveDotaMatch(
                match_id=int(g["match_id"]),
                source="opendota",
                league_id=league_id,
                radiant_team=rad_name,
                dire_team=dire_name,
                radiant_heroes=rad_heroes,
                dire_heroes=dire_heroes,
                game_time=int(g.get("game_time") or 0),
                radiant_lead=int(g.get("radiant_lead") or 0),
                radiant_score=int(g.get("radiant_score") or 0),
                dire_score=int(g.get("dire_score") or 0),
                delay=int(g.get("delay") or 0),
                series_id=g.get("series_id"),
                radiant_team_id=rad_tid,
                dire_team_id=dire_tid,
                radiant_account_ids=rad_accs,
                dire_account_ids=dire_accs,
            ))
        return results

    def fetch_live_matches(self, require_league_or_teams: bool = True) -> List[LiveDotaMatch]:
        data = self.client.get("/live")
        if not isinstance(data, list):
            return []
        return self.parse_response(data, require_league_or_teams=require_league_or_teams)


class LiveWatcher:
    """Agrega múltiplos provedores ao vivo com prioridade e deduplicação por match_id."""

    def __init__(self, providers: Optional[List[Any]] = None):
        if providers is not None:
            self.providers = providers
        else:
            self.providers = [
                StratzLiveProvider(),
                SteamLiveProvider(),
                OpenDotaLiveProvider(),
            ]

    def fetch_matches(self) -> List[LiveDotaMatch]:
        by_match: Dict[int, LiveDotaMatch] = {}
        for provider in self.providers:
            if not getattr(provider, "enabled", True):
                continue
            try:
                matches = provider.fetch_live_matches()
                for m in matches:
                    if m.match_id not in by_match:
                        by_match[m.match_id] = m
            except Exception as exc:
                logger.warning(f"Falha no provedor ao vivo {provider.__class__.__name__}: {exc}")
        return list(by_match.values())
