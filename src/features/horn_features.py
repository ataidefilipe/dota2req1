"""Features da fase Q (``docs/PLANO_FASE_Q.md``): o que se sabe antes do horn, além do modelo atual.

Todas são *past-only* e, com as opções padrão, nada é calculado (o ``pro_model`` de produção não muda).
Usadas por ``ProFeatureBuilder(horn_options=...)``. Grupos:

* **Q2 — Elo de time com margem** (``team_margin``): placar contínuo a partir da vantagem de ouro, dos kills
  ou da vitória;
* **Q3 — jogadores e elenco** (``player_margin``, ``roster``): Elo por jogador agregado pelos 5 do lobby;
  partidas juntos do melhor grupo de 4 do elenco; stand-ins;
* **Q4 — posições e rotas** (``positions``, ``lanes``): posição de cada jogador inferida do histórico do
  jogador e do herói; meta herói × posição; jogador fora da posição; conflito de função; força de rota
  (ouro aos 10 min) dos jogadores e dos heróis × posição e confronto no mid;
* **Q5 — domínio do herói** (``mastery``): rendimento (GPM e KDA padronizados contra o herói) do jogador
  naquele herói, com encolhimento;
* **Q6 — série e contexto** (``series_ctx``, ``rest_fatigue``, ``region``): margem e duração do mapa
  anterior (sem latência: ao vivo vêm do placar final da Steam), heróis repetidos, descanso, mapas nas
  últimas 12 h e Elo de região;
* **Q7 — meta dentro do patch** (``meta_window_days``, ``meta_half_life_days``, ``meta_letters``).

**Latência:** tudo que depende das estatísticas da partida (``match["detail"]`` e ``match["player_stats"]``)
só é aplicado ``detail_lag_hours`` depois do fim dela (fila por disponibilidade). Resultados, contas, heróis e
times valem imediatamente, como no modelo atual.

**Vazamento:** as estatísticas da partida prevista nunca são lidas em ``features``; a posição dela é inferida.

Todas as features são antissimétricas: trocar Radiant e Dire inverte o sinal.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import OrderedDict, deque
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
import heapq
import itertools
import json
import logging
import math
import os
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

DAY = 86400.0
HOUR = 3600.0
STOMP_S = 28 * 60
MARGIN_SOURCES = ("win", "gold10", "gold20", "gold_end", "kills", "mix20")
LANE_MODES = ("all", "players", "heroes")
DEFAULT_CONSTANTS_DIR = os.path.join("data", "constants")
# PERMS[k, i] = posição (0 = pos 1 … 4 = pos 5) do jogador i na permutação k
PERMS = np.array(list(itertools.permutations(range(5))), dtype=np.int64)
# Tipos de rota na ótica do Radiant: (posições do Radiant, posições do Dire)
LANES: Tuple[Tuple[Tuple[int, ...], Tuple[int, ...]], ...] = (((0, 4), (2, 3)), ((1,), (1,)), ((2, 3), (0, 4)))
LANE_LR = 0.05


def sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def shrunk(w: float, n: float, k: float, prior: float = 0.5) -> float:
    return (w + k * prior) / (n + k)


def _num(v: Any) -> Optional[float]:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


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


def _team(v: Any) -> Optional[int]:
    try:
        iv = int(v)
    except (TypeError, ValueError):
        return None
    return iv if iv > 0 else None


# ------------------------------------------------------------------ opções

@dataclass
class HornOptions:
    """Liga/desliga cada grupo da fase Q. Os padrões não calculam nada (modelo atual)."""

    detail_lag_hours: float = 0.0
    team_margin: str = ""        # "" | win | gold10 | gold20 | gold_end | kills | mix20
    player_margin: str = ""      # idem, no Elo por jogador
    margin_k: float = 0.08
    roster: bool = False
    positions: bool = False
    lanes: str = ""              # "" | all | players | heroes
    mastery: bool = False
    mastery_k: float = 10.0
    series_ctx: bool = False
    rest_fatigue: bool = False
    region: bool = False
    meta_window_days: float = 0.0
    meta_half_life_days: float = 0.0
    meta_letters: bool = False

    def __post_init__(self) -> None:
        for name in ("team_margin", "player_margin"):
            v = getattr(self, name)
            if v and v not in MARGIN_SOURCES:
                raise ValueError(f"{name}={v!r}: use uma de {MARGIN_SOURCES}")
        if self.lanes and self.lanes not in LANE_MODES:
            raise ValueError(f"lanes={self.lanes!r}: use uma de {LANE_MODES}")

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "HornOptions":
        data = dict(data or {})
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Opções da fase Q desconhecidas: {sorted(unknown)}")
        return cls(**data)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @property
    def is_default(self) -> bool:
        return self.to_dict() == HornOptions().to_dict()

    @property
    def needs_positions(self) -> bool:
        return self.positions or bool(self.lanes)

    @property
    def needs_details(self) -> bool:
        detail_margin = any(m and m != "win" for m in (self.team_margin, self.player_margin))
        return detail_margin or self.needs_positions or self.mastery or self.series_ctx or self.region

    @property
    def needs_deferred(self) -> bool:
        """Grupos cuja atualização espera a latência de parse (a margem do mapa anterior não espera)."""
        detail_margin = any(m and m != "win" for m in (self.team_margin, self.player_margin))
        return detail_margin or self.needs_positions or self.mastery or self.region

    def feature_names(self) -> Tuple[str, ...]:
        n: List[str] = []
        if self.team_margin:
            n += ["perf_team_rating_diff", "perf_team_games_log_diff"]
        if self.player_margin:
            n += ["perf_player_rating_diff", "perf_player_games_log_diff"]
        if self.roster:
            n += ["lineup_together_diff", "standin_diff"]
        if self.positions:
            n += ["pos_meta_wr_diff", "offrole_diff", "role_conflict_diff"]
        if self.lanes in ("all", "heroes"):
            n += ["lane_hero_diff", "mid_matchup"]
        if self.lanes in ("all", "players"):
            n += ["lane_player_diff"]
        if self.mastery:
            n += ["mastery_diff"]
        if self.series_ctx:
            n += ["series_prev_margin", "series_prev_stomp", "series_hero_repeat_diff"]
        if self.rest_fatigue:
            n += ["rest_days_log_diff", "maps_12h_diff"]
        if self.region:
            n += ["region_rating_diff"]
        if self.meta_window_days > 0 or self.meta_half_life_days > 0:
            n += ["meta_recent_wr_diff"]
        if self.meta_letters:
            n += ["meta_letter_wr_diff"]
        return tuple(n)


# ------------------------------------------------------------------ helpers de Dota

def margin_score(match: Dict[str, Any], source: str) -> float:
    """Placar do Radiant em (0, 1) a partir da fonte de margem; sem a estatística, cai na vitória (0/1)."""
    win = 1.0 if match.get("radiant_win") else 0.0
    if source == "win":
        return win
    d = match.get("detail") or {}
    if source == "kills":
        rs, ds = _num(d.get("radiant_score")), _num(d.get("dire_score"))
        return win if rs is None or ds is None else sigmoid((rs - ds) / 10.0)
    key, scale = {"gold10": ("gold_adv_10", 2000.0), "gold20": ("gold_adv_20", 4000.0),
                  "gold_end": ("gold_adv_end", 8000.0), "mix20": ("gold_adv_20", 4000.0)}[source]
    v = _num(d.get(key))
    if v is None:
        return win
    s = sigmoid(v / scale)
    return 0.5 * win + 0.5 * s if source == "mix20" else s


def derive_positions(players: Sequence[Dict[str, Any]]) -> Optional[List[int]]:
    """Posição (0..4 = pos 1..5) de cada um dos 5 jogadores de um time numa partida JÁ jogada.

    Heurística: os 3 de maior GPM são núcleos (``lane_role`` 1 → pos 1, 2 → pos 2, 3 → pos 3); os outros dois
    são suportes (``lane_role`` 1 → pos 5; 3, 2 ou roaming → pos 4). Conflitos e faltas são resolvidos pelo GPM:
    o núcleo sem vaga de preferência fica com a primeira posição livre entre 1, 2, 3; o suporte de menor GPM
    fica com a pos 5 se ela sobrar.
    """
    if len(players) != 5 or any(_num(p.get("gold_per_min")) is None for p in players):
        return None
    order = sorted(range(5), key=lambda i: -float(players[i]["gold_per_min"]))
    cores, sups = order[:3], order[3:]
    pos: List[Optional[int]] = [None] * 5
    taken: set = set()

    def lr(i: int) -> Optional[int]:
        v = _num(players[i].get("lane_role"))
        return None if v is None else int(v)

    for i in cores:
        pref = {1: 0, 2: 1, 3: 2}.get(lr(i) or 0)
        if pref is not None and pref not in taken:
            pos[i] = pref
            taken.add(pref)
    for i in cores:
        if pos[i] is None:
            p = next(p for p in (0, 1, 2) if p not in taken)
            pos[i] = p
            taken.add(p)
    for i in sorted(sups, key=lambda j: float(players[j]["gold_per_min"]), reverse=True):
        roam = bool(players[i].get("is_roaming"))
        pref = 3 if (roam or lr(i) in (2, 3)) else (4 if lr(i) == 1 else None)
        if pref is not None and pref not in taken:
            pos[i] = pref
            taken.add(pref)
    for i in sorted(sups, key=lambda j: float(players[j]["gold_per_min"]), reverse=True):
        if pos[i] is None:
            p = next(p for p in (3, 4) if p not in taken)
            pos[i] = p
            taken.add(p)
    return [int(p) for p in pos]


def load_cluster_regions(constants_dir: str = DEFAULT_CONSTANTS_DIR) -> Dict[int, int]:
    """cluster → região (``/constants/cluster`` da OpenDota, salvo por Q0a). Vazio se o arquivo não existe."""
    path = os.path.join(constants_dir, "cluster.json")
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    out = {}
    for k, v in (data.items() if isinstance(data, dict) else []):
        try:
            out[int(k)] = int(v)
        except (TypeError, ValueError):
            continue
    return out


def load_patch_letters(constants_dir: str = DEFAULT_CONSTANTS_DIR) -> List[float]:
    """Datas de início dos patches de letra (``patch_letters.json``: ``[{"name": "7.41b", "date": "2026-..."}]``).

    O arquivo não vem da OpenDota e deve ser preenchido a partir das notas públicas de patch. Vazio se ausente.
    """
    path = os.path.join(constants_dir, "patch_letters.json")
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        rows = json.load(f)
    out = []
    for r in rows or []:
        try:
            d = datetime.fromisoformat(str(r["date"]).replace("Z", "+00:00"))
            out.append((d if d.tzinfo else d.replace(tzinfo=timezone.utc)).timestamp())
        except (KeyError, TypeError, ValueError):
            continue
    return sorted(out)


# ------------------------------------------------------------------ estado

class HornState:
    """Estado past-only das features da fase Q. ``features`` antes de ``update`` para cada partida, em ordem."""

    def __init__(self, options: Any = None, meta_prior: float = 20.0, constants_dir: str = DEFAULT_CONSTANTS_DIR,
                 cluster_regions: Optional[Dict[int, int]] = None, patch_letters: Optional[Sequence[float]] = None):
        self.o = options if isinstance(options, HornOptions) else HornOptions.from_dict(options)
        self.meta_prior = float(meta_prior)
        self.constants_dir = constants_dir
        self._cluster_regions = cluster_regions
        self._letters = list(patch_letters) if patch_letters is not None else None
        self.names = self.o.feature_names()
        self.reset()

    # ---------------------------------------------------------- recursos externos

    @property
    def cluster_regions(self) -> Dict[int, int]:
        if self._cluster_regions is None:
            self._cluster_regions = load_cluster_regions(self.constants_dir)
        return self._cluster_regions

    @property
    def letters(self) -> List[float]:
        if self._letters is None:
            self._letters = load_patch_letters(self.constants_dir)
        return self._letters

    def missing_requirements(self) -> List[str]:
        """Arquivos que faltam para as opções ligadas (a variante é pulada pelo runner)."""
        miss = []
        if self.o.region and not self.cluster_regions:
            miss.append(os.path.join(self.constants_dir, "cluster.json") + " (rode scripts/check_q0_data.py)")
        if self.o.meta_letters and not self.letters:
            miss.append(os.path.join(self.constants_dir, "patch_letters.json") + " (datas dos patches de letra)")
        return miss

    def reset(self) -> None:
        self._pending: List[Tuple[float, int, Dict[str, Any]]] = []
        self._seq = 0
        self.team_r: Dict[int, List[float]] = {}
        self.player_r: Dict[int, List[float]] = {}
        self.quad_counts: Dict[frozenset, int] = {}
        self.team_member: Dict[Tuple[int, int], int] = {}
        self.team_n: Dict[int, int] = {}
        self.player_pos: Dict[int, np.ndarray] = {}
        self.hero_pos: Dict[int, np.ndarray] = {}
        self.hero_pos_meta: Dict[Tuple[int, int, int], List[int]] = {}
        self.lane_player: Dict[int, float] = {}
        self.lane_hero: Dict[Tuple[int, int], float] = {}
        self.lane_mean: List[List[float]] = [[0.0, 0.0] for _ in LANES]
        self.mid_pairs: Dict[Tuple[int, int], List[float]] = {}
        self.hero_perf: Dict[int, List[float]] = {}
        self.mastery: Dict[Tuple[int, int], List[float]] = {}
        self.series_last: "OrderedDict[Any, Dict[str, Any]]" = OrderedDict()
        self.team_times: Dict[int, Deque[float]] = {}
        self.team_regions: Dict[int, Dict[int, int]] = {}
        self.region_r: Dict[int, float] = {}
        self.meta_win: Dict[Tuple[int, int], Deque[Tuple[float, int]]] = {}
        self.meta_win_sum: Dict[Tuple[int, int], List[int]] = {}
        self.meta_hl: Dict[Tuple[int, int], List[float]] = {}
        self.meta_letter: Dict[Tuple[int, int], List[int]] = {}

    # ---------------------------------------------------------- fila de latência

    def _flush(self, ts: Optional[float]) -> None:
        if ts is None:
            return
        while self._pending and self._pending[0][0] <= float(ts):
            _, _, m = heapq.heappop(self._pending)
            self._apply_detail(m)

    def flush_all(self) -> None:
        while self._pending:
            _, _, m = heapq.heappop(self._pending)
            self._apply_detail(m)

    # ---------------------------------------------------------- features

    def features(self, match: Dict[str, Any], ts: Optional[float], patch: Optional[int]) -> List[float]:
        if not self.names:
            return []
        self._flush(ts)
        o = self.o
        ts_f = float(ts) if ts is not None else None
        rt, dt = _team(match.get("radiant_team_id")), _team(match.get("dire_team_id"))
        r_accs, d_accs = _ids(match.get("rad_account_ids")), _ids(match.get("dire_account_ids"))
        r_heroes, d_heroes = _ids(match.get("rad_heroes")), _ids(match.get("dire_heroes"))
        r_hba = {int(a): int(h) for a, h in (match.get("rad_hero_by_account") or {}).items()}
        d_hba = {int(a): int(h) for a, h in (match.get("dire_hero_by_account") or {}).items()}
        out: List[float] = []

        if o.team_margin:
            (ra, na), (rd, nd) = self.team_r.get(rt, (0.0, 0)) if rt else (0.0, 0), self.team_r.get(dt, (0.0, 0)) if dt else (0.0, 0)
            out += [ra - rd, math.log1p(na) - math.log1p(nd)]
        if o.player_margin:
            pr, pn = self._lineup_rating(r_accs)
            qr, qn = self._lineup_rating(d_accs)
            out += [pr - qr, pn - qn]
        if o.roster:
            out += [self._together(r_accs) - self._together(d_accs),
                    self._standins(rt, r_accs) - self._standins(dt, d_accs)]

        r_side = self._side_positions(r_hba) if o.needs_positions else None
        d_side = self._side_positions(d_hba) if o.needs_positions else None
        if o.positions:
            a, b = self._position_feats(r_side, patch), self._position_feats(d_side, patch)
            out += [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
        if o.lanes:
            hero_part, player_part, mid = self._lane_feats(r_side, d_side)
            if o.lanes in ("all", "heroes"):
                out += [hero_part, mid]
            if o.lanes in ("all", "players"):
                out += [player_part]
        if o.mastery:
            out += [self._mastery_side(r_hba) - self._mastery_side(d_hba)]
        if o.series_ctx:
            out += list(self._series_feats(match, rt, dt, r_heroes, d_heroes))
        if o.rest_fatigue:
            out += [self._rest(rt, ts_f) - self._rest(dt, ts_f), self._maps_12h(rt, ts_f) - self._maps_12h(dt, ts_f)]
        if o.region:
            out += [self._region_diff(rt, dt)]
        if o.meta_window_days > 0 or o.meta_half_life_days > 0:
            out += [self._meta_recent(r_heroes, patch, ts_f) - self._meta_recent(d_heroes, patch, ts_f)]
        if o.meta_letters:
            out += [self._meta_letter_side(r_heroes, ts_f) - self._meta_letter_side(d_heroes, ts_f)]
        return out

    # componentes ------------------------------------------------------------

    def _lineup_rating(self, accs: Sequence[int]) -> Tuple[float, float]:
        if not accs:
            return 0.0, 0.0
        rs = [self.player_r.get(a, (0.0, 0))[0] for a in accs]
        ns = [math.log1p(self.player_r.get(a, (0.0, 0))[1]) for a in accs]
        return float(np.mean(rs)), float(np.mean(ns))

    def _together(self, accs: Sequence[int]) -> float:
        if len(accs) != 5:
            return 0.0
        best = max(self.quad_counts.get(frozenset(q), 0) for q in itertools.combinations(accs, 4))
        return math.log1p(best)

    def _standins(self, team: Optional[int], accs: Sequence[int]) -> float:
        if not team or self.team_n.get(team, 0) < 10:
            return 0.0
        return float(sum(1 for a in accs if self.team_member.get((team, a), 0) < 3))

    def infer_positions(self, accs: Sequence[int], heroes: Sequence[int]) -> np.ndarray:
        """Permutação de posições (0..4) que maximiza log P(pos | jogador) + log P(pos | herói), Laplace 1."""
        S = np.empty((5, 5))
        for i, (a, h) in enumerate(zip(accs, heroes)):
            pc, hc = self.player_pos.get(a), self.hero_pos.get(h)
            S[i] = np.log((pc + 1.0) / (pc.sum() + 5.0)) if pc is not None else math.log(0.2)
            S[i] += np.log((hc + 1.0) / (hc.sum() + 5.0)) if hc is not None else math.log(0.2)
        return PERMS[int(np.argmax(S[np.arange(5), PERMS].sum(axis=1)))]

    def _side_positions(self, hba: Dict[int, int]) -> Optional[Tuple[List[int], List[int], np.ndarray]]:
        if len(hba) != 5:
            return None
        accs = sorted(hba)
        heroes = [hba[a] for a in accs]
        return accs, heroes, self.infer_positions(accs, heroes)

    def _position_feats(self, side, patch: Optional[int]) -> Tuple[float, float, float]:
        if side is None:
            return 0.0, 0.0, 0.0
        accs, heroes, perm = side
        meta = offrole = conflict = 0.0
        for a, h, p in zip(accs, heroes, perm):
            p = int(p)
            if patch is not None:
                n, w = self.hero_pos_meta.get((int(patch), h, p), (0, 0))
                meta += shrunk(w, n, self.meta_prior) - 0.5
            pc = self.player_pos.get(a)
            if pc is not None and pc.sum() >= 10 and pc[p] / pc.sum() < 0.2:
                offrole += 1.0
            hc = self.hero_pos.get(h)
            if hc is not None and hc.sum() >= 20 and hc[p] / hc.sum() < 0.1:
                conflict += 1.0
        return meta, offrole, conflict

    def _lane_members(self, side, positions: Tuple[int, ...]) -> Tuple[List[int], List[Tuple[int, int]]]:
        accs, heroes, perm = side
        sel = [i for i in range(5) if int(perm[i]) in positions]
        return [accs[i] for i in sel], [(heroes[i], int(perm[i])) for i in sel]

    def _lane_parts(self, r_side, d_side, t: int) -> Tuple[float, float]:
        rp, dp = LANES[t]
        ra, rh = self._lane_members(r_side, rp)
        da, dh = self._lane_members(d_side, dp)
        if not ra or not da:
            return 0.0, 0.0
        player = float(np.mean([self.lane_player.get(a, 0.0) for a in ra]) - np.mean([self.lane_player.get(a, 0.0) for a in da]))
        hero = float(np.mean([self.lane_hero.get(k, 0.0) for k in rh]) - np.mean([self.lane_hero.get(k, 0.0) for k in dh]))
        return hero, player

    def _lane_feats(self, r_side, d_side) -> Tuple[float, float, float]:
        if r_side is None or d_side is None:
            return 0.0, 0.0, 0.0
        hero = player = 0.0
        for t in range(len(LANES)):
            h, p = self._lane_parts(r_side, d_side, t)
            hero += h
            player += p
        _, rh = self._lane_members(r_side, (1,))
        _, dh = self._lane_members(d_side, (1,))
        mid = 0.0
        if rh and dh:
            n, s = self.mid_pairs.get((rh[0][0], dh[0][0]), (0.0, 0.0))
            mid = s / (n + 10.0)
        return hero, player, mid

    def _mastery_side(self, hba: Dict[int, int]) -> float:
        if not hba:
            return 0.0
        k = self.o.mastery_k
        vals = []
        for a, h in hba.items():
            n, s = self.mastery.get((a, h), (0.0, 0.0))
            vals.append(s / (n + k))
        return float(np.mean(vals))

    def _series_feats(self, match, rt, dt, r_heroes, d_heroes) -> Tuple[float, float, float]:
        sid = match.get("series_id")
        prev = self.series_last.get(sid) if sid else None
        if not prev or not rt or not dt or {prev["rad_team"], prev["dire_team"]} != {rt, dt}:
            return 0.0, 0.0, 0.0
        sign = 1.0 if prev["rad_team"] == rt else -1.0
        margin = 0.0
        if prev.get("gold_end") is not None:
            margin = sign * max(-3.0, min(3.0, prev["gold_end"] / 10000.0))
        elif prev.get("kills_diff") is not None:
            margin = sign * max(-3.0, min(3.0, prev["kills_diff"] / 20.0))
        win_sign = 1.0 if prev["winner"] == rt else -1.0
        stomp = win_sign * (1.0 if (prev.get("duration") or 10 ** 9) < STOMP_S else 0.0)
        heroes = prev["heroes"]
        repeat = len(set(r_heroes) & set(heroes.get(rt, ()))) - len(set(d_heroes) & set(heroes.get(dt, ())))
        return margin, stomp, float(repeat)

    def _rest(self, team: Optional[int], ts: Optional[float]) -> float:
        dq = self.team_times.get(team) if team else None
        if not dq or ts is None:
            return math.log1p(30.0)
        return math.log1p(min(60.0, max(0.0, (ts - dq[-1]) / DAY)))

    def _maps_12h(self, team: Optional[int], ts: Optional[float]) -> float:
        dq = self.team_times.get(team) if team else None
        if not dq or ts is None:
            return 0.0
        return float(sum(1 for t in dq if 0 <= ts - t <= 12 * HOUR))

    def _team_region(self, team: Optional[int]) -> Optional[int]:
        tally = self.team_regions.get(team) if team else None
        if not tally or sum(tally.values()) < 5:
            return None
        return max(tally.items(), key=lambda kv: (kv[1], -kv[0]))[0]

    def _region_diff(self, rt: Optional[int], dt: Optional[int]) -> float:
        ra, rd = self._team_region(rt), self._team_region(dt)
        if ra is None or rd is None or ra == rd:
            return 0.0
        return self.region_r.get(ra, 0.0) - self.region_r.get(rd, 0.0)

    def _meta_recent(self, heroes: Sequence[int], patch: Optional[int], ts: Optional[float]) -> float:
        if patch is None or ts is None:
            return 0.0
        k, total = self.meta_prior, 0.0
        for h in heroes:
            key = (int(patch), h)
            if self.o.meta_window_days > 0:
                self._prune_window(key, ts)
                n, w = self.meta_win_sum.get(key, (0, 0))
            else:
                rec = self.meta_hl.get(key)
                n = w = 0.0
                if rec is not None:
                    f = 0.5 ** (max(0.0, ts - rec[2]) / DAY / self.o.meta_half_life_days)
                    n, w = rec[0] * f, rec[1] * f
            total += shrunk(w, n, k) - 0.5
        return total

    def _prune_window(self, key: Tuple[int, int], ts: float) -> None:
        dq = self.meta_win.get(key)
        if not dq:
            return
        s = self.meta_win_sum[key]
        lim = ts - self.o.meta_window_days * DAY
        while dq and dq[0][0] < lim:
            _, won = dq.popleft()
            s[0] -= 1
            s[1] -= won

    def _letter_idx(self, ts: Optional[float]) -> Optional[int]:
        if ts is None or not self.letters:
            return None
        i = bisect_right(self.letters, ts) - 1
        return i if i >= 0 else None

    def _meta_letter_side(self, heroes: Sequence[int], ts: Optional[float]) -> float:
        li = self._letter_idx(ts)
        if li is None:
            return 0.0
        return sum(shrunk(*self.meta_letter.get((li, h), (0, 0))[::-1], k=self.meta_prior) - 0.5 for h in heroes)

    # ---------------------------------------------------------- atualização

    def update(self, match: Dict[str, Any]) -> None:
        if not self.names or match.get("radiant_win") is None:
            return
        self._apply_immediate(match)
        if not self.o.needs_deferred:
            return
        lag = float(self.o.detail_lag_hours or 0.0)
        if lag <= 0:
            self._apply_detail(match)
            return
        end = float(match.get("start_time") or 0) + float(match.get("duration") or 0)
        self._seq += 1
        heapq.heappush(self._pending, (end + lag * HOUR, self._seq, match))

    def _apply_immediate(self, m: Dict[str, Any]) -> None:
        o = self.o
        rad_win = bool(m["radiant_win"])
        ts = _num(m.get("start_time"))
        rt, dt = _team(m.get("radiant_team_id")), _team(m.get("dire_team_id"))
        r_accs, d_accs = _ids(m.get("rad_account_ids")), _ids(m.get("dire_account_ids"))
        r_heroes, d_heroes = _ids(m.get("rad_heroes")), _ids(m.get("dire_heroes"))
        if o.team_margin == "win":
            self._elo_team(rt, dt, 1.0 if rad_win else 0.0)
        if o.player_margin == "win":
            self._elo_players(r_accs, d_accs, 1.0 if rad_win else 0.0)
        if o.roster:
            for team, accs in ((rt, r_accs), (dt, d_accs)):
                if len(accs) == 5:
                    for q in itertools.combinations(accs, 4):
                        fs = frozenset(q)
                        self.quad_counts[fs] = self.quad_counts.get(fs, 0) + 1
                if team:
                    self.team_n[team] = self.team_n.get(team, 0) + 1
                    for a in accs:
                        self.team_member[(team, a)] = self.team_member.get((team, a), 0) + 1
        if o.series_ctx and m.get("series_id") and rt and dt:
            # Margem final do mapa: ao vivo vem do placar final da Steam (kills e patrimônio por jogador), sem
            # depender do parse; por isso entra já, sem a latência de ``detail_lag_hours``.
            det = m.get("detail") or {}
            rs, ds = _num(det.get("radiant_score")), _num(det.get("dire_score"))
            self.series_last[m["series_id"]] = {
                "match_id": int(m.get("match_id") or 0), "rad_team": rt, "dire_team": dt,
                "winner": rt if rad_win else dt, "duration": _num(m.get("duration")),
                "heroes": {rt: tuple(r_heroes), dt: tuple(d_heroes)},
                "gold_end": _num(det.get("gold_adv_end")),
                "kills_diff": None if rs is None or ds is None else rs - ds,
            }
            self.series_last.move_to_end(m["series_id"])
            while len(self.series_last) > 20000:
                self.series_last.popitem(last=False)
        if o.rest_fatigue and ts is not None:
            for team in (rt, dt):
                if team:
                    self.team_times.setdefault(team, deque(maxlen=20)).append(ts)
        if o.region:
            ra, rd = self._team_region(rt), self._team_region(dt)
            if ra is not None and rd is not None and ra != rd:
                e = sigmoid(self.region_r.get(ra, 0.0) - self.region_r.get(rd, 0.0))
                d = 0.03 * ((1.0 if rad_win else 0.0) - e)
                self.region_r[ra] = self.region_r.get(ra, 0.0) + d
                self.region_r[rd] = self.region_r.get(rd, 0.0) - d
        patch = m.get("patch_id")
        if patch is not None and ts is not None:
            patch = int(patch)
            for heroes, won in ((r_heroes, rad_win), (d_heroes, not rad_win)):
                for h in heroes:
                    key = (patch, h)
                    if o.meta_window_days > 0:
                        self.meta_win.setdefault(key, deque()).append((ts, int(won)))
                        s = self.meta_win_sum.setdefault(key, [0, 0])
                        s[0] += 1
                        s[1] += int(won)
                    if o.meta_half_life_days > 0:
                        rec = self.meta_hl.get(key)
                        f = 1.0 if rec is None else 0.5 ** (max(0.0, ts - rec[2]) / DAY / o.meta_half_life_days)
                        n0, w0 = (0.0, 0.0) if rec is None else (rec[0], rec[1])
                        self.meta_hl[key] = [n0 * f + 1.0, w0 * f + float(won), ts]
                    if o.meta_letters:
                        li = self._letter_idx(ts)
                        if li is not None:
                            rec2 = self.meta_letter.setdefault((li, h), [0, 0])
                            rec2[0] += 1
                            rec2[1] += int(won)

    def _apply_detail(self, m: Dict[str, Any]) -> None:
        o = self.o
        rt, dt = _team(m.get("radiant_team_id")), _team(m.get("dire_team_id"))
        if o.team_margin and o.team_margin != "win":
            self._elo_team(rt, dt, margin_score(m, o.team_margin))
        if o.player_margin and o.player_margin != "win":
            self._elo_players(_ids(m.get("rad_account_ids")), _ids(m.get("dire_account_ids")),
                              margin_score(m, o.player_margin))
        det = m.get("detail")
        if det and o.region:
            cl = _num(det.get("cluster"))
            reg = self.cluster_regions.get(int(cl)) if cl is not None else None
            if reg is not None:
                for team in (rt, dt):
                    if team:
                        tally = self.team_regions.setdefault(team, {})
                        tally[reg] = tally.get(reg, 0) + 1
        stats = m.get("player_stats") or []
        if not stats:
            return
        rad = [p for p in stats if p.get("is_radiant")]
        dire = [p for p in stats if not p.get("is_radiant")]
        if o.mastery:
            self._update_mastery(rad + dire)
        if o.needs_positions:
            rpos, dpos = derive_positions(rad), derive_positions(dire)
            patch = m.get("patch_id")
            rad_win = bool(m["radiant_win"])
            for side, pos, won in ((rad, rpos, rad_win), (dire, dpos, not rad_win)):
                if pos is None:
                    continue
                for p, ps in zip(side, pos):
                    a, h = _team(p.get("account_id")), _team(p.get("hero_id"))
                    if a:
                        self.player_pos.setdefault(a, np.zeros(5))[ps] += 1.0
                    if h:
                        self.hero_pos.setdefault(h, np.zeros(5))[ps] += 1.0
                        if patch is not None:
                            rec = self.hero_pos_meta.setdefault((int(patch), h, ps), [0, 0])
                            rec[0] += 1
                            rec[1] += int(won)
            if o.lanes and rpos is not None and dpos is not None:
                self._update_lanes(rad, rpos, dire, dpos)

    def _elo_team(self, rt: Optional[int], dt: Optional[int], s: float) -> None:
        if not rt or not dt:
            return
        a, b = self.team_r.setdefault(rt, [0.0, 0]), self.team_r.setdefault(dt, [0.0, 0])
        d = self.o.margin_k * (s - sigmoid(a[0] - b[0]))
        a[0] += d
        b[0] -= d
        a[1] += 1
        b[1] += 1

    def _elo_players(self, r_accs: Sequence[int], d_accs: Sequence[int], s: float) -> None:
        if not r_accs or not d_accs:
            return
        rr, _ = self._lineup_rating(r_accs)
        dr, _ = self._lineup_rating(d_accs)
        d = self.o.margin_k * (s - sigmoid(rr - dr))
        for accs, sign in ((r_accs, 1.0), (d_accs, -1.0)):
            for a in accs:
                rec = self.player_r.setdefault(a, [0.0, 0])
                rec[0] += sign * d
                rec[1] += 1

    def _update_mastery(self, players: Sequence[Dict[str, Any]]) -> None:
        pending = []
        for p in players:
            a, h = _team(p.get("account_id")), _team(p.get("hero_id"))
            gpm = _num(p.get("gold_per_min"))
            k, d, ast = _num(p.get("kills")), _num(p.get("deaths")), _num(p.get("assists"))
            if not h or gpm is None or k is None or d is None or ast is None:
                continue
            kda = (k + ast) / (d + 1.0)
            st = self.hero_perf.get(h)
            perf = 0.0
            if st is not None and st[0] >= 10:
                sd_g = math.sqrt(st[2] / (st[0] - 1)) if st[2] > 0 else 0.0
                sd_k = math.sqrt(st[4] / (st[0] - 1)) if st[4] > 0 else 0.0
                zg = (gpm - st[1]) / sd_g if sd_g > 0 else 0.0
                zk = (kda - st[3]) / sd_k if sd_k > 0 else 0.0
                perf = 0.5 * (zg + zk)
            if a:
                rec = self.mastery.setdefault((a, h), [0.0, 0.0])
                rec[0] += 1.0
                rec[1] += perf
            pending.append((h, gpm, kda))
        for h, gpm, kda in pending:  # as médias do herói só mudam depois de usar a partida inteira
            st = self.hero_perf.setdefault(h, [0.0, 0.0, 0.0, 0.0, 0.0])
            st[0] += 1.0
            dg = gpm - st[1]
            st[1] += dg / st[0]
            st[2] += dg * (gpm - st[1])
            dk = kda - st[3]
            st[3] += dk / st[0]
            st[4] += dk * (kda - st[3])

    def _update_lanes(self, rad, rpos, dire, dpos) -> None:
        def side_tuple(players, pos):
            accs = [(_team(p.get("account_id")) or 0) for p in players]
            heroes = [(_team(p.get("hero_id")) or 0) for p in players]
            return accs, heroes, np.array(pos)

        gold_r = [_num(p.get("gold_10")) for p in rad]
        gold_d = [_num(p.get("gold_10")) for p in dire]
        if any(g is None for g in gold_r + gold_d):
            return
        r_side, d_side = side_tuple(rad, rpos), side_tuple(dire, dpos)
        mid_err = None
        for t, (rp, dp) in enumerate(LANES):
            ri = [i for i in range(5) if rpos[i] in rp]
            di = [i for i in range(5) if dpos[i] in dp]
            if not ri or not di:
                continue
            outcome = (sum(gold_r[i] for i in ri) - sum(gold_d[i] for i in di)) / 1000.0
            n, s = self.lane_mean[t]
            target = outcome - (s / n if n else 0.0)
            self.lane_mean[t] = [n + 1.0, s + outcome]
            hero, player = self._lane_parts(r_side, d_side, t)
            err = target - (hero + player)
            ra, rh = self._lane_members(r_side, rp)
            da, dh = self._lane_members(d_side, dp)
            for accs, sign in ((ra, 1.0), (da, -1.0)):
                for a in accs:
                    if a:
                        self.lane_player[a] = self.lane_player.get(a, 0.0) + sign * LANE_LR * err / len(accs)
            for keys, sign in ((rh, 1.0), (dh, -1.0)):
                for k in keys:
                    if k[0]:
                        self.lane_hero[k] = self.lane_hero.get(k, 0.0) + sign * LANE_LR * err / len(keys)
            if t == 1:
                mid_err = (rh[0][0], dh[0][0], err)
        if mid_err is not None and mid_err[0] and mid_err[1]:
            a, b, e = mid_err
            for key, v in (((a, b), e), ((b, a), -e)):
                rec = self.mid_pairs.setdefault(key, [0.0, 0.0])
                rec[0] += 1.0
                rec[1] += v
