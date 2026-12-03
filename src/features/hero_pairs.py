"""Sinergias e counters de heróis, estritamente past-only (E9 / T19).

Por que existe: a codificação simétrica de heróis (+1/−1 por herói) só mede a força individual de
cada herói; o draft pro é decidido por **pares** — combos do mesmo time (sinergia) e confrontos
diretos (counter). Aqui cada par acumula vitórias/jogos com:

* **decaimento exponencial** no tempo (meia-vida configurável), porque o valor de um par muda a
  cada patch;
* **shrinkage** para 0,5 com ``prior`` jogos fictícios, porque a maioria dos pares tem poucos jogos.

Features (antissimétricas — trocar Radiant/Dire inverte o sinal):
* ``hero_synergy_diff`` = média(sinergia dos 10 pares do Radiant) − média(dos 10 do Dire);
* ``hero_counter_diff`` = média, sobre os 25 confrontos Radiant×Dire, de (win rate do herói
  Radiant contra o herói Dire − 0,5).

Só é usado quando ``ProFeatureBuilder(use_hero_pairs=True)``; o modelo de produção não muda.
Segundo o plano, só vale investir aqui se o E4 mostrar que o mercado reage devagar ao draft.
"""

from itertools import combinations
from typing import Any, Dict, List, Optional, Sequence, Tuple

DAY = 86400.0


class HeroPairStats:
    def __init__(self, half_life_days: float = 120.0, prior: float = 10.0):
        self.half_life_days = float(half_life_days)
        self.prior = float(prior)
        # (h1, h2) com h1 < h2 → [n, wins, last_ts] (mesmo time)
        self.synergy: Dict[Tuple[int, int], List[float]] = {}
        # (a, b) com a < b → [n, wins_de_a, last_ts] (times opostos)
        self.counter: Dict[Tuple[int, int], List[float]] = {}

    # ----------------------------------------------------------------- helpers

    def _decay(self, last_ts: Optional[float], ts: Optional[float]) -> float:
        if last_ts is None or ts is None or self.half_life_days <= 0:
            return 1.0
        days = max(0.0, (float(ts) - float(last_ts)) / DAY)
        return 0.5 ** (days / self.half_life_days)

    def _shrunk(self, n: float, w: float) -> float:
        k = self.prior
        return (w + 0.5 * k) / (n + k)

    def _syn_value(self, a: int, b: int, ts: Optional[float]) -> float:
        key = (a, b) if a < b else (b, a)
        rec = self.synergy.get(key)
        if rec is None:
            return 0.0
        f = self._decay(rec[2], ts)
        return self._shrunk(rec[0] * f, rec[1] * f) - 0.5

    def _counter_value(self, a: int, b: int, ts: Optional[float]) -> float:
        """Win rate (com shrinkage) do herói ``a`` contra o herói ``b``, centrado em 0."""
        if a == b:
            return 0.0
        key, a_first = ((a, b), True) if a < b else ((b, a), False)
        rec = self.counter.get(key)
        if rec is None:
            return 0.0
        f = self._decay(rec[2], ts)
        wr_first = self._shrunk(rec[0] * f, rec[1] * f)
        return (wr_first if a_first else 1.0 - wr_first) - 0.5

    # ---------------------------------------------------------------- features

    def team_synergy(self, heroes: Sequence[int], ts: Optional[float] = None) -> float:
        pairs = list(combinations(sorted(set(heroes)), 2))
        if not pairs:
            return 0.0
        return sum(self._syn_value(a, b, ts) for a, b in pairs) / len(pairs)

    def features(self, rad: Sequence[int], dire: Sequence[int], ts: Optional[float] = None) -> Tuple[float, float]:
        syn = self.team_synergy(rad, ts) - self.team_synergy(dire, ts)
        cross = [(r, d) for r in rad for d in dire if r != d]
        counter = sum(self._counter_value(r, d, ts) for r, d in cross) / len(cross) if cross else 0.0
        return float(syn), float(counter)

    # ------------------------------------------------------------------ update

    def _bump(self, table: Dict[Tuple[int, int], List[float]], key: Tuple[int, int], win: float, ts: Optional[float]) -> None:
        rec = table.get(key)
        if rec is None:
            table[key] = [1.0, float(win), ts]
            return
        f = self._decay(rec[2], ts)
        table[key] = [rec[0] * f + 1.0, rec[1] * f + float(win), ts if ts is not None else rec[2]]

    def update(self, rad: Sequence[int], dire: Sequence[int], radiant_win: bool, ts: Optional[float] = None) -> None:
        for heroes, won in ((rad, radiant_win), (dire, not radiant_win)):
            for a, b in combinations(sorted(set(heroes)), 2):
                self._bump(self.synergy, (a, b), 1.0 if won else 0.0, ts)
        for r in rad:
            for d in dire:
                if r == d:
                    continue
                if r < d:
                    self._bump(self.counter, (r, d), 1.0 if radiant_win else 0.0, ts)
                else:
                    self._bump(self.counter, (d, r), 0.0 if radiant_win else 1.0, ts)

    def reset(self) -> None:
        self.synergy.clear()
        self.counter.clear()

    # ------------------------------------------------------------ serialização

    def to_dict(self) -> Dict[str, Any]:
        return {
            "half_life_days": self.half_life_days,
            "prior": self.prior,
            "synergy": [[int(a), int(b), round(float(n), 4), round(float(w), 4), None if t is None else float(t)]
                        for (a, b), (n, w, t) in self.synergy.items()],
            "counter": [[int(a), int(b), round(float(n), 4), round(float(w), 4), None if t is None else float(t)]
                        for (a, b), (n, w, t) in self.counter.items()],
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "HeroPairStats":
        data = data or {}
        obj = cls(half_life_days=float(data.get("half_life_days", 120.0)), prior=float(data.get("prior", 10.0)))
        obj.synergy = {(int(a), int(b)): [float(n), float(w), t] for a, b, n, w, t in data.get("synergy") or []}
        obj.counter = {(int(a), int(b)): [float(n), float(w), t] for a, b, n, w, t in data.get("counter") or []}
        return obj
