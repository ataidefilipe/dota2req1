"""D5: modelo de draft com interações de força compartilhada (factorization machine antissimétrica).

    logit = b + w·dense + Σθ(R) − Σθ(D) + syn(R) − syn(D) + (P_R·Q_D − P_D·Q_R)

* ``θ_h``: força individual do herói (equivale ao one-hot ±1 do modelo atual);
* ``syn(T) = ½(|Σ v_h|² − Σ|v_h|²)``: soma dos produtos ⟨v_a, v_b⟩ entre aliados (sinergia de posto baixo);
* ``P_R·Q_D − P_D·Q_R``: counter bilinear de posto baixo entre os times (antissimétrico por construção).

Trocar Radiant e Dire inverte o sinal de tudo, exceto o viés ``b`` (vantagem de lado). Os parâmetros de
interação são compartilhados entre pares, então pares raros herdam força dos vetores de cada herói — é
o que a contagem por par (``HeroPairStats``) não consegue com ~50 mil partidas.

Treino: Adam, BCE ponderada, L2 separado por grupo, parada antecipada numa cauda temporal do treino.
``pretrain`` (opcional) ajusta só a parte de heróis em pubs de rank alto antes do ajuste no pro (D5b).
"""

from __future__ import annotations

import copy
import logging
from typing import Any, Dict, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

N_HERO_SLOTS = 5


def hero_index_matrix(matches: Sequence[Dict[str, Any]], n_heroes: int = 160) -> tuple:
    """(rad, dire) com shape (n, 5) de ids de herói; 0 = posição vazia (padding)."""
    rad = np.zeros((len(matches), N_HERO_SLOTS), dtype=np.int64)
    dire = np.zeros((len(matches), N_HERO_SLOTS), dtype=np.int64)
    for i, m in enumerate(matches):
        for arr, key in ((rad, "rad_heroes"), (dire, "dire_heroes")):
            hs = [int(h) for h in (m.get(key) or []) if 0 < int(h) < n_heroes][:N_HERO_SLOTS]
            arr[i, :len(hs)] = hs
    return rad, dire


def _require_torch():
    try:
        import torch  # noqa: F401
    except ImportError as exc:  # pragma: no cover - torch é dependência do projeto
        raise ImportError("DraftFM precisa do PyTorch (pip install torch).") from exc
    import torch

    return torch


class DraftFM:
    def __init__(
        self,
        n_heroes: int = 160,
        rank: int = 8,
        use_dense: bool = True,
        l2_hero: float = 1e-3,
        l2_factor: float = 3e-3,
        l2_dense: float = 1e-4,
        epochs: int = 40,
        lr: float = 0.02,
        batch_size: int = 1024,
        val_frac: float = 0.1,
        patience: int = 4,
        seed: int = 0,
        init_scale: float = 0.01,
    ):
        self.n_heroes = int(n_heroes)
        self.rank = int(rank)
        self.use_dense = bool(use_dense)
        self.l2_hero, self.l2_factor, self.l2_dense = float(l2_hero), float(l2_factor), float(l2_dense)
        self.epochs, self.lr, self.batch_size = int(epochs), float(lr), int(batch_size)
        self.val_frac, self.patience, self.seed = float(val_frac), int(patience), int(seed)
        self.init_scale = float(init_scale)
        self.mu: Optional[np.ndarray] = None
        self.sd: Optional[np.ndarray] = None
        self.params: Optional[Dict[str, Any]] = None
        self.history: list = []

    # ------------------------------------------------------------------ núcleo

    def _init_params(self, n_dense: int, torch) -> Dict[str, Any]:
        g = torch.Generator().manual_seed(self.seed)

        def rnd(*shape):
            t = torch.randn(*shape, generator=g) * self.init_scale
            t[0] = 0.0  # padding
            return t.requires_grad_(True)

        return {
            "b": torch.zeros(1, requires_grad=True),
            "w": torch.zeros(max(n_dense, 1), requires_grad=True),
            "theta": torch.zeros(self.n_heroes, requires_grad=True),
            "V": rnd(self.n_heroes, self.rank),
            "P": rnd(self.n_heroes, self.rank),
            "Q": rnd(self.n_heroes, self.rank),
        }

    @staticmethod
    def _logit(p: Dict[str, Any], Xd, R, D, use_dense: bool, torch):
        # A linha 0 (padding) de theta/V/P/Q é mantida em zero (init e após cada passo): dispensa máscara.
        theta = p["theta"]
        z = p["b"] + theta[R].sum(1) - theta[D].sum(1)
        if use_dense and Xd is not None and Xd.shape[1] > 0:
            z = z + Xd @ p["w"][: Xd.shape[1]]
        vr, vd = p["V"][R], p["V"][D]

        def syn(v):
            s = v.sum(1)
            return 0.5 * ((s * s).sum(1) - (v * v).sum(1).sum(1))

        z = z + syn(vr) - syn(vd)
        pr, pd_ = p["P"][R].sum(1), p["P"][D].sum(1)
        qr, qd = p["Q"][R].sum(1), p["Q"][D].sum(1)
        return z + (pr * qd).sum(1) - (pd_ * qr).sum(1)

    def _penalty(self, p: Dict[str, Any], fit_dense: bool):
        pen = self.l2_hero * (p["theta"] ** 2).sum()
        pen = pen + self.l2_factor * ((p["V"] ** 2).sum() + (p["P"] ** 2).sum() + (p["Q"] ** 2).sum())
        if fit_dense:
            pen = pen + self.l2_dense * (p["w"] ** 2).sum()
        return pen

    def _train(self, Xd: Optional[np.ndarray], R: np.ndarray, D: np.ndarray, y: np.ndarray,
               w: Optional[np.ndarray], fit_dense: bool, trainable: Sequence[str]) -> None:
        torch = _require_torch()
        torch.manual_seed(self.seed)
        n = len(y)
        n_val = int(round(n * self.val_frac)) if n >= 200 else 0
        tr = np.arange(n - n_val)
        va = np.arange(n - n_val, n)  # cauda temporal: as partidas mais recentes do treino
        t_Xd = torch.tensor(Xd, dtype=torch.float32) if Xd is not None else None
        t_R, t_D = torch.tensor(R), torch.tensor(D)
        t_y = torch.tensor(y, dtype=torch.float32)
        t_w = torch.tensor(w if w is not None else np.ones(n), dtype=torch.float32)
        params = [self.params[k] for k in trainable]
        opt = torch.optim.Adam(params, lr=self.lr)
        bce = torch.nn.functional.binary_cross_entropy_with_logits
        rng = np.random.default_rng(self.seed)
        best, best_state, bad = np.inf, None, 0
        w_sum = float(t_w[: len(tr)].sum()) if len(tr) else 1.0  # tr = prefixo 0..n_tr-1
        self.history = []
        for epoch in range(self.epochs):
            perm = rng.permutation(tr)
            for start in range(0, len(perm), self.batch_size):
                idx = torch.tensor(perm[start:start + self.batch_size])
                xb = t_Xd[idx] if t_Xd is not None else None
                z = self._logit(self.params, xb, t_R[idx], t_D[idx], fit_dense, torch)
                # perda média ponderada + L2 escalado pela fração do lote (equivale a L2 por época)
                loss = (bce(z, t_y[idx], weight=t_w[idx], reduction="sum") / w_sum
                        + self._penalty(self.params, fit_dense) * (len(idx) / max(len(tr), 1)))
                opt.zero_grad()
                loss.backward()
                opt.step()
                with torch.no_grad():
                    for k in ("V", "P", "Q", "theta"):
                        self.params[k][0] = 0.0
            if n_val:
                with torch.no_grad():
                    iv = torch.tensor(va)
                    z = self._logit(self.params, t_Xd[iv] if t_Xd is not None else None, t_R[iv], t_D[iv], fit_dense, torch)
                    v_loss = float(bce(z, t_y[iv], weight=t_w[iv], reduction="sum") / t_w[iv].sum())
                self.history.append(v_loss)
                if v_loss < best - 1e-5:
                    best, bad = v_loss, 0
                    best_state = {k: v.detach().clone() for k, v in self.params.items()}
                else:
                    bad += 1
                    if bad >= self.patience:
                        break
        if best_state is not None:
            with torch.no_grad():
                for k, v in best_state.items():
                    self.params[k].copy_(v)

    # ---------------------------------------------------------------- API

    def _standardize(self, X_dense: Optional[np.ndarray], fit: bool) -> Optional[np.ndarray]:
        if not self.use_dense or X_dense is None:
            return None
        X = np.asarray(X_dense, dtype=np.float64)
        if fit:
            self.mu = X.mean(0)
            self.sd = X.std(0)
            self.sd[self.sd < 1e-9] = 1.0
        return ((X - self.mu) / self.sd).astype(np.float32)

    def pretrain(self, rad: np.ndarray, dire: np.ndarray, y: np.ndarray, sample_weight=None) -> "DraftFM":
        """Ajusta só heróis/interações (sem densas) — p.ex. em pubs de rank alto. Inicializa o ``fit``."""
        torch = _require_torch()
        if self.params is None:
            self.params = self._init_params(0, torch)
        self._train(None, np.asarray(rad), np.asarray(dire), np.asarray(y, dtype=np.float64), sample_weight,
                    fit_dense=False, trainable=("b", "theta", "V", "P", "Q"))
        return self

    def fit(self, X_dense: Optional[np.ndarray], rad: np.ndarray, dire: np.ndarray, y: np.ndarray,
            sample_weight=None) -> "DraftFM":
        torch = _require_torch()
        Xd = self._standardize(X_dense, fit=True)
        n_dense = 0 if Xd is None else Xd.shape[1]
        if self.params is None:
            self.params = self._init_params(n_dense, torch)
        elif self.params["w"].shape[0] < max(n_dense, 1):  # vindo do pretrain (sem densas)
            self.params["w"] = torch.zeros(n_dense, requires_grad=True)
        self._train(Xd, np.asarray(rad), np.asarray(dire), np.asarray(y, dtype=np.float64), sample_weight,
                    fit_dense=Xd is not None, trainable=tuple(self.params.keys()))
        return self

    def decision_function(self, X_dense: Optional[np.ndarray], rad: np.ndarray, dire: np.ndarray) -> np.ndarray:
        torch = _require_torch()
        Xd = self._standardize(X_dense, fit=False)
        with torch.no_grad():
            z = self._logit(self.params, torch.tensor(Xd) if Xd is not None else None,
                            torch.tensor(np.asarray(rad)), torch.tensor(np.asarray(dire)), Xd is not None, torch)
        return z.numpy().astype(np.float64)

    def predict_proba(self, X_dense: Optional[np.ndarray], rad: np.ndarray, dire: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.decision_function(X_dense, rad, dire)))

    def clone_unfitted(self) -> "DraftFM":
        c = copy.copy(self)
        c.params, c.mu, c.sd, c.history = None, None, None, []
        return c

    def pair_synergy(self, a: int, b: int) -> float:
        V = self.params["V"].detach().numpy()
        return float(V[a] @ V[b])

    def pair_counter(self, a: int, b: int) -> float:
        """Contribuição no logit de ``a`` (de um lado) contra ``b`` (do outro): P_a·Q_b − P_b·Q_a."""
        P, Q = self.params["P"].detach().numpy(), self.params["Q"].detach().numpy()
        return float(P[a] @ Q[b] - P[b] @ Q[a])

    def config(self) -> Dict[str, Any]:
        return {"model_type": "fm", "rank": self.rank, "use_dense": self.use_dense, "l2_hero": self.l2_hero,
                "l2_factor": self.l2_factor, "l2_dense": self.l2_dense, "epochs": self.epochs, "lr": self.lr}
