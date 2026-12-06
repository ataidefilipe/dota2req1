"""Regressão logística com offset e o modelo em duas etapas da fase Q (Q8, ``docs/PLANO_FASE_Q.md``).

* ``OffsetLogit``: LR com L2 e offset fixo no logit. Mesmo objetivo do ``LogisticRegression(lbfgs)`` do
  sklearn: ``0,5·||β||² + C·Σ wᵢ·perdaᵢ`` (intercepto sem penalidade).
* ``TwoStageModel``:
  1. etapa 1: LR só com as features de força pré-draft → logit da força;
  2. etapa 2: LR com esse logit como **offset**, sobre as features de draft e os heróis (escala de
     regularização dos heróis igual à do ``ProWinModel``). O offset do treino vem de validação cruzada
     (``crossfit`` dobras), para a etapa 2 não aprender em cima de um logit superajustado;
  3. opcional (``scale_by``): o peso do logit do draft varia por tier (``tier``) ou por faixa de
     |logit da força| (``even``: parelho < 0,4 ≤ médio < 1,0 ≤ favorito).
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
from scipy.optimize import minimize

EVEN_EDGES = (0.4, 1.0)
TIER_LEVELS = ("premium", "professional", "other")


def _log1pexp(z: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, z)


def _sig(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * z))


class OffsetLogit:
    def __init__(self, C: float = 1.0, fit_intercept: bool = True, standardize: bool = True, max_iter: int = 500):
        self.C = float(C)
        self.fit_intercept = bool(fit_intercept)
        self.standardize = bool(standardize)
        self.max_iter = int(max_iter)
        self.mu_: Optional[np.ndarray] = None
        self.sd_: Optional[np.ndarray] = None
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0

    def _x(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[:, None]
        return (X - self.mu_) / self.sd_ if self.standardize else X

    def fit(self, X: np.ndarray, y: np.ndarray, offset: Optional[np.ndarray] = None,
            sample_weight: Optional[np.ndarray] = None) -> "OffsetLogit":
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[:, None]
        n, p = X.shape
        if self.standardize:
            self.mu_ = X.mean(axis=0)
            sd = X.std(axis=0)
            self.sd_ = np.where(sd > 1e-12, sd, 1.0)
        Z = self._x(X)
        y = np.asarray(y, dtype=np.float64)
        off = np.zeros(n) if offset is None else np.asarray(offset, dtype=np.float64)
        w = np.ones(n) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        C = self.C
        fi = self.fit_intercept

        def obj(theta: np.ndarray):
            b0 = theta[0] if fi else 0.0
            beta = theta[1:] if fi else theta
            z = off + b0 + Z @ beta
            loss = C * np.sum(w * (_log1pexp(z) - y * z)) + 0.5 * beta @ beta
            r = C * w * (_sig(z) - y)
            g_beta = Z.T @ r + beta
            grad = np.concatenate([[r.sum()], g_beta]) if fi else g_beta
            return loss, grad

        theta0 = np.zeros(p + (1 if fi else 0))
        res = minimize(obj, theta0, jac=True, method="L-BFGS-B", options={"maxiter": self.max_iter})
        theta = res.x
        self.intercept_ = float(theta[0]) if fi else 0.0
        self.coef_ = theta[1:] if fi else theta
        return self

    def decision_function(self, X: np.ndarray, offset: Optional[np.ndarray] = None) -> np.ndarray:
        Z = self._x(X)
        z = self.intercept_ + Z @ self.coef_
        return z if offset is None else z + np.asarray(offset, dtype=np.float64)

    def predict_proba(self, X: np.ndarray, offset: Optional[np.ndarray] = None) -> np.ndarray:
        return _sig(self.decision_function(X, offset))


def scale_groups(kind: Optional[str], strength_logit: np.ndarray, tiers: Optional[Sequence[Any]]) -> Optional[np.ndarray]:
    """Grupo de cada partida para o peso do draft (etapa 3); None = sem etapa 3."""
    if not kind:
        return None
    if kind == "tier":
        t = np.array([str(x or "").lower() for x in (tiers if tiers is not None else [""] * len(strength_logit))])
        return np.where(t == "premium", 0, np.where(t == "professional", 1, 2))
    if kind == "even":
        a = np.abs(np.asarray(strength_logit, dtype=np.float64))
        return np.digitize(a, EVEN_EDGES)
    raise ValueError(f"scale_by desconhecido: {kind}")


class TwoStageModel:
    """Força (etapa 1) como offset; draft (etapa 2) no resíduo; peso do draft por grupo (etapa 3, opcional)."""

    def __init__(self, strength_cols: Sequence[int], draft_cols: Sequence[int], c_strength: float = 1.0,
                 c_draft: float = 1.0, c_hero: float = 0.003, use_heroes: bool = True, crossfit: int = 3,
                 scale_by: Optional[str] = None, c_scale: float = 10.0):
        self.strength_cols = list(strength_cols)
        self.draft_cols = list(draft_cols)
        self.c_strength = float(c_strength)
        self.c_draft = float(c_draft)
        self.c_hero = float(c_hero)
        self.use_heroes = bool(use_heroes)
        self.crossfit = int(crossfit)
        self.scale_by = scale_by
        self.c_scale = float(c_scale)

    @property
    def hero_scale(self) -> float:
        return float(np.sqrt(self.c_hero / self.c_draft))

    def _draft_design(self, X: np.ndarray, H: Optional[np.ndarray]) -> np.ndarray:
        Xd = X[:, self.draft_cols] if self.draft_cols else np.zeros((len(X), 0))
        if self.use_heroes and H is not None:
            return Xd, H * self.hero_scale
        return Xd, None

    def _draft_matrix(self, X: np.ndarray, H: Optional[np.ndarray], fit: bool) -> np.ndarray:
        Xd, Hs = self._draft_design(X, H)
        if fit:
            self.d_mu_ = Xd.mean(axis=0) if Xd.shape[1] else np.zeros(0)
            sd = Xd.std(axis=0) if Xd.shape[1] else np.zeros(0)
            self.d_sd_ = np.where(sd > 1e-12, sd, 1.0)
        Xs = (Xd - self.d_mu_) / self.d_sd_ if Xd.shape[1] else Xd
        return np.hstack([Xs, Hs]) if Hs is not None else Xs

    def fit(self, X: np.ndarray, H: Optional[np.ndarray], y: np.ndarray, sample_weight: Optional[np.ndarray] = None,
            tiers: Optional[Sequence[Any]] = None) -> "TwoStageModel":
        X = np.asarray(X, dtype=np.float64)
        n = len(X)
        w = np.ones(n) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        Xs = X[:, self.strength_cols]
        self.stage1_ = OffsetLogit(C=self.c_strength).fit(Xs, y, sample_weight=w)
        if self.crossfit >= 2 and n >= 10 * self.crossfit:
            off = np.zeros(n)
            fold = np.arange(n) % self.crossfit
            for k in range(self.crossfit):
                tr, te = fold != k, fold == k
                m = OffsetLogit(C=self.c_strength).fit(Xs[tr], y[tr], sample_weight=w[tr])
                off[te] = m.decision_function(Xs[te])
        else:
            off = self.stage1_.decision_function(Xs)
        D = self._draft_matrix(X, H, fit=True)
        self.stage2_ = OffsetLogit(C=self.c_draft, standardize=False).fit(D, y, offset=off, sample_weight=w)
        self.stage3_ = None
        groups = scale_groups(self.scale_by, off, tiers)
        if groups is not None:
            dl = self.stage2_.decision_function(D) - self.stage2_.intercept_
            G = np.zeros((n, int(groups.max()) + 1 if len(groups) else 1))
            G[np.arange(n), groups] = dl
            self.n_groups_ = G.shape[1]
            # z = força + intercepto + draft·(1 + βg): a penalidade puxa o peso do draft para 1, não para 0
            off3 = off + self.stage2_.intercept_ + dl
            self.stage3_ = OffsetLogit(C=self.c_scale, standardize=False, fit_intercept=False).fit(
                G, y, offset=off3, sample_weight=w)
        return self

    def decision_function(self, X: np.ndarray, H: Optional[np.ndarray] = None,
                          tiers: Optional[Sequence[Any]] = None) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        s = self.stage1_.decision_function(X[:, self.strength_cols])
        D = self._draft_matrix(X, H, fit=False)
        if self.stage3_ is None:
            return self.stage2_.decision_function(D, offset=s)
        dl = self.stage2_.decision_function(D) - self.stage2_.intercept_
        groups = scale_groups(self.scale_by, s, tiers)
        G = np.zeros((len(X), self.n_groups_))
        g = np.clip(groups, 0, self.n_groups_ - 1)
        G[np.arange(len(X)), g] = dl
        return s + self.stage2_.intercept_ + G @ (1.0 + self.stage3_.coef_)

    def predict_proba(self, X: np.ndarray, H: Optional[np.ndarray] = None,
                      tiers: Optional[Sequence[Any]] = None) -> np.ndarray:
        return _sig(self.decision_function(X, H, tiers))

    def draft_weights(self) -> Optional[np.ndarray]:
        return None if self.stage3_ is None else 1.0 + self.stage3_.coef_
