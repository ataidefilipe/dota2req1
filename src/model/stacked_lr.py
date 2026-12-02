import numpy as np
from scipy import sparse
from scipy.special import logit
from sklearn.linear_model import LogisticRegression


class StackedDraftEloModel:
    """
    Meta-modelo em 2 níveis (chronological out-of-fold stacking) combinando:
    - Nivel 1a: modelo de Draft (one-hot picks/bans/patch + 21 features de composicao, fortemente regularizado)
    - Nivel 1b: modelo de Elo (6 features dinamicas de Team + Roster Elo)
    - Nivel 2: regressao logistica sobre [logit(P_draft), logit(P_elo)]
    """

    def __init__(
        self,
        c_draft: float = 0.01,
        c_elo: float = 0.05,
        c_meta: float = 1.0,
        n_oof_folds: int = 5,
        random_state: int = 42,
    ):
        self.c_draft = float(c_draft)
        self.c_elo = float(c_elo)
        self.c_meta = float(c_meta)
        self.n_oof_folds = int(n_oof_folds)
        self.random_state = int(random_state)

        self.draft_model: LogisticRegression = None
        self.elo_model: LogisticRegression = None
        self.meta_model: LogisticRegression = None
        self.n_draft_features: int = 0
        self.n_elo_features: int = 0
        self.n_features_in_: int = 0

    @staticmethod
    def _clip_logit(probs: np.ndarray) -> np.ndarray:
        return logit(np.clip(probs, 1e-6, 1.0 - 1e-6))

    def fit(self, X_draft, X_elo, y, sample_weight=None) -> "StackedDraftEloModel":
        X_elo_arr = X_elo.toarray() if sparse.issparse(X_elo) else np.asarray(X_elo, dtype=np.float32)
        y_arr = np.asarray(y)
        n_samples = len(y_arr)
        sw = np.asarray(sample_weight, dtype=np.float32) if sample_weight is not None else None

        oof_draft = np.full(n_samples, np.nan, dtype=np.float64)
        oof_elo = np.full(n_samples, np.nan, dtype=np.float64)
        fold_size = max(1, n_samples // self.n_oof_folds)

        for k in range(1, self.n_oof_folds):
            split_start = k * fold_size
            split_end = (k + 1) * fold_size if k < self.n_oof_folds - 1 else n_samples
            if split_start >= n_samples or split_start >= split_end:
                continue

            f_tr = slice(0, split_start)
            f_va = slice(split_start, split_end)
            y_tr_fold = y_arr[f_tr]
            if len(np.unique(y_tr_fold)) < 2:
                continue

            sw_fold = sw[f_tr] if sw is not None else None

            clf_d = LogisticRegression(C=self.c_draft, max_iter=1000, solver="lbfgs", random_state=self.random_state)
            clf_d.fit(X_draft[f_tr], y_tr_fold, sample_weight=sw_fold)
            oof_draft[f_va] = self._clip_logit(clf_d.predict_proba(X_draft[f_va])[:, 1])

            clf_e = LogisticRegression(C=self.c_elo, max_iter=1000, solver="lbfgs", random_state=self.random_state)
            clf_e.fit(X_elo_arr[f_tr], y_tr_fold, sample_weight=sw_fold)
            oof_elo[f_va] = self._clip_logit(clf_e.predict_proba(X_elo_arr[f_va])[:, 1])

        valid_oof = ~np.isnan(oof_draft) & ~np.isnan(oof_elo)
        if valid_oof.sum() >= 20 and len(np.unique(y_arr[valid_oof])) >= 2:
            meta_X = np.column_stack([oof_draft[valid_oof], oof_elo[valid_oof]])
            sw_meta = sw[valid_oof] if sw is not None else None
            self.meta_model = LogisticRegression(
                C=self.c_meta, max_iter=1000, solver="lbfgs", random_state=self.random_state
            )
            self.meta_model.fit(meta_X, y_arr[valid_oof], sample_weight=sw_meta)
        else:
            # Fallback uniforme caso o dataset seja muito pequeno para OOF cronológico
            self.meta_model = LogisticRegression(
                C=self.c_meta, max_iter=1000, solver="lbfgs", random_state=self.random_state
            )
            self.meta_model.fit(np.array([[-1.0, -1.0], [1.0, 1.0]]), np.array([0, 1]))

        self.draft_model = LogisticRegression(
            C=self.c_draft, max_iter=1000, solver="lbfgs", random_state=self.random_state
        )
        self.draft_model.fit(X_draft, y_arr, sample_weight=sw)

        self.elo_model = LogisticRegression(
            C=self.c_elo, max_iter=1000, solver="lbfgs", random_state=self.random_state
        )
        self.elo_model.fit(X_elo_arr, y_arr, sample_weight=sw)

        self.n_draft_features = int(X_draft.shape[1])
        self.n_elo_features = int(X_elo_arr.shape[1])
        self.n_features_in_ = self.n_draft_features + self.n_elo_features
        return self

    def _split_features(self, X):
        X_draft = X[:, : self.n_draft_features]
        X_elo = X[:, self.n_draft_features :]
        if sparse.issparse(X_elo):
            X_elo = X_elo.toarray()
        else:
            X_elo = np.asarray(X_elo, dtype=np.float32)
        return X_draft, X_elo

    def predict_components(self, X):
        X_draft, X_elo = self._split_features(X)
        p_draft = self.draft_model.predict_proba(X_draft)[:, 1]
        p_elo = self.elo_model.predict_proba(X_elo)[:, 1]
        meta_X = np.column_stack([self._clip_logit(p_draft), self._clip_logit(p_elo)])
        p_stacked = self.meta_model.predict_proba(meta_X)[:, 1]
        return p_draft, p_elo, p_stacked

    def predict_proba(self, X) -> np.ndarray:
        _, _, p_stacked = self.predict_components(X)
        return np.column_stack([1.0 - p_stacked, p_stacked])

    @property
    def meta_weights(self) -> dict:
        return {
            "draft": round(float(self.meta_model.coef_[0][0]), 4),
            "elo": round(float(self.meta_model.coef_[0][1]), 4),
            "intercept": round(float(self.meta_model.intercept_[0]), 4),
        }
