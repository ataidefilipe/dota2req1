"""Modelo de vitória para partidas profissionais (Fase 3).

Treino só com ``pro`` + ``community`` (pubs ficam fora), features densas past-only de
``ProFeatureBuilder`` e heróis em codificação simétrica com regularização mais forte que as
features densas. O modelo de produção é re-treinado com TODOS os dados depois da avaliação
walk-forward (``src/model/walk_forward.py``).

Uso:
    python -m src.model.pro_model train [--no-heroes] [--draft-order] [--model lr|hgb]
"""

import argparse
import json
import logging
import os
from typing import Any, Dict, Optional, Sequence

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ..features.pro_dataset import load_pro_matches
from ..features.pro_features import ProFeatureBuilder

logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = os.path.join("models", "pro_model.joblib")
DEFAULT_STATE_PATH = os.path.join("models", "pro_state.json")
DEFAULT_LEAGUES_PATH = os.path.join("models", "league_tiers.json")
DATASET_WEIGHTS = {"pro": 1.0, "community": 0.5}


class ProWinModel:
    """LR com escalas distintas (regularização efetiva) para features densas e heróis, ou HGB."""

    def __init__(
        self,
        model_type: str = "lr",
        c_dense: float = 1.0,
        c_hero: float = 0.003,
        use_heroes: bool = True,
        hgb_params: Optional[Dict[str, Any]] = None,
        random_state: int = 42,
    ):
        self.model_type = model_type
        self.c_dense = float(c_dense)
        self.c_hero = float(c_hero)
        self.use_heroes = bool(use_heroes)
        self.hgb_params = dict(hgb_params or {"max_iter": 200, "learning_rate": 0.05, "max_depth": 3, "l2_regularization": 1.0})
        self.random_state = random_state
        self.scaler: Optional[StandardScaler] = None
        self.model: Any = None

    @property
    def hero_scale(self) -> float:
        return float(np.sqrt(self.c_hero / self.c_dense))

    def _design(self, X_dense: np.ndarray, X_hero: Optional[np.ndarray]) -> np.ndarray:
        Xd = self.scaler.transform(X_dense)
        if self.use_heroes and X_hero is not None and self.model_type == "lr":
            return np.hstack([Xd, X_hero * self.hero_scale])
        return Xd

    def fit(self, X_dense: np.ndarray, X_hero: Optional[np.ndarray], y: np.ndarray, sample_weight=None) -> "ProWinModel":
        self.scaler = StandardScaler().fit(X_dense)
        X = self._design(X_dense, X_hero)
        if self.model_type == "hgb":
            self.model = HistGradientBoostingClassifier(random_state=self.random_state, **self.hgb_params)
        else:
            self.model = LogisticRegression(C=self.c_dense, max_iter=2000, solver="lbfgs", random_state=self.random_state)
        self.model.fit(X, y, sample_weight=sample_weight)
        return self

    def predict_proba(self, X_dense: np.ndarray, X_hero: Optional[np.ndarray] = None) -> np.ndarray:
        return self.model.predict_proba(self._design(X_dense, X_hero))[:, 1]

    def config(self) -> Dict[str, Any]:
        return {"model_type": self.model_type, "c_dense": self.c_dense, "c_hero": self.c_hero, "use_heroes": self.use_heroes}


def sample_weights(matches: Sequence[Dict[str, Any]], premium_weight: float = 1.0) -> np.ndarray:
    """Peso por dataset; ``premium_weight`` multiplica ligas premium (E5: aproximar do que a Polymarket lista)."""
    w = np.array([DATASET_WEIGHTS.get(m.get("dataset"), 0.5) for m in matches], dtype=np.float64)
    if premium_weight != 1.0:
        prem = np.array([str(m.get("league_tier") or "").lower() == "premium" for m in matches])
        w[prem] *= float(premium_weight)
    return w


def train_production_model(
    db_path: Optional[str] = None,
    model_type: str = "lr",
    use_heroes: bool = True,
    use_draft_order: bool = False,
    c_dense: float = 1.0,
    c_hero: float = 0.003,
    model_path: str = DEFAULT_MODEL_PATH,
    state_path: str = DEFAULT_STATE_PATH,
    leagues_path: str = DEFAULT_LEAGUES_PATH,
    matches: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Treina com todo o histórico e salva modelo + estado das features (para inferência ao vivo)."""
    matches = list(matches) if matches is not None else load_pro_matches(db_path=db_path)
    if len(matches) < 50:
        raise ValueError(f"Poucas partidas para treinar ({len(matches)}).")
    builder = ProFeatureBuilder(use_draft_order=use_draft_order)
    X_dense, X_hero = builder.compute_expanding(matches)
    y = np.array([1 if m["radiant_win"] else 0 for m in matches], dtype=np.int8)
    # Garante que o pickle referencie src.model.pro_model.ProWinModel e nunca __main__.ProWinModel
    model_cls = ProWinModel
    if model_cls.__module__ == "__main__":
        from src.model.pro_model import ProWinModel as _PkgProWinModel
        model_cls = _PkgProWinModel
    model = model_cls(model_type=model_type, c_dense=c_dense, c_hero=c_hero, use_heroes=use_heroes)
    model.fit(X_dense, X_hero, y, sample_weight=sample_weights(matches))

    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "dense_feature_names": list(builder.dense_feature_names),
            "n_matches": len(matches),
            "last_start_time": matches[-1].get("start_time"),
        },
        model_path,
    )
    builder.save(state_path)
    tiers = {str(m["leagueid"]): m.get("league_tier") for m in matches if m.get("leagueid") and m.get("league_tier")}
    with open(leagues_path, "w", encoding="utf-8") as f:
        json.dump(tiers, f)
    info = {"n_matches": len(matches), "model": model.config(), "dense_features": list(builder.dense_feature_names)}
    if model.model_type == "lr":
        coefs = model.model.coef_[0][: len(builder.dense_feature_names)]
        info["dense_coefs"] = {n: round(float(c), 4) for n, c in zip(builder.dense_feature_names, coefs)}
    logger.info(f"Modelo pro salvo em {model_path}: {info}")
    return info


class ProMatchPredictor:
    """Preditor de produção: mesma interface de ``WinPredictor.predict`` usada pelo worker."""

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        state_path: str = DEFAULT_STATE_PATH,
        leagues_path: str = DEFAULT_LEAGUES_PATH,
    ):
        self.model_path = model_path
        self.state_path = state_path
        self.leagues_path = leagues_path
        self.model: Optional[ProWinModel] = None
        self.feature_builder: Optional[ProFeatureBuilder] = None
        self.league_tiers: Dict[str, str] = {}

    def available(self) -> bool:
        return os.path.exists(self.model_path) and os.path.exists(self.state_path)

    def load(self) -> "ProMatchPredictor":
        bundle = joblib.load(self.model_path)
        self.model = bundle["model"]
        self.feature_builder = ProFeatureBuilder.load(self.state_path)
        if os.path.exists(self.leagues_path):
            with open(self.leagues_path, "r", encoding="utf-8") as f:
                self.league_tiers = json.load(f)
        return self

    @property
    def glicko_tracker(self):
        return self.feature_builder.glicko if self.feature_builder else None

    def _match_dict(self, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        league_id = kwargs.get("league_id")
        return {
            "rad_heroes": kwargs.get("radiant_heroes") or [],
            "dire_heroes": kwargs.get("dire_heroes") or [],
            "rad_account_ids": kwargs.get("rad_account_ids") or [],
            "dire_account_ids": kwargs.get("dire_account_ids") or [],
            "radiant_team_id": kwargs.get("radiant_team_id"),
            "dire_team_id": kwargs.get("dire_team_id"),
            "patch_id": kwargs.get("patch_id"),
            "league_tier": kwargs.get("league_tier") or self.league_tiers.get(str(league_id)),
            "series_score_diff": kwargs.get("series_score_diff"),
            "series_prev_winner": kwargs.get("series_prev_winner"),
            "first_pick_side": kwargs.get("first_pick_side"),
            "last_pick_side": kwargs.get("last_pick_side"),
        }

    def predict(self, **kwargs) -> float:
        if self.model is None:
            self.load()
        match = self._match_dict(kwargs)
        dense, hero = self.feature_builder.transform(match, current_ts=kwargs.get("current_ts"))
        return float(self.model.predict_proba(dense.reshape(1, -1), hero.reshape(1, -1))[0])

    def coverage(self, **kwargs) -> Dict[str, Any]:
        return self.feature_builder.glicko.coverage(
            radiant_team_id=kwargs.get("radiant_team_id"),
            dire_team_id=kwargs.get("dire_team_id"),
            rad_account_ids=kwargs.get("rad_account_ids"),
            dire_account_ids=kwargs.get("dire_account_ids"),
            current_ts=kwargs.get("current_ts"),
        )


def main():
    from ..logger import setup_logging

    setup_logging()
    parser = argparse.ArgumentParser(description="Modelo pro (Fase 3)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train", help="Treina o modelo de produção com todo o histórico")
    tr.add_argument("--model", choices=["lr", "hgb"], default="lr")
    tr.add_argument("--no-heroes", action="store_true")
    tr.add_argument("--draft-order", action="store_true", help="Inclui first/last pick (só se o feed ao vivo informar)")
    tr.add_argument("--c-dense", type=float, default=1.0)
    tr.add_argument("--c-hero", type=float, default=0.003)
    args = parser.parse_args()
    if args.cmd == "train":
        info = train_production_model(
            model_type=args.model,
            use_heroes=not args.no_heroes,
            use_draft_order=args.draft_order,
            c_dense=args.c_dense,
            c_hero=args.c_hero,
        )
        print(json.dumps(info, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
