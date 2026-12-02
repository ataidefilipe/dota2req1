import os
import tempfile
import unittest
import joblib
import numpy as np
from scipy import sparse

from src.model.stacked_lr import StackedDraftEloModel


class TestStackedDraftEloModel(unittest.TestCase):
    def test_fit_predict_and_serialization(self):
        rng = np.random.default_rng(42)
        n = 200
        n_draft = 25
        n_elo = 6
        X_draft = sparse.csr_matrix(rng.normal(0, 0.3, size=(n, n_draft)).astype(np.float32))
        X_elo = rng.normal(0, 1.0, size=(n, n_elo)).astype(np.float32)

        logits = 0.8 * X_elo[:, 0] + 0.2 * np.asarray(X_draft[:, 0].todense()).ravel()
        probs_true = 1.0 / (1.0 + np.exp(-logits))
        y = (rng.uniform(size=n) < probs_true).astype(np.int64)

        model = StackedDraftEloModel(c_draft=0.05, c_elo=0.1, c_meta=1.0, n_oof_folds=5)
        model.fit(X_draft, X_elo, y)

        self.assertEqual(model.n_draft_features, n_draft)
        self.assertEqual(model.n_elo_features, n_elo)
        self.assertEqual(model.n_features_in_, n_draft + n_elo)

        X_full = sparse.hstack([X_draft, sparse.csr_matrix(X_elo)], format="csr")
        probs = model.predict_proba(X_full)
        self.assertEqual(probs.shape, (n, 2))
        np.testing.assert_allclose(probs.sum(axis=1), np.ones(n), atol=1e-6)
        self.assertTrue(((probs >= 0.0) & (probs <= 1.0)).all())

        p_d, p_e, p_s = model.predict_components(X_full)
        self.assertEqual(p_d.shape, (n,))
        self.assertEqual(p_e.shape, (n,))
        np.testing.assert_allclose(p_s, probs[:, 1], atol=1e-6)

        with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as tmp:
            path = tmp.name
        try:
            joblib.dump(model, path)
            loaded = joblib.load(path)
            probs_loaded = loaded.predict_proba(X_full)
            np.testing.assert_allclose(probs, probs_loaded, atol=1e-6)
        finally:
            if os.path.exists(path):
                os.remove(path)


if __name__ == "__main__":
    unittest.main()
