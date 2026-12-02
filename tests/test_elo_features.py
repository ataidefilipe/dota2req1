import os
import tempfile
import unittest
import numpy as np

from src.features.elo_features import ELO_FEATURE_NAMES, EloTracker


class TestEloFeatures(unittest.TestCase):
    def test_feature_names_length(self):
        self.assertEqual(len(ELO_FEATURE_NAMES), 6)

    def test_expanding_elo_no_target_leakage(self):
        base_seq = [
            {
                "start_time": 1000 + i * 3600,
                "dataset": "pro",
                "radiant_team_id": 100,
                "dire_team_id": 200,
                "rad_account_ids": [1, 2, 3, 4, 5],
                "dire_account_ids": [6, 7, 8, 9, 10],
                "radiant_win": True,
            }
            for i in range(6)
        ]
        flipped_seq = [dict(m) for m in base_seq]
        flipped_seq[2]["radiant_win"] = False

        t_a = EloTracker()
        t_b = EloTracker()
        feats_a = t_a.compute_expanding_features(base_seq)
        feats_b = t_b.compute_expanding_features(flipped_seq)

        self.assertEqual(feats_a.shape, (6, 6))
        np.testing.assert_array_equal(feats_a[:3], feats_b[:3])
        np.testing.assert_allclose(feats_a[0], np.zeros(6), atol=1e-6)
        self.assertGreater(float(feats_a[3, 0]), float(feats_b[3, 0]))
        self.assertGreater(float(feats_a[3, 2]), float(feats_b[3, 2]))

    def test_antisymmetry(self):
        tracker = EloTracker()
        tracker.compute_expanding_features([
            {
                "start_time": 1000,
                "dataset": "pro",
                "radiant_team_id": 10,
                "dire_team_id": 20,
                "rad_account_ids": [11, 12, 13, 14, 15],
                "dire_account_ids": [21, 22, 23, 24, 25],
                "radiant_win": True,
            }
        ])
        v_ab = tracker.transform(10, 20, [11, 12, 13, 14, 15], [21, 22, 23, 24, 25], current_ts=2000)
        v_ba = tracker.transform(20, 10, [21, 22, 23, 24, 25], [11, 12, 13, 14, 15], current_ts=2000)
        np.testing.assert_allclose(v_ba, -v_ab, atol=1e-6)
        self.assertGreater(float(v_ab[0]), 0.0)

    def test_public_cm_ignored_for_elo(self):
        tracker = EloTracker()
        feats = tracker.compute_expanding_features([
            {
                "start_time": 1000,
                "dataset": "public_cm",
                "radiant_team_id": 10,
                "dire_team_id": 20,
                "rad_account_ids": [1, 2, 3, 4, 5],
                "dire_account_ids": [6, 7, 8, 9, 10],
                "radiant_win": True,
            },
            {
                "start_time": 2000,
                "dataset": "pro",
                "radiant_team_id": 10,
                "dire_team_id": 20,
                "rad_account_ids": [1, 2, 3, 4, 5],
                "dire_account_ids": [6, 7, 8, 9, 10],
                "radiant_win": True,
            },
        ])
        np.testing.assert_allclose(feats[0], np.zeros(6), atol=1e-6)
        np.testing.assert_allclose(feats[1], np.zeros(6), atol=1e-6)

    def test_inactivity_decay(self):
        tracker = EloTracker()
        tracker.compute_expanding_features([
            {
                "start_time": 1_000_000,
                "dataset": "pro",
                "radiant_team_id": 10,
                "dire_team_id": 20,
                "rad_account_ids": [1, 2, 3, 4, 5],
                "dire_account_ids": [6, 7, 8, 9, 10],
                "radiant_win": True,
            }
        ])
        v_fresh = tracker.transform(10, 20, [1, 2, 3, 4, 5], [6, 7, 8, 9, 10], current_ts=1_000_000 + 86400)
        v_stale = tracker.transform(10, 20, [1, 2, 3, 4, 5], [6, 7, 8, 9, 10], current_ts=1_000_000 + 200 * 86400)
        self.assertGreater(abs(float(v_fresh[0])), abs(float(v_stale[0])))
        self.assertGreater(abs(float(v_fresh[2])), abs(float(v_stale[2])))

    def test_serialization_roundtrip(self):
        tracker = EloTracker()
        tracker.compute_expanding_features([
            {
                "start_time": 1000,
                "dataset": "pro",
                "radiant_team_id": 10,
                "dire_team_id": 20,
                "rad_account_ids": [1, 2, 3, 4, 5],
                "dire_account_ids": [6, 7, 8, 9, 10],
                "radiant_win": True,
            }
        ])
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
            path = tmp.name
        try:
            tracker.save(path)
            loaded = EloTracker.load(path)
            v_orig = tracker.transform(10, 20, [1, 2, 3, 4, 5], [6, 7, 8, 9, 10], current_ts=2000)
            v_load = loaded.transform(10, 20, [1, 2, 3, 4, 5], [6, 7, 8, 9, 10], current_ts=2000)
            np.testing.assert_allclose(v_orig, v_load, atol=1e-4)
        finally:
            if os.path.exists(path):
                os.remove(path)


if __name__ == "__main__":
    unittest.main()
