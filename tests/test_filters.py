import os
import sqlite3
import tempfile
import unittest
from src.config import Config
from src.db import repo, schema
from src.features.filters import is_valid_match

class TestFilters(unittest.TestCase):
    def test_valid_match(self):
        match = {
            'match_id': 1,
            'game_mode': 2,
            'duration': 1801,
            'radiant_win': True,
            'picks_bans': [
                {'is_pick': True, 'team': 0, 'hero_id': i} for i in range(1, 6)
            ] + [
                {'is_pick': True, 'team': 1, 'hero_id': i} for i in range(6, 11)
            ],
            'players': [
                {'player_slot': i, 'leaver_status': 0} for i in range(5)
            ] + [
                {'player_slot': 128 + i, 'leaver_status': 0} for i in range(5)
            ]
        }
        self.assertTrue(is_valid_match(match))

    def test_invalid_game_mode(self):
        match = {
            'match_id': 1,
            'game_mode': 1, # All Pick
            'duration': 2000,
            'radiant_win': True,
            'picks_bans': [{'is_pick': True} for _ in range(10)],
            'players': [{'leaver_status': 0} for _ in range(10)]
        }
        self.assertFalse(is_valid_match(match))

    def test_short_duration(self):
        match = {
            'match_id': 1,
            'game_mode': 2,
            'duration': 1799,
            'radiant_win': True,
            'picks_bans': [{'is_pick': True} for _ in range(10)],
            'players': [{'leaver_status': 0} for _ in range(10)]
        }
        self.assertFalse(is_valid_match(match))

    def test_incomplete_draft(self):
        match = {
            'match_id': 1,
            'game_mode': 2,
            'duration': 2000,
            'radiant_win': True,
            'picks_bans': [{'is_pick': True} for _ in range(9)], # 9 picks
            'players': [{'leaver_status': 0} for _ in range(10)]
        }
        self.assertFalse(is_valid_match(match))

    def test_unbalanced_picks(self):
        match = {
            'match_id': 1,
            'game_mode': 2,
            'duration': 2000,
            'radiant_win': True,
            'picks_bans': [
                {'is_pick': True, 'team': 0, 'hero_id': i} for i in range(1, 7) # 6 radiant
            ] + [
                {'is_pick': True, 'team': 1, 'hero_id': i} for i in range(7, 11) # 4 dire
            ],
            'players': [{'player_slot': i, 'leaver_status': 0} for i in range(10)]
        }
        self.assertFalse(is_valid_match(match))

    def test_duplicate_hero_picks(self):
        match = {
            'match_id': 1,
            'game_mode': 2,
            'duration': 2000,
            'radiant_win': True,
            'picks_bans': [
                {'is_pick': True, 'team': 0, 'hero_id': 1} for _ in range(5) # All hero 1
            ] + [
                {'is_pick': True, 'team': 1, 'hero_id': i} for i in range(2, 7)
            ],
            'players': [{'player_slot': i, 'leaver_status': 0} for i in range(10)]
        }
        self.assertFalse(is_valid_match(match))

    def test_leaver(self):
        match = {
            'match_id': 1,
            'game_mode': 2,
            'duration': 2000,
            'radiant_win': True,
            'picks_bans': [{'is_pick': True} for _ in range(10)],
            'players': [
                {'player_slot': i, 'leaver_status': 0} for i in range(9)
            ] + [
                {'player_slot': 9, 'leaver_status': 1} # Leaver
            ]
        }
        self.assertFalse(is_valid_match(match))

    def test_max_leaver_status(self):
        match = {
            'match_id': 1,
            'game_mode': 2,
            'duration': 2000,
            'radiant_win': True,
            'picks_bans': [
                {'is_pick': True, 'team': 0, 'hero_id': i} for i in range(1, 6)
            ] + [
                {'is_pick': True, 'team': 1, 'hero_id': i} for i in range(6, 11)
            ],
            'players': [
                {'player_slot': i, 'leaver_status': 0} for i in range(5)
            ] + [
                {'player_slot': 128 + i, 'leaver_status': 0} for i in range(4)
            ] + [
                {'player_slot': 132, 'leaver_status': 1}  # Disconnected at end
            ]
        }
        # With max_leaver_status=1, disconnect at end is accepted
        self.assertTrue(is_valid_match(match, max_leaver_status=1))
        # But actual abandon (status=2) is rejected even with max_leaver_status=1
        match['players'][-1]['leaver_status'] = 2
        self.assertFalse(is_valid_match(match, max_leaver_status=1))

    def test_allpick_without_picks_bans_and_rank_filter(self):
        match = {
            'match_id': 99001,
            'game_mode': 22,
            'duration': 2100,
            'radiant_win': True,
            'patch': 61,
            'picks_bans': None,
            'players': [
                {'player_slot': i, 'hero_id': i + 1, 'leaver_status': 0, 'rank_tier': 55}
                for i in range(5)
            ] + [
                {'player_slot': 128 + i, 'hero_id': i + 6, 'leaver_status': 0, 'rank_tier': 52}
                for i in range(5)
            ]
        }
        # Default allowed_game_modes=(2,) rejects All Pick
        self.assertFalse(is_valid_match(match, target_patch=61))
        # Allowing game_mode=22 with min_avg_rank_tier=50 accepts it
        self.assertTrue(is_valid_match(match, target_patch=61, allowed_game_modes=(2, 22), min_avg_rank_tier=50))
        # Higher min_avg_rank_tier rejects it
        self.assertFalse(is_valid_match(match, target_patch=61, allowed_game_modes=(2, 22), min_avg_rank_tier=60))

    def test_save_full_match_synthesizes_allpick_draft_events(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            orig_path = Config.SQLITE_PATH
            Config.SQLITE_PATH = os.path.join(tmpdir, 'test_ap.sqlite')
            try:
                schema.init_db()
                match = {
                    'match_id': 99002,
                    'start_time': 1795500000,
                    'duration': 2000,
                    'radiant_win': False,
                    'game_mode': 22,
                    'lobby_type': 7,
                    'patch': 61,
                    'picks_bans': [{'is_pick': False, 'team': 0, 'hero_id': 11, 'order': 0}],
                    'players': [
                        {'player_slot': i, 'hero_id': i + 1, 'leaver_status': 0, 'rank_tier': 54}
                        for i in range(5)
                    ] + [
                        {'player_slot': 128 + i, 'hero_id': i + 6, 'leaver_status': 0, 'rank_tier': 56}
                        for i in range(5)
                    ]
                }
                ok = repo.save_full_match(match, 'ranked_allpick')
                self.assertTrue(ok)
                conn = sqlite3.connect(Config.SQLITE_PATH)
                try:
                    picks = conn.execute(
                        "SELECT team, hero_id FROM draft_events WHERE match_id = 99002 AND is_pick = 1"
                    ).fetchall()
                    bans = conn.execute(
                        "SELECT team, hero_id FROM draft_events WHERE match_id = 99002 AND is_pick = 0"
                    ).fetchall()
                finally:
                    conn.close()
                self.assertEqual(len(picks), 10)
                self.assertEqual(sum(1 for t, _ in picks if t == 0), 5)
                self.assertEqual(sum(1 for t, _ in picks if t == 1), 5)
                self.assertEqual(len(bans), 1)
            finally:
                Config.SQLITE_PATH = orig_path

if __name__ == '__main__':
    unittest.main()
