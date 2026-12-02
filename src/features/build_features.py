import logging
import sqlite3
import json
import numpy as np
from scipy import sparse
import joblib
import os
from collections import defaultdict
from ..db.repo import get_db_connection
from ..config import Config
from .composition_features import CompositionFeatureExtractor, FEATURE_NAMES, TEAM_FEATURE_NAMES
from .elo_features import EloTracker, ELO_FEATURE_NAMES
from .filters import MIN_MATCH_DURATION_S

logger = logging.getLogger(__name__)

DEFAULT_MATCHUP_DATASET_WEIGHTS = {
    'pro': 1.0,
    'community': 0.5,
    'public_cm': 0.2,
    'ranked_allpick': 0.15,
}

class DatasetBuilder:
    def __init__(self):
        self.feature_map = {} # feature_name -> index
        self.feature_names = [] # index -> feature_name (for verification)
        self.comp_extractor = CompositionFeatureExtractor(use_static_matchups=False)
        
    def _get_feature_index(self, feature_name):
        if feature_name not in self.feature_map:
            idx = len(self.feature_names)
            self.feature_map[feature_name] = idx
            self.feature_names.append(feature_name)
        return self.feature_map[feature_name]

    def load_raw_data(self, patch_id: int = None, patches: tuple = None, game_modes: tuple = (2, 22), datasets: list = None, min_duration: int = MIN_MATCH_DURATION_S):
        """
        Loads all matches that pass the basic valid flag (target patch(es), allowed game_modes, duration >= min_duration).
        We fetch match_id, radiant_win, patch_id, start_time, game_mode, dataset.
        Then we fetch all draft events for these matches.
        """
        gm_placeholders = ','.join('?' for _ in game_modes)
        if patches:
            patch_placeholders = ','.join('?' for _ in patches)
            patch_clause = f"patch_id IN ({patch_placeholders})"
            params = [*patches, *game_modes]
            patch_label = patches
        else:
            target_patch = patch_id if patch_id is not None else Config.TARGET_PATCH
            patch_clause = "patch_id = ?"
            params = [target_patch, *game_modes]
            patch_label = target_patch

        ds_clause = ""
        if datasets:
            ds_placeholders = ','.join('?' for _ in datasets)
            ds_clause = f" AND dataset IN ({ds_placeholders})"
            params.extend(datasets)
        params.append(int(min_duration))

        query_matches = f"""
            SELECT match_id, radiant_win, patch_id, start_time, game_mode, dataset, radiant_team_id, dire_team_id
            FROM matches
            WHERE {patch_clause} AND game_mode IN ({gm_placeholders}) AND radiant_win IS NOT NULL{ds_clause} AND duration >= ?
            ORDER BY start_time ASC, match_id ASC
        """
        
        with get_db_connection() as conn:
            # 1. Fetch Matches
            cursor = conn.execute(query_matches, params)
            matches = cursor.fetchall()
            
            # matches structure: [(match_id, win, patch, start, game_mode, dataset, rad_tid, dire_tid), ...]
            if not matches:
                logger.warning(f"No matches found in DB for patch(es) {patch_label} (game_modes={game_modes}).")
                return [], [], [], {}

            logger.info(f"Loaded {len(matches)} matches for patch(es) {patch_label} (game_modes={game_modes}). Fetching draft events & players...")
            
            cursor = conn.execute("SELECT match_id, team, hero_id, is_pick FROM draft_events")
            match_events = defaultdict(list)
            for row in cursor:
                match_events[row[0]].append(row)

            players_by_match = defaultdict(lambda: {'rad': [], 'dire': []})
            for mid, slot, acc_id in conn.execute("SELECT match_id, player_slot, account_id FROM match_players ORDER BY player_slot ASC"):
                if acc_id is None:
                    continue
                if slot < 128:
                    players_by_match[mid]['rad'].append(int(acc_id))
                else:
                    players_by_match[mid]['dire'].append(int(acc_id))

            match_ids = [m[0] for m in matches]
            y_list = [1 if m[1] else 0 for m in matches]
            meta_list = [
                {
                    'match_id': m[0],
                    'start_time': m[3],
                    'patch_id': m[2],
                    'game_mode': m[4],
                    'dataset': m[5],
                    'radiant_team_id': m[6],
                    'dire_team_id': m[7],
                    'rad_account_ids': players_by_match[m[0]]['rad'],
                    'dire_account_ids': players_by_match[m[0]]['dire'],
                }
                for m in matches
            ]
                
            return match_ids, y_list, meta_list, match_events

    def build_dataset(self, output_dir='data/processed', patch_id: int = None, patches: tuple = None, game_modes: tuple = (2, 22), datasets: list = None):
        match_ids, y_list, meta_list, match_events = self.load_raw_data(
            patch_id=patch_id,
            patches=patches,
            game_modes=game_modes,
            datasets=datasets,
        )
        
        if not match_ids:
            return

        # Sparse matrix construction using COO format (rows, cols, data)
        rows = []
        cols = []
        data = []
        
        valid_indices = []
        
        for i, mid in enumerate(match_ids):
            events = match_events.get(mid)
            if not events:
                continue
                
            valid_indices.append(i)
            
            # Patch
            patch_id = meta_list[i]['patch_id']
            if patch_id:
                f_name = f"patch_{patch_id}"
                col_idx = self._get_feature_index(f_name)
                rows.append(len(valid_indices)-1)
                cols.append(col_idx)
                data.append(1)

            # Game mode indicator (distinguishes Captain's Mode from Ranked All Pick)
            gm = meta_list[i].get('game_mode')
            if gm is not None:
                col_idx = self._get_feature_index(f"game_mode_{gm}")
                rows.append(len(valid_indices)-1)
                cols.append(col_idx)
                data.append(1)
            
            # Draft
            # team: 0 (Radiant), 1 (Dire)
            # is_pick: 1 (Pick), 0 (Ban)
            for _, team, hero_id, is_pick in events:
                # prefix: rad/dire _ pick/ban _ hero_id
                side = "rad" if team == 0 else "dire"
                type_ = "pick" if is_pick else "ban"
                f_name = f"{side}_{type_}_{hero_id}"
                
                col_idx = self._get_feature_index(f_name)
                rows.append(len(valid_indices)-1)
                cols.append(col_idx)
                data.append(1)

        # Re-align Y and Meta
        y_final = np.array([y_list[i] for i in valid_indices], dtype=np.int8)
        meta_final = [meta_list[i] for i in valid_indices]
        
        # Compute Composition Features (20 static team diffs + 1 expanding past-only matchup_advantage)
        team_deltas = []
        match_records = []
        matchup_weights = []
        for idx_pos, i in enumerate(valid_indices):
            mid = match_ids[i]
            events = match_events.get(mid, [])
            rad_picks = [ev[2] for ev in events if ev[3] == 1 and ev[1] == 0]
            dire_picks = [ev[2] for ev in events if ev[3] == 1 and ev[1] == 1]
            if len(rad_picks) == 5 and len(dire_picks) == 5:
                v_rad = self.comp_extractor.team_vector(rad_picks)
                v_dire = self.comp_extractor.team_vector(dire_picks)
                team_deltas.append(v_rad - v_dire)
            else:
                team_deltas.append(np.zeros(len(TEAM_FEATURE_NAMES), dtype=np.float32))
            ds_name = meta_final[idx_pos].get('dataset')
            match_records.append({
                'rad_picks': rad_picks,
                'dire_picks': dire_picks,
                'radiant_win': bool(y_final[idx_pos]),
                'dataset': ds_name,
            })
            matchup_weights.append(DEFAULT_MATCHUP_DATASET_WEIGHTS.get(ds_name, 1.0))

        team_deltas_arr = np.array(team_deltas, dtype=np.float32)
        matchup_advs = self.comp_extractor.compute_expanding_matchup_advantages(
            match_records,
            prior_c=20.0,
            weights=matchup_weights,
        )
        comp_deltas = np.hstack([team_deltas_arr, matchup_advs[:, None]]).astype(np.float32)

        # Compute Dynamic Team + Roster Elo Features (6 features, strictly past-only)
        elo_records = [
            {
                'match_id': meta_final[idx_pos]['match_id'],
                'start_time': meta_final[idx_pos]['start_time'],
                'dataset': meta_final[idx_pos].get('dataset'),
                'radiant_team_id': meta_final[idx_pos].get('radiant_team_id'),
                'dire_team_id': meta_final[idx_pos].get('dire_team_id'),
                'rad_account_ids': meta_final[idx_pos].get('rad_account_ids'),
                'dire_account_ids': meta_final[idx_pos].get('dire_account_ids'),
                'radiant_win': bool(y_final[idx_pos]),
            }
            for idx_pos in range(len(valid_indices))
        ]
        elo_tracker = EloTracker()
        elo_deltas = elo_tracker.compute_expanding_features(elo_records)

        # Build Sparse Matrix
        n_samples = len(valid_indices)
        n_features = len(self.feature_names)
        
        X = sparse.coo_matrix((data, (rows, cols)), shape=(n_samples, n_features))
        X_csr = X.tocsr()
        
        # Save
        os.makedirs(output_dir, exist_ok=True)
        sparse.save_npz(self._path(output_dir, 'X.npz'), X_csr)
        np.save(self._path(output_dir, 'y.npy'), y_final)
        np.save(self._path(output_dir, 'composition_delta.npy'), comp_deltas)
        np.save(self._path(output_dir, 'elo_delta.npy'), elo_deltas)
        self.comp_extractor.save_matchups(self._path(output_dir, 'matchup_matrix.json'))
        elo_tracker.save(self._path(output_dir, 'elo_state.json'))
        
        with open(self._path(output_dir, 'composition_feature_names.json'), 'w', encoding='utf-8') as f:
            json.dump(list(FEATURE_NAMES), f, indent=2)

        with open(self._path(output_dir, 'elo_feature_names.json'), 'w', encoding='utf-8') as f:
            json.dump(list(ELO_FEATURE_NAMES), f, indent=2)

        with open(self._path(output_dir, 'feature_map.json'), 'w') as f:
            json.dump({'feature_map': self.feature_map, 'feature_names': self.feature_names}, f)
            
        # Also save meta for temporal split
        joblib.dump(meta_final, self._path(output_dir, 'meta.joblib'))
        
        logger.info(f"Dataset built. Sparse Shape: {X_csr.shape} | Comp Shape: {comp_deltas.shape} | Elo Shape: {elo_deltas.shape}. Saved to {output_dir}")

    def _path(self, dir, fname):
        return os.path.join(dir, fname)

if __name__ == "__main__":
    from ..logger import setup_logging
    import argparse
    setup_logging()

    parser = argparse.ArgumentParser(description="Construção de Features Tabulares / Esparsas")
    parser.add_argument("--patch", type=int, default=None, help=f"ID do patch (default: {Config.TARGET_PATCH})")
    parser.add_argument("--patches", type=str, default=None, help="Lista de patches separados por vírgula (ex: 60,61)")
    parser.add_argument("--game-modes", type=str, default="2,22", help="Game modes aceitos separados por vírgula (ex: 2 ou 2,22)")
    parser.add_argument("--datasets", type=str, default=None, help="Datasets filtrados separados por vírgula (opcional)")
    parser.add_argument("--output-dir", type=str, default="data/processed", help="Diretório de saída")
    args = parser.parse_args()

    patches_tuple = tuple(int(x.strip()) for x in args.patches.split(",") if x.strip()) if args.patches else None
    gm_tuple = tuple(int(x.strip()) for x in args.game_modes.split(",") if x.strip())
    ds_list = [x.strip() for x in args.datasets.split(",") if x.strip()] if args.datasets else None

    builder = DatasetBuilder()
    builder.build_dataset(output_dir=args.output_dir, patch_id=args.patch, patches=patches_tuple, game_modes=gm_tuple, datasets=ds_list)

