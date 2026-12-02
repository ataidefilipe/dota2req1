import logging

logger = logging.getLogger(__name__)

# Duração mínima aceita (s). Partidas pro de 15-25 min são, em geral, atropelos do favorito.
MIN_MATCH_DURATION_S = 600

def is_valid_match(
    match_data: dict,
    target_patch: int = None,
    max_leaver_status: int = 0,
    allowed_game_modes: tuple = (2,),
    min_avg_rank_tier: int = None,
    min_duration: int = None,
) -> bool:
    """
    Validates if a match meets the strict criteria for the dataset:
    1. Game Mode in allowed_game_modes (default: (2,) Captain's Mode; 22 = Ranked All Pick)
    2. Duration >= min_duration (default MIN_MATCH_DURATION_S = 600s; só descarta remakes/jogos abortados.
       O antigo corte de 30 min excluía os atropelos e comprimia as probabilidades do modelo.)
    3. Target radiant_win is boolean (not None)
    4. Picks/Bans: Exactly 10 picks total, 5 per team, no duplicate picked heroes
       (For game_mode == 22 without full picks_bans, falls back to players' hero_id)
    5. Players: Exactly 10 players, no abandons (leaver_status <= max_leaver_status), 5 per team
    6. Patch == target_patch (if target_patch is specified and patch is present)
    7. Avg rank tier >= min_avg_rank_tier (if specified)
    """
    mid = match_data.get('match_id')

    # 0. Patch filter
    if target_patch is not None:
        p = match_data.get('patch')
        if p is not None and p != target_patch:
            logger.debug(f"Match {mid} rejected: patch {p} != {target_patch}")
            return False

    # 1. Game Mode
    game_mode = match_data.get('game_mode')
    if game_mode not in allowed_game_modes:
        logger.debug(f"Match {mid} rejected: game_mode {game_mode} not in {allowed_game_modes}")
        return False

    # 2. Duration
    duration = match_data.get('duration', 0) or 0
    min_dur = MIN_MATCH_DURATION_S if min_duration is None else int(min_duration)
    if duration < min_dur:
        logger.debug(f"Match {mid} rejected: duration {duration} < {min_dur}")
        return False

    # 3. Target
    if match_data.get('radiant_win') is None:
        logger.debug(f"Match {mid} rejected: radiant_win is None")
        return False

    # 4. Players & Leaver Status (checked early so All Pick can fallback to players' hero_id)
    players = match_data.get('players', [])
    if not players:
        logger.debug(f"Match {mid} rejected: no players data")
        return False

    if len(players) != 10:
        logger.debug(f"Match {mid} rejected: {len(players)} players (expected 10)")
        return False

    # Check leaver status (0: finished normally, 1: disconnected at end/GG, >=2: actual abandon/afk)
    for p in players:
        if p.get('leaver_status', 0) > max_leaver_status:
            logger.debug(f"Match {mid} rejected: player {p.get('player_slot')} has leaver_status {p.get('leaver_status')} > {max_leaver_status}")
            return False

    # Check player slot distribution if player_slot is present
    slots = [p.get('player_slot') for p in players if p.get('player_slot') is not None]
    if len(slots) == 10:
        if len(set(slots)) != 10:
            logger.debug(f"Match {mid} rejected: duplicate player_slots")
            return False
        rad_players = [s for s in slots if s < 128]
        dire_players = [s for s in slots if s >= 128]
        if len(rad_players) != 5 or len(dire_players) != 5:
            logger.debug(f"Match {mid} rejected: unbalanced player slots (Radiant: {len(rad_players)}, Dire: {len(dire_players)})")
            return False

    # 5. Min avg rank tier filter (if specified)
    if min_avg_rank_tier is not None:
        player_ranks = [p.get('rank_tier') for p in players if p.get('rank_tier') is not None]
        if player_ranks:
            avg_rank = sum(player_ranks) / len(player_ranks)
        elif match_data.get('avg_rank_tier') is not None:
            avg_rank = float(match_data['avg_rank_tier'])
        else:
            logger.debug(f"Match {mid} rejected: no rank_tier available for min_avg_rank_tier={min_avg_rank_tier}")
            return False
        if avg_rank < min_avg_rank_tier:
            logger.debug(f"Match {mid} rejected: avg_rank_tier {avg_rank:.1f} < {min_avg_rank_tier}")
            return False

    # 6. Draft Completeness & Integrity
    pbs = match_data.get('picks_bans')
    picks = [x for x in pbs if x.get('is_pick')] if pbs else []

    if len(picks) == 10:
        rad_picks = [p for p in picks if p.get('team') == 0]
        dire_picks = [p for p in picks if p.get('team') == 1]
        if (rad_picks or dire_picks) and (len(rad_picks) != 5 or len(dire_picks) != 5):
            logger.debug(f"Match {mid} rejected: unbalanced picks (Radiant: {len(rad_picks)}, Dire: {len(dire_picks)})")
            return False

        hero_ids = [p.get('hero_id') for p in picks if p.get('hero_id') is not None]
        if hero_ids and len(set(hero_ids)) != len(hero_ids):
            logger.debug(f"Match {mid} rejected: duplicate hero in picks")
            return False
    elif game_mode == 22:
        # Ranked All Pick frequentemente não traz picks_bans completos; valida pelos 10 players
        if len(slots) != 10:
            logger.debug(f"Match {mid} rejected: All Pick requires 10 player_slots to validate teams")
            return False
        rad_heroes = [p.get('hero_id') for p in players if p.get('player_slot', 0) < 128]
        dire_heroes = [p.get('hero_id') for p in players if p.get('player_slot', 0) >= 128]
        all_heroes = rad_heroes + dire_heroes
        if any(not h or h <= 0 for h in all_heroes) or len(set(all_heroes)) != 10:
            logger.debug(f"Match {mid} rejected: invalid or duplicate hero_id in All Pick players")
            return False
    else:
        if not pbs:
            logger.debug(f"Match {mid} rejected: no picks_bans")
        else:
            logger.debug(f"Match {mid} rejected: {len(picks)} picks (expected exactly 10)")
        return False

    return True
