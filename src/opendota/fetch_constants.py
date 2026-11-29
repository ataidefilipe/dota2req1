import argparse
import json
import os
import logging
from collections import defaultdict
from datetime import datetime
from .client import OpenDotaClient
from ..db import repo

logger = logging.getLogger(__name__)


def _parse_team_heroes(team_val) -> list:
    if isinstance(team_val, list):
        return [int(h) for h in team_val if h and int(h) > 0]
    if isinstance(team_val, str):
        return [int(h.strip()) for h in team_val.split(',') if h.strip() and int(h.strip()) > 0]
    return []


def fetch_synergies(
    client: OpenDotaClient = None,
    output_dir: str = 'data',
    min_start_time: int = None,
    pages: int = 150,
    min_rank: int = 50,
):
    """
    Constrói data/constants/synergies.json agregando pares de aliados de /publicMatches.
    Calcula win rate Bayesiano (C=20, prior=0.50) por herói e por par, derivando:
        synergy = wr_pair - (wr_h1 + wr_h2 - 0.5)
    """
    if client is None:
        client = OpenDotaClient()

    constants_dir = os.path.join(output_dir, 'constants')
    os.makedirs(constants_dir, exist_ok=True)

    # Tentar inferir min_start_time do patch mais recente caso não informado
    if min_start_time is None:
        patch_path = os.path.join(constants_dir, 'patch.json')
        if os.path.exists(patch_path):
            try:
                with open(patch_path, 'r', encoding='utf-8') as f:
                    patches = json.load(f)
                if patches:
                    latest = max(patches, key=lambda p: p.get('id', 0))
                    dt = datetime.fromisoformat(latest['date'].replace('Z', '+00:00'))
                    min_start_time = int(dt.timestamp())
                    logger.info(f"Sinergias filtradas a partir do Patch {latest.get('name')} (id={latest.get('id')}, ts={min_start_time}).")
            except Exception as e:
                logger.warning(f"Não foi possível inferir timestamp do patch em patch.json: {e}")

    hero_games = defaultdict(int)
    hero_wins = defaultdict(int)
    pair_games = defaultdict(int)
    pair_wins = defaultdict(int)
    matches_used = 0

    def _accumulate_match(rad, dire, rad_win):
        nonlocal matches_used
        if len(rad) != 5 or len(dire) != 5 or len(set(rad)) != 5 or len(set(dire)) != 5:
            return False
        matches_used += 1
        for team_heroes, won in ((rad, rad_win), (dire, not rad_win)):
            for h in team_heroes:
                hero_games[h] += 1
                if won:
                    hero_wins[h] += 1
            for i in range(5):
                for j in range(i + 1, 5):
                    h1, h2 = team_heroes[i], team_heroes[j]
                    pair_games[(h1, h2)] += 1
                    pair_games[(h2, h1)] += 1
                    if won:
                        pair_wins[(h1, h2)] += 1
                        pair_wins[(h2, h1)] += 1
        return True

    # Preferência: OpenDota Explorer em public_matches (1 query traz dezenas de milhares de jogos do patch)
    explorer_ok = False
    if min_start_time is not None:
        sql = (
            "SELECT radiant_team, dire_team, radiant_win "
            "FROM public_matches "
            f"WHERE start_time >= {int(min_start_time)} "
            "AND duration >= 1800 AND game_mode = 22 AND lobby_type = 7 "
            f"AND avg_rank_tier >= {int(min_rank)} "
            "ORDER BY match_id DESC LIMIT 40000"
        )
        logger.info(f"Consultando sinergias do patch via OpenDota Explorer (min_rank={min_rank}, limit=40000)...")
        res = client.get('/explorer', {'sql': sql})
        rows = res.get('rows') if res else None
        if rows:
            explorer_ok = True
            for m in rows:
                if m.get('radiant_win') is None:
                    continue
                rad = _parse_team_heroes(m.get('radiant_team'))
                dire = _parse_team_heroes(m.get('dire_team'))
                _accumulate_match(rad, dire, bool(m.get('radiant_win')))
            logger.info(f"Explorer retornou {len(rows)} linhas ({matches_used} partidas válidas para sinergias).")

    if not explorer_ok:
        cursor = None
        stop_early = False
        logger.info(f"Fallback: coletando sinergias via /publicMatches (min_rank={min_rank}, max_pages={pages})...")
        for page in range(pages):
            params = {'min_rank': min_rank}
            if cursor is not None:
                params['less_than_match_id'] = cursor

            batch = client.get('/publicMatches', params)
            if not batch:
                logger.info(f"Fim dos dados em /publicMatches na página {page + 1}.")
                break

            for m in batch:
                mid = m.get('match_id')
                if mid is not None:
                    cursor = mid if cursor is None else min(cursor, mid)

                st = m.get('start_time', 0) or 0
                if min_start_time is not None and st < min_start_time:
                    stop_early = True
                    continue

                if m.get('duration', 0) < 1800 or m.get('radiant_win') is None:
                    continue

                rad = _parse_team_heroes(m.get('radiant_team'))
                dire = _parse_team_heroes(m.get('dire_team'))
                _accumulate_match(rad, dire, bool(m.get('radiant_win')))

            if (page + 1) % 25 == 0 or stop_early:
                logger.info(f"Progresso de sinergias: página {page + 1}/{pages} | partidas válidas={matches_used}")
            if stop_early:
                logger.info("Atingido limite temporal do patch em /publicMatches.")
                break

    C = 20.0
    prior = 0.50
    hero_wr = {
        h: (hero_wins[h] + C * prior) / (hero_games[h] + C)
        for h in hero_games
    }

    synergies_matrix = defaultdict(dict)
    for (h1, h2), g in pair_games.items():
        w = pair_wins[(h1, h2)]
        wr_pair = (w + C * prior) / (g + C)
        wr1 = hero_wr.get(h1, prior)
        wr2 = hero_wr.get(h2, prior)
        expected_wr = wr1 + wr2 - prior
        syn = wr_pair - expected_wr
        synergies_matrix[str(h1)][str(h2)] = {
            'games': int(g),
            'wins': int(w),
            'wr': round(float(wr_pair), 4),
            'synergy': round(float(syn), 4),
        }

    syn_path = os.path.join(constants_dir, 'synergies.json')
    with open(syn_path, 'w', encoding='utf-8') as f:
        json.dump(synergies_matrix, f, indent=2, ensure_ascii=False)
    logger.info(f"[+] Salva matriz de sinergias ({len(synergies_matrix)} heróis, {matches_used} partidas) em {syn_path}")
    return synergies_matrix


def fetch_all_constants(
    output_dir: str = 'data',
    force: bool = False,
    skip_matchups: bool = False,
    skip_durations: bool = False,
    include_synergies: bool = False,
    synergy_pages: int = 150,
    min_rank: int = 50,
):
    """
    Baixa e salva todas as constantes estruturadas do Dota 2 via OpenDota:
    1. heroes.json: Atributos base, ganhos por nível, HP, Mana, Armadura, Alcance, Funções e Velocidade.
    2. hero_abilities.json: Mapeamento de cada herói para suas habilidades, talentos e facetas.
    3. abilities.json: Detalhes das magias (dano, custo de mana, cooldown, pierce BKB, tipo de dano, duração).
    4. patch.json: Metadados históricos de versões do jogo (nomes, timestamps, patch_ids).
    5. matchups.json: Matriz global de confrontos 1v1.
    6. durations.json: Curvas de duração de partida por herói.
    7. synergies.json (opcional): Matriz de sinergias intra-equipe.
    8. Persistência em SQLite nas tabelas hero_ref e patch_ref.
    """
    client = OpenDotaClient()
    os.makedirs(output_dir, exist_ok=True)
    constants_dir = os.path.join(output_dir, 'constants')
    os.makedirs(constants_dir, exist_ok=True)

    # 1. Hero Stats & Attributes
    logger.info("Baixando atributos e estatísticas dos heróis (/heroStats)...")
    hero_stats = client.get("/heroStats")
    if hero_stats:
        heroes_path = os.path.join(output_dir, 'heroes.json')
        with open(heroes_path, 'w', encoding='utf-8') as f:
            json.dump(hero_stats, f, indent=2, ensure_ascii=False)
        logger.info(f"[+] Salvos {len(hero_stats)} heróis com atributos completos em {heroes_path}")

        constants_heroes_path = os.path.join(constants_dir, 'heroes.json')
        with open(constants_heroes_path, 'w', encoding='utf-8') as f:
            json.dump(hero_stats, f, indent=2, ensure_ascii=False)

        try:
            repo.upsert_heroes(hero_stats)
            logger.info(f"[+] Populados {len(hero_stats)} heróis na tabela hero_ref do SQLite.")
        except Exception as e:
            logger.warning(f"Não foi possível salvar heróis no SQLite: {e}")
    else:
        logger.error("Falha ao baixar /heroStats.")

    # 2. Hero Abilities Mapping
    logger.info("Baixando mapeamento de habilidades dos heróis (/constants/hero_abilities)...")
    hero_abilities = client.get("/constants/hero_abilities")
    if hero_abilities:
        hab_path = os.path.join(constants_dir, 'hero_abilities.json')
        with open(hab_path, 'w', encoding='utf-8') as f:
            json.dump(hero_abilities, f, indent=2, ensure_ascii=False)
        logger.info(f"[+] Salvo mapeamento de habilidades para {len(hero_abilities)} heróis em {hab_path}")
    else:
        logger.error("Falha ao baixar /constants/hero_abilities.")

    # 3. Ability Details (Magias, dano, custo, cooldown, efeitos)
    logger.info("Baixando catálogo detalhado de magias e habilidades (/constants/abilities)...")
    abilities = client.get("/constants/abilities")
    if abilities:
        ab_path = os.path.join(constants_dir, 'abilities.json')
        with open(ab_path, 'w', encoding='utf-8') as f:
            json.dump(abilities, f, indent=2, ensure_ascii=False)
        logger.info(f"[+] Salvas {len(abilities)} habilidades e magias com dano/custo/duração em {ab_path}")
    else:
        logger.error("Falha ao baixar /constants/abilities.")

    # 4. Patch Metadata
    logger.info("Baixando referências de patches (/constants/patch)...")
    patches = client.get("/constants/patch")
    if patches:
        patch_path = os.path.join(constants_dir, 'patch.json')
        with open(patch_path, 'w', encoding='utf-8') as f:
            json.dump(patches, f, indent=2, ensure_ascii=False)
        logger.info(f"[+] Salvos {len(patches)} patches em {patch_path}")

        try:
            repo.upsert_patches(patches)
            logger.info(f"[+] Populados {len(patches)} patches na tabela patch_ref do SQLite.")
        except Exception as e:
            logger.warning(f"Não foi possível salvar patches no SQLite: {e}")
    else:
        logger.error("Falha ao baixar /constants/patch.")

    # 5. Hero Matchups Matrix
    if not skip_matchups:
        logger.info("Baixando matriz global de confrontos (/heroes/{id}/matchups)...")
        matchups_matrix = {}
        if hero_stats:
            for i, h in enumerate(hero_stats):
                hid = h.get('id')
                if not hid:
                    continue
                m = client.get(f"/heroes/{hid}/matchups")
                if m:
                    matchups_matrix[str(hid)] = {
                        str(x['hero_id']): {
                            'games_played': x.get('games_played', 0),
                            'wins': x.get('wins', 0)
                        }
                        for x in m if 'hero_id' in x
                    }
                if (i + 1) % 25 == 0 or (i + 1) == len(hero_stats):
                    logger.info(f"Progresso de confrontos: {i + 1}/{len(hero_stats)} heróis processados...")

            matchups_path = os.path.join(constants_dir, 'matchups.json')
            with open(matchups_path, 'w', encoding='utf-8') as f:
                json.dump(matchups_matrix, f, indent=2, ensure_ascii=False)
            logger.info(f"[+] Salva matriz global de confrontos para {len(matchups_matrix)} heróis em {matchups_path}")

    # 6. Hero Durations Curves
    durations_path = os.path.join(constants_dir, 'durations.json')
    if not skip_durations and (force or not os.path.exists(durations_path)):
        logger.info("Baixando curvas de duração de partida (/heroes/{id}/durations)...")
        durations_matrix = {}
        if hero_stats:
            for i, h in enumerate(hero_stats):
                hid = h.get('id')
                if not hid:
                    continue
                d = client.get(f"/heroes/{hid}/durations")
                if d:
                    durations_matrix[str(hid)] = d
                if (i + 1) % 25 == 0 or (i + 1) == len(hero_stats):
                    logger.info(f"Progresso de durações: {i + 1}/{len(hero_stats)} heróis processados...")

            with open(durations_path, 'w', encoding='utf-8') as f:
                json.dump(durations_matrix, f, indent=2, ensure_ascii=False)
            logger.info(f"[+] Salvas curvas de duração para {len(durations_matrix)} heróis em {durations_path}")

    # 7. Hero Synergies
    if include_synergies:
        fetch_synergies(client=client, output_dir=output_dir, pages=synergy_pages, min_rank=min_rank)


if __name__ == "__main__":
    from ..logger import setup_logging
    setup_logging()

    parser = argparse.ArgumentParser(description="Atualização de constantes e matrizes do Dota 2 via OpenDota")
    parser.add_argument("--output-dir", type=str, default="data", help="Diretório base de saída")
    parser.add_argument("--force", action="store_true", help="Sobrescrever durations.json e matrizes existentes")
    parser.add_argument("--skip-matchups", action="store_true", help="Pular atualização de matchups.json")
    parser.add_argument("--skip-durations", action="store_true", help="Pular atualização de durations.json")
    parser.add_argument("--fetch-synergies", action="store_true", help="Calcular e salvar synergies.json via /publicMatches")
    parser.add_argument("--synergies-only", action="store_true", help="Atualizar apenas synergies.json")
    parser.add_argument("--synergy-pages", type=int, default=150, help="Máximo de páginas em /publicMatches para sinergias")
    parser.add_argument("--min-rank", type=int, default=50, help="Rank tier mínimo em /publicMatches para sinergias")
    args = parser.parse_args()

    if args.synergies_only:
        fetch_synergies(output_dir=args.output_dir, pages=args.synergy_pages, min_rank=args.min_rank)
    else:
        fetch_all_constants(
            output_dir=args.output_dir,
            force=args.force,
            skip_matchups=args.skip_matchups,
            skip_durations=args.skip_durations,
            include_synergies=args.fetch_synergies,
            synergy_pages=args.synergy_pages,
            min_rank=args.min_rank,
        )

