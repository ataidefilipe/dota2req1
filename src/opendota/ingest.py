import logging
import argparse
import sys
import os
import json
from datetime import datetime, timezone
from itertools import zip_longest
from .client import OpenDotaClient
from ..db import repo
from ..config import Config
from ..features.filters import is_valid_match

logger = logging.getLogger(__name__)

PATCH_TIMESTAMPS = {
    59: {"start": 1765849783, "end": 1774313459, "name": "7.40"},
    60: {"start": 1774313459, "end": 1795037287, "name": "7.41"},
    61: {"start": 1795037287, "end": None, "name": "7.42"},
}

def get_patch_time_bounds(patch_id: int):
    """
    Retorna tupla (min_start_time, max_start_time) para um patch_id.
    Tenta primeiro o dicionário PATCH_TIMESTAMPS, depois data/constants/patch.json.
    """
    if patch_id in PATCH_TIMESTAMPS:
        return PATCH_TIMESTAMPS[patch_id]["start"], PATCH_TIMESTAMPS[patch_id]["end"]

    constants_path = os.path.join("data", "constants", "patch.json")
    if os.path.exists(constants_path):
        try:
            with open(constants_path, "r", encoding="utf-8") as f:
                patches = json.load(f)
            for i, p in enumerate(patches):
                if p.get("id") == patch_id:
                    dt = datetime.fromisoformat(p["date"].replace("Z", "+00:00"))
                    st = int(dt.timestamp())
                    et = None
                    if i + 1 < len(patches):
                        dt_next = datetime.fromisoformat(patches[i+1]["date"].replace("Z", "+00:00"))
                        et = int(dt_next.timestamp())
                    return st, et
        except Exception as e:
            logger.warning(f"Erro ao ler patch.json para patch {patch_id}: {e}")

    return None, None

def fetch_and_save_match(
    client: OpenDotaClient,
    match_id: int,
    dataset: str,
    target_patch: int = None,
    max_leaver_status: int = 0,
    allowed_game_modes: tuple = (2,),
    min_avg_rank_tier: int = None,
) -> bool:
    """
    Fetches full match details, validates quality filters,
    and atomically saves match, draft_events, and match_players.
    """
    if target_patch is None:
        target_patch = Config.TARGET_PATCH

    try:
        data = client.get(f"/matches/{match_id}")
        if not data:
            logger.warning(f"Match {match_id} not found or empty.")
            return False

        # Apply Quality Filters
        if not is_valid_match(
            data,
            target_patch=target_patch,
            max_leaver_status=max_leaver_status,
            allowed_game_modes=allowed_game_modes,
            min_avg_rank_tier=min_avg_rank_tier,
        ):
            logger.debug(f"Match {match_id} filtered out (criteria not met).")
            return False

        # Atomic persistence
        success = repo.save_full_match(data, dataset)
        return success
    except Exception as e:
        logger.error(f"Failed to ingest match {match_id}: {e}")
        return False

def ingest_pro_matches(limit: int = 100, direction: str = "forward", max_scanned: int = 5000, target_patch: int = None):
    if target_patch is None:
        target_patch = Config.TARGET_PATCH

    client = OpenDotaClient()
    dataset = "pro"
    
    matches_saved = 0
    total_scanned = 0
    
    if direction == "backfill":
        # Backfill mode: crawl backwards in history
        last_min_id = repo.get_ingestion_state("pro_backfill")
        if last_min_id == 0:
            with repo.get_db_connection() as conn:
                row = conn.execute("SELECT min(match_id) FROM matches WHERE dataset = 'pro'").fetchone()
                last_min_id = row[0] if (row and row[0]) else 0
        
        logger.info(f"Iniciando Backfill de Pro Matches (Patch {target_patch}). Ponto de partida (less_than_match_id): {last_min_id or 'Mais recentes'}")
        current_cursor = last_min_id if last_min_id > 0 else None

        try:
            while matches_saved < limit and total_scanned < max_scanned:
                params = {}
                if current_cursor:
                    params["less_than_match_id"] = current_cursor

                batch = client.get("/proMatches", params)
                if not batch:
                    logger.info("Nenhuma partida adicional retornada pela API.")
                    break

                logger.info(f"Recebida página com {len(batch)} partidas pro. Processando...")

                for m in batch:
                    mid = m["match_id"]
                    current_cursor = mid if current_cursor is None else min(current_cursor, mid)
                    total_scanned += 1

                    if fetch_and_save_match(client, mid, dataset, target_patch=target_patch, max_leaver_status=1):
                        matches_saved += 1
                        logger.info(f"[+] Match {mid} salvo com sucesso! (Salvas: {matches_saved}/{limit} | Escaneadas: {total_scanned})")
                    else:
                        logger.debug(f"[-] Match {mid} descartado.")

                    if matches_saved >= limit:
                        break

                # Salva checkpoint do cursor mais antigo após cada lote
                if current_cursor:
                    repo.set_ingestion_state("pro_backfill", current_cursor)

        except KeyboardInterrupt:
            logger.warning("Interrupção pelo usuário recebida. Salvando estado atual...")
        finally:
            if current_cursor:
                repo.set_ingestion_state("pro_backfill", current_cursor)
            logger.info(f"Backfill finalizado. Total salvo nesta sessão: {matches_saved} (Total escaneado: {total_scanned})")

    else:
        # Forward mode: crawl forward for fresh matches
        last_id = repo.get_ingestion_state("pro")
        if last_id == 0:
            with repo.get_db_connection() as conn:
                row = conn.execute("SELECT max(match_id) FROM matches WHERE dataset = 'pro'").fetchone()
                last_id = row[0] if (row and row[0]) else 0

        logger.info(f"Iniciando Ingestão Incremental Forward (Patch {target_patch}). Último match_id conhecido: {last_id}")
        max_id_seen = last_id

        try:
            batch = client.get("/proMatches", {})
            if not batch:
                logger.info("Nenhuma partida encontrada.")
                return

            batch.sort(key=lambda x: x["match_id"])
            new_matches = [m for m in batch if m["match_id"] > last_id]

            logger.info(f"Encontradas {len(new_matches)} novas partidas pro desde o último checkpoint.")

            for m in new_matches:
                mid = m["match_id"]
                total_scanned += 1
                logger.info(f"Processando Pro Match {mid}...")

                if fetch_and_save_match(client, mid, dataset, target_patch=target_patch, max_leaver_status=1):
                    matches_saved += 1
                    logger.info(f"[+] Match {mid} salvo! (Salvas: {matches_saved}/{limit})")

                if mid > max_id_seen:
                    max_id_seen = mid
                    repo.set_ingestion_state("pro", max_id_seen)

                if matches_saved >= limit:
                    logger.info("Limite atingido.")
                    break

        except KeyboardInterrupt:
            logger.warning("Interrupção pelo usuário. Atualizando checkpoint...")
        finally:
            if max_id_seen > last_id:
                repo.set_ingestion_state("pro", max_id_seen)
            logger.info(f"Ingestão Forward concluída. Total salvo: {matches_saved}")

def ingest_public_matches(limit: int = 100, direction: str = "backfill", max_scanned: int = 5000, target_patch: int = None):
    if target_patch is None:
        target_patch = Config.TARGET_PATCH

    client = OpenDotaClient()
    dataset = "ranked_high"
    min_rank = Config.PUBLICMATCHES_MIN_RANK

    logger.warning(
        "Atenção: Partidas públicas ranqueadas geralmente utilizam All Pick (game_mode=22). "
        "Sob o filtro de Captain's Mode (game_mode=2), a maioria absoluta será rejeitada."
    )

    last_id = repo.get_ingestion_state("ranked_high_backfill")
    current_cursor = last_id if last_id > 0 else None
    matches_saved = 0
    total_scanned = 0

    try:
        while matches_saved < limit and total_scanned < max_scanned:
            params = {"min_rank": min_rank}
            if current_cursor:
                params["less_than_match_id"] = current_cursor

            batch = client.get("/publicMatches", params)
            if not batch:
                logger.info("Nenhuma partida pública retornada.")
                break

            for m in batch:
                mid = m["match_id"]
                current_cursor = mid if current_cursor is None else min(current_cursor, mid)
                total_scanned += 1

                if fetch_and_save_match(client, mid, dataset, target_patch=target_patch):
                    matches_saved += 1
                    logger.info(f"[+] Match público {mid} salvo! ({matches_saved}/{limit})")

                if matches_saved >= limit:
                    break

            if current_cursor:
                repo.set_ingestion_state("ranked_high_backfill", current_cursor)

    except KeyboardInterrupt:
        logger.warning("Interrupção pelo usuário recebida.")
    finally:
        if current_cursor:
            repo.set_ingestion_state("ranked_high_backfill", current_cursor)
        logger.info(f"Ingestão pública concluída. Salvas: {matches_saved} (Escaneadas: {total_scanned})")

def ingest_patch_pro_window(patch_id: int = None, limit: int = 600):
    """
    Ingere partidas profissionais e premium de Captain's Mode pertencentes ao patch_id especificado
    via OpenDota Explorer SQL com pré-filtro de duração >= 30m.
    """
    if patch_id is None:
        patch_id = Config.TARGET_PATCH

    client = OpenDotaClient()
    dataset = "pro"

    min_time, max_time = get_patch_time_bounds(patch_id)
    where_clauses = [
        "m.game_mode = 2",
        "l.tier in ('professional', 'premium')",
        "m.duration >= 1800"
    ]
    if min_time is not None:
        where_clauses.append(f"m.start_time >= {min_time}")
    if max_time is not None:
        where_clauses.append(f"m.start_time < {max_time}")

    sql = f"""
    SELECT m.match_id
    FROM matches m
    JOIN leagues l ON m.leagueid = l.leagueid
    WHERE {' AND '.join(where_clauses)}
    ORDER BY m.match_id ASC
    """
    logger.info(f"Consultando lista de partidas profissionais do Patch {patch_id} via OpenDota Explorer...")
    res = client.get("/explorer", params={"sql": sql})
    if not res or "rows" not in res:
        logger.error(f"Falha ao obter lista de partidas pro do Explorer para Patch {patch_id}.")
        return

    mids = [row["match_id"] for row in res.get("rows", [])]
    logger.info(f"Total de {len(mids)} partidas profissionais encontradas para o Patch {patch_id}.")

    with repo.get_db_connection() as conn:
        if mids:
            placeholders = ','.join('?' for _ in mids)
            existing = {r[0] for r in conn.execute(f"SELECT match_id FROM matches WHERE match_id IN ({placeholders})", mids).fetchall()}
        else:
            existing = set()

    to_fetch = [mid for mid in mids if mid not in existing]
    max_existing = max(existing) if existing else 0
    # Prioritiza partidas novas após o último match salvo para evitar re-escanear partidas rejeitadas
    new_mids = [m for m in to_fetch if m > max_existing]
    older_mids = [m for m in to_fetch if m <= max_existing]
    to_fetch_ordered = new_mids + older_mids

    logger.info(f"{len(existing)} partidas já constam no banco. Restam {len(to_fetch_ordered)} para processar ({len(new_mids)} novas à frente).")

    matches_saved = 0
    total_scanned = 0

    try:
        for mid in to_fetch_ordered:
            total_scanned += 1
            if fetch_and_save_match(client, mid, dataset, target_patch=patch_id, max_leaver_status=1):
                matches_saved += 1
                logger.info(f"[+] Match pro {mid} salvo com sucesso! (Salvas: {matches_saved}/{limit} | Escaneadas: {total_scanned}/{len(to_fetch_ordered)})")
            else:
                if total_scanned % 25 == 0:
                    logger.info(f"Progresso de varredura pro: {matches_saved}/{limit} salvas | Escaneadas: {total_scanned}/{len(to_fetch_ordered)}")
                logger.debug(f"[-] Match {mid} descartado pelos filtros.")

            if matches_saved >= limit:
                logger.info("Limite de partidas atingido.")
                break
    except KeyboardInterrupt:
        logger.warning("Interrupção pelo usuário recebida.")
    finally:
        logger.info(f"Ingestão profissional do Patch {patch_id} finalizada. Total salvo: {matches_saved} (Escaneadas: {total_scanned})")

def ingest_patch_community_matches(patch_id: int = None, limit: int = 500):
    """
    Ingere partidas de Captain's Mode de ligas comunitárias, amadoras e semiprofissionais
    (tier = 'excluded') pertencentes ao patch_id especificado via OpenDota Explorer SQL.
    """
    if patch_id is None:
        patch_id = Config.TARGET_PATCH

    client = OpenDotaClient()
    dataset = "community"

    min_time, max_time = get_patch_time_bounds(patch_id)
    where_clauses = [
        "m.game_mode = 2",
        "l.tier = 'excluded'",
        "m.duration >= 1800"
    ]
    if min_time is not None:
        where_clauses.append(f"m.start_time >= {min_time}")
    if max_time is not None:
        where_clauses.append(f"m.start_time < {max_time}")

    sql = f"""
    SELECT m.match_id
    FROM matches m
    JOIN leagues l ON m.leagueid = l.leagueid
    WHERE {' AND '.join(where_clauses)}
    ORDER BY m.match_id ASC
    """
    logger.info(f"Consultando lista de partidas comunitárias do Patch {patch_id} via OpenDota Explorer...")
    res = client.get("/explorer", params={"sql": sql})
    if not res or "rows" not in res:
        logger.error(f"Falha ao obter lista de partidas comunitárias do Explorer para Patch {patch_id}.")
        return

    mids = [row["match_id"] for row in res.get("rows", [])]
    logger.info(f"Total de {len(mids)} partidas comunitárias (duration >= 30m) encontradas no Patch {patch_id}.")

    with repo.get_db_connection() as conn:
        if mids:
            placeholders = ','.join('?' for _ in mids)
            existing = {r[0] for r in conn.execute(f"SELECT match_id FROM matches WHERE match_id IN ({placeholders})", mids).fetchall()}
        else:
            existing = set()

    to_fetch = [mid for mid in mids if mid not in existing]
    max_existing = max(existing) if existing else 0
    new_mids = [m for m in to_fetch if m > max_existing]
    older_mids = [m for m in to_fetch if m <= max_existing]
    to_fetch_ordered = new_mids + older_mids

    logger.info(f"{len(existing)} partidas já constam no banco. Restam {len(to_fetch_ordered)} para processar ({len(new_mids)} novas à frente).")

    matches_saved = 0
    total_scanned = 0

    try:
        for mid in to_fetch_ordered:
            total_scanned += 1
            if fetch_and_save_match(client, mid, dataset, target_patch=patch_id, max_leaver_status=1):
                matches_saved += 1
                logger.info(f"[+] Match comunitário {mid} salvo com sucesso! (Salvas: {matches_saved}/{limit} | Escaneadas: {total_scanned}/{len(to_fetch_ordered)})")
            else:
                if total_scanned % 25 == 0:
                    logger.info(f"Progresso de varredura comunitária: {matches_saved}/{limit} salvas | Escaneadas: {total_scanned}/{len(to_fetch_ordered)}")
                logger.debug(f"[-] Match comunitário {mid} descartado pelos filtros.")

            if matches_saved >= limit:
                logger.info("Limite de partidas atingido.")
                break
    except KeyboardInterrupt:
        logger.warning("Interrupção pelo usuário recebida.")
    finally:
        logger.info(f"Ingestão comunitária do Patch {patch_id} finalizada. Total salvo: {matches_saved} (Escaneadas: {total_scanned})")

def ingest_patch_public_cm_matches(patch_id: int = None, min_rank: int = 50, limit: int = 500, n_slices: int = 10):
    """
    Ingere partidas públicas/Battle Cup em Captain's Mode (game_mode=2, lobby_type IN (1,7,9))
    do patch especificado via OpenDota Explorer em public_matches, fatiando o intervalo temporal
    a partir do último start_time salvo no banco.
    """
    if patch_id is None:
        patch_id = Config.TARGET_PATCH

    client = OpenDotaClient()
    dataset = "public_cm"
    min_time, max_time = get_patch_time_bounds(patch_id)

    with repo.get_db_connection() as conn:
        row = conn.execute(
            "SELECT MAX(start_time) FROM matches WHERE patch_id = ? AND dataset = 'public_cm'",
            (patch_id,),
        ).fetchone()
        max_existing_start = row[0] if (row and row[0] is not None) else None

    if max_existing_start is not None:
        window_start = max(min_time, max_existing_start) if min_time is not None else max_existing_start
    else:
        window_start = min_time

    end_ts = max_time if max_time is not None else int(datetime.now(timezone.utc).timestamp())

    slice_lists = []
    seen_mids = set()

    if window_start is not None and end_ts > window_start:
        span = end_ts - window_start
        per_slice_limit = max(int((limit / n_slices) * 2.0), 250)
        logger.info(
            f"Consultando partidas Captain's Mode em public_matches para Patch {patch_id} "
            f"em {n_slices} fatias ({window_start} -> {end_ts}, per_slice_limit={per_slice_limit})..."
        )
        for idx in range(n_slices):
            s_start = window_start + int(span * idx / n_slices)
            s_end = window_start + int(span * (idx + 1) / n_slices)
            if s_end <= s_start:
                continue
            sql = f"""
            SELECT match_id
            FROM public_matches
            WHERE game_mode = 2
              AND lobby_type IN (1, 7, 9)
              AND duration >= 1800
              AND (avg_rank_tier IS NULL OR avg_rank_tier >= {int(min_rank)})
              AND start_time >= {s_start}
              AND start_time < {s_end}
            ORDER BY start_time ASC
            LIMIT {per_slice_limit}
            """
            res = client.get("/explorer", params={"sql": sql})
            if not res or "rows" not in res:
                logger.warning(f"Fatia {idx + 1}/{n_slices} ({s_start}..{s_end}) falhou ou retornou vazio; seguindo com as demais.")
                continue
            current_slice = []
            for r in res.get("rows", []):
                mid = r["match_id"]
                if mid not in seen_mids:
                    seen_mids.add(mid)
                    current_slice.append(mid)
            if current_slice:
                slice_lists.append(current_slice)
    else:
        where_clauses = [
            "game_mode = 2",
            "lobby_type IN (1, 7, 9)",
            "duration >= 1800",
            f"(avg_rank_tier IS NULL OR avg_rank_tier >= {int(min_rank)})",
        ]
        if window_start is not None:
            where_clauses.append(f"start_time >= {window_start}")
        if max_time is not None:
            where_clauses.append(f"start_time < {max_time}")
        sql = f"""
        SELECT match_id
        FROM public_matches
        WHERE {' AND '.join(where_clauses)}
        ORDER BY match_id DESC
        LIMIT {max(limit * 2, 1000)}
        """
        logger.info(f"Consultando partidas Captain's Mode em public_matches para Patch {patch_id} (fallback)...")
        res = client.get("/explorer", params={"sql": sql})
        if not res or "rows" not in res:
            logger.error(f"Falha ao obter lista CM de public_matches para Patch {patch_id}.")
            return
        fallback_slice = []
        for r in res.get("rows", []):
            mid = r["match_id"]
            if mid not in seen_mids:
                seen_mids.add(mid)
                fallback_slice.append(mid)
        if fallback_slice:
            slice_lists.append(fallback_slice)

    all_mids = [mid for sl in slice_lists for mid in sl]
    logger.info(f"Encontradas {len(all_mids)} partidas CM candidatas em public_matches para o Patch {patch_id}.")

    existing = set()
    if all_mids:
        with repo.get_db_connection() as conn:
            for start_i in range(0, len(all_mids), 500):
                chunk = all_mids[start_i:start_i + 500]
                placeholders = ','.join('?' for _ in chunk)
                rows = conn.execute(
                    f"SELECT match_id FROM matches WHERE match_id IN ({placeholders})",
                    chunk,
                ).fetchall()
                existing.update(r[0] for r in rows)

    filtered_slices = [[mid for mid in sl if mid not in existing] for sl in slice_lists]
    to_fetch = [
        mid
        for group in zip_longest(*filtered_slices)
        for mid in group
        if mid is not None
    ]
    logger.info(f"{len(existing)} partidas CM já no banco. Restam {len(to_fetch)} para processar (intercaladas entre {len(filtered_slices)} fatias).")

    matches_saved = 0
    total_scanned = 0
    try:
        for mid in to_fetch:
            total_scanned += 1
            if fetch_and_save_match(
                client, mid, dataset, target_patch=patch_id,
                max_leaver_status=1, allowed_game_modes=(2,)
            ):
                matches_saved += 1
                if matches_saved % 25 == 0 or matches_saved == limit:
                    logger.info(f"[+] Match public_cm {mid} salvo ({matches_saved}/{limit} | Escaneadas: {total_scanned})")
            if matches_saved >= limit:
                break
    except KeyboardInterrupt:
        logger.warning("Interrupção pelo usuário recebida.")
    finally:
        logger.info(f"Ingestão public_cm Patch {patch_id} finalizada. Salvas: {matches_saved} (Escaneadas: {total_scanned})")


def ingest_patch_public_matches(patch_id: int = None, min_rank: int = None, limit: int = 1000, max_scanned: int = 3000):
    """
    Ingere partidas Ranked All Pick (game_mode=22, lobby_type=7) com avg_rank_tier >= min_rank
    distribuídas cronologicamente ao longo do patch via OpenDota Explorer (public_matches).
    """
    if patch_id is None:
        patch_id = Config.TARGET_PATCH
    if min_rank is None:
        min_rank = Config.PUBLICMATCHES_MIN_RANK

    client = OpenDotaClient()
    dataset = "ranked_allpick"
    min_time, max_time = get_patch_time_bounds(patch_id)
    now_ts = int(datetime.now(timezone.utc).timestamp())
    end_ts = max_time if max_time is not None else now_ts

    candidate_mids = []
    seen_mids = set()

    if min_time is not None and end_ts > min_time:
        n_slices = 5
        span = end_ts - min_time
        per_slice_limit = max(limit // n_slices + 150, 300)
        for idx in range(n_slices):
            s_start = min_time + int(span * idx / n_slices)
            s_end = min_time + int(span * (idx + 1) / n_slices)
            sql = f"""
            SELECT match_id
            FROM public_matches
            WHERE game_mode = 22
              AND lobby_type = 7
              AND duration >= 1800
              AND avg_rank_tier >= {int(min_rank)}
              AND start_time >= {s_start}
              AND start_time < {s_end}
            ORDER BY start_time ASC
            LIMIT {per_slice_limit}
            """
            res = client.get("/explorer", params={"sql": sql})
            rows = res.get("rows", []) if res else []
            for row in rows:
                mid = row["match_id"]
                if mid not in seen_mids:
                    seen_mids.add(mid)
                    candidate_mids.append(mid)
        logger.info(f"Explorer (5 fatias temporais) retornou {len(candidate_mids)} candidatas Ranked All Pick (min_rank={min_rank}, Patch {patch_id}).")
    else:
        sql = f"""
        SELECT match_id
        FROM public_matches
        WHERE game_mode = 22
          AND lobby_type = 7
          AND duration >= 1800
          AND avg_rank_tier >= {int(min_rank)}
        ORDER BY match_id DESC
        LIMIT {max_scanned}
        """
        res = client.get("/explorer", params={"sql": sql})
        for row in (res.get("rows", []) if res else []):
            mid = row["match_id"]
            if mid not in seen_mids:
                seen_mids.add(mid)
                candidate_mids.append(mid)

    if not candidate_mids:
        logger.warning("Nenhuma partida Ranked All Pick encontrada via Explorer.")
        return

    with repo.get_db_connection() as conn:
        placeholders = ','.join('?' for _ in candidate_mids)
        existing = {r[0] for r in conn.execute(f"SELECT match_id FROM matches WHERE match_id IN ({placeholders})", candidate_mids).fetchall()}

    to_fetch = [mid for mid in candidate_mids if mid not in existing][:max_scanned]
    logger.info(f"{len(existing)} partidas já no banco. Restam {len(to_fetch)} candidatas Ranked All Pick para buscar detalhes.")

    matches_saved = 0
    total_scanned = 0
    try:
        for mid in to_fetch:
            total_scanned += 1
            if fetch_and_save_match(
                client,
                mid,
                dataset,
                target_patch=patch_id,
                max_leaver_status=1,
                allowed_game_modes=(2, 22),
                min_avg_rank_tier=min_rank,
            ):
                matches_saved += 1
                if matches_saved % 50 == 0 or matches_saved == limit:
                    logger.info(f"[+] Match AllPick {mid} salvo ({matches_saved}/{limit} | Escaneadas: {total_scanned})")
            if matches_saved >= limit:
                logger.info("Limite de partidas Ranked All Pick atingido.")
                break
    except KeyboardInterrupt:
        logger.warning("Interrupção pelo usuário recebida.")
    finally:
        logger.info(f"Ingestão Ranked All Pick Patch {patch_id} finalizada. Salvas: {matches_saved} (Escaneadas: {total_scanned})")


# Funções de compatibilidade para Patch 59
def ingest_patch59_pro_window(limit: int = 600):
    return ingest_patch_pro_window(patch_id=59, limit=limit)

def ingest_patch59_community_matches(limit: int = 500):
    return ingest_patch_community_matches(patch_id=59, limit=limit)

if __name__ == "__main__":
    from ..logger import setup_logging
    setup_logging()

    parser = argparse.ArgumentParser(description="Ingestão de partidas OpenDota")
    parser.add_argument("--patch", type=int, default=Config.TARGET_PATCH, help=f"ID do patch alvo (default: {Config.TARGET_PATCH})")
    parser.add_argument("--complete-patch", action="store_true", help="Ingerir partidas pro do patch alvo via Explorer")
    parser.add_argument("--community-patch", action="store_true", help="Ingerir partidas comunitárias do patch alvo via Explorer")
    parser.add_argument("--public-cm-patch", action="store_true", help="Ingerir partidas públicas Captain's Mode (game_mode=2) do patch alvo")
    parser.add_argument("--public-patch", action="store_true", help="Ingerir partidas Ranked All Pick (game_mode=22) do patch alvo")
    parser.add_argument("--min-rank", type=int, default=Config.PUBLICMATCHES_MIN_RANK, help=f"Rank tier mínimo (default: {Config.PUBLICMATCHES_MIN_RANK})")
    parser.add_argument("--complete-patch59", action="store_true", help="Compatibilidade: Ingerir partidas pro do Patch 59")
    parser.add_argument("--community-patch59", action="store_true", help="Compatibilidade: Ingerir partidas comunitárias do Patch 59")
    parser.add_argument("--dataset", choices=["pro", "ranked_high", "community", "ranked_allpick", "public_cm"], default="pro", help="Origem do dataset")
    parser.add_argument("--direction", choices=["forward", "backfill"], default="forward", help="Sentido da coleta")
    parser.add_argument("--limit", type=int, default=500, help="Quantidade de partidas aceitas a salvar")
    parser.add_argument("--max-scanned", type=int, default=2000, help="Limite máximo de partidas a inspecionar")
    args = parser.parse_args()

    if args.complete_patch:
        ingest_patch_pro_window(patch_id=args.patch, limit=args.limit)
    elif args.community_patch or args.dataset == "community":
        ingest_patch_community_matches(patch_id=args.patch, limit=args.limit)
    elif args.public_cm_patch or args.dataset == "public_cm":
        ingest_patch_public_cm_matches(patch_id=args.patch, min_rank=args.min_rank, limit=args.limit)
    elif args.public_patch or args.dataset == "ranked_allpick":
        ingest_patch_public_matches(patch_id=args.patch, min_rank=args.min_rank, limit=args.limit, max_scanned=args.max_scanned)
    elif args.complete_patch59:
        ingest_patch59_pro_window(limit=args.limit)
    elif args.community_patch59:
        ingest_patch59_community_matches(limit=args.limit)
    elif args.dataset == "pro":
        ingest_pro_matches(limit=args.limit, direction=args.direction, max_scanned=args.max_scanned, target_patch=args.patch)
    elif args.dataset == "ranked_high":
        ingest_public_matches(limit=args.limit, direction=args.direction, max_scanned=args.max_scanned, target_patch=args.patch)
