"""Camada de persistência de Paper Trading (SQLite local ou PostgreSQL via DATABASE_URL)."""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import logging
import os
import sqlite3
from typing import Any, Dict, List, Optional, Set

from ..config import Config

logger = logging.getLogger(__name__)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# Colunas adicionadas nas Fases 0-2 (migração idempotente sobre tabelas já existentes)
EXTRA_TRADE_COLUMNS: Dict[str, str] = {
    "p_model": "REAL",
    "p_market": "REAL",
    "p_star": "REAL",
    "model_weight": "REAL",
    "edge_pp": "REAL",
    "delay_s": "INTEGER",
    "tick_size": "REAL",
    "liquidity_usd": "REAL",
    "series_game_number": "INTEGER",
    "block_reason": "TEXT",
    "policy_version": "TEXT",
    "payout": "REAL",
    "remake_suspected": "INTEGER",
    "league_id": "INTEGER",
    "radiant_team_id": "BIGINT",
    "dire_team_id": "BIGINT",
    "radiant_account_ids_json": "TEXT",
    "dire_account_ids_json": "TEXT",
    "radiant_bans_json": "TEXT",
    "dire_bans_json": "TEXT",
    "rating_updated": "INTEGER",
}

TRADE_INSERT_COLUMNS: List[str] = [
    "market_id", "event_id", "event_title", "game_number", "match_id", "source",
    "radiant_team", "dire_team", "radiant_outcome_index", "radiant_heroes_json", "dire_heroes_json",
    "detected_at", "game_time", "radiant_lead", "total_kills", "is_neutral_entry", "neutrality_reason",
    "p_lr", "p_nn", "p_ensemble", "market_prob_radiant",
    "chosen_side", "preferred_mode", "best_bid", "best_ask", "spread",
    "vwap_taker", "effective_taker_price", "maker_price", "fee_rate",
    "ev_taker", "ev_maker", "stake_taker_usd", "stake_maker_usd",
    "is_actionable_taker", "is_actionable_maker", "status",
    *EXTRA_TRADE_COLUMNS.keys(),
]

SNAPSHOT_COLUMNS: List[str] = [
    "market_id", "event_id", "match_id", "label", "captured_at", "game_time",
    "rad_best_bid", "rad_best_ask", "dire_best_bid", "dire_best_ask", "p_market_radiant",
]


def trade_exposure_usd(trade: Dict[str, Any]) -> float:
    """Stake efetivamente comprometido em um trade (modo preferido; 0 se não acionável)."""
    mode = trade.get("preferred_mode")
    if mode == "taker" and trade.get("is_actionable_taker"):
        return float(trade.get("stake_taker_usd") or 0.0)
    if mode == "maker" and trade.get("is_actionable_maker"):
        return float(trade.get("stake_maker_usd") or 0.0)
    return 0.0


class PaperTradeStorage:
    """Persistência idempotente de paper_trades e watcher_heartbeats para SQLite ou PostgreSQL."""

    def __init__(self, database_url: Optional[str] = None, sqlite_path: Optional[str] = None):
        raw_url = database_url if database_url is not None else Config.DATABASE_URL
        self.database_url = (raw_url or "").strip()
        self.is_postgres = self.database_url.startswith(("postgres://", "postgresql://"))
        self.sqlite_path = sqlite_path or Config.SQLITE_PATH
        self.init_schema()

    def _connect(self):
        if self.is_postgres:
            url = self.database_url
            if url.startswith("postgres://"):
                url = "postgresql://" + url[len("postgres://"):]
            try:
                import psycopg  # type: ignore
                return psycopg.connect(url)
            except ImportError:
                import psycopg2  # type: ignore
                return psycopg2.connect(url)

        parent = os.path.dirname(self.sqlite_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        return sqlite3.connect(self.sqlite_path)

    @contextmanager
    def _connection(self):
        conn = self._connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _sql(self, query: str) -> str:
        return query.replace("?", "%s") if self.is_postgres else query

    def init_schema(self) -> None:
        id_col = "SERIAL PRIMARY KEY" if self.is_postgres else "INTEGER PRIMARY KEY AUTOINCREMENT"
        ddl_trades = """
        CREATE TABLE IF NOT EXISTS paper_trades (
            market_id TEXT PRIMARY KEY,
            event_id TEXT,
            event_title TEXT,
            game_number INTEGER,
            match_id BIGINT,
            source TEXT,
            radiant_team TEXT,
            dire_team TEXT,
            radiant_outcome_index INTEGER,
            radiant_heroes_json TEXT,
            dire_heroes_json TEXT,
            detected_at TEXT,
            game_time INTEGER,
            radiant_lead INTEGER,
            total_kills INTEGER,
            is_neutral_entry INTEGER,
            neutrality_reason TEXT,
            p_lr REAL,
            p_nn REAL,
            p_ensemble REAL,
            market_prob_radiant REAL,
            chosen_side TEXT,
            preferred_mode TEXT,
            best_bid REAL,
            best_ask REAL,
            spread REAL,
            vwap_taker REAL,
            effective_taker_price REAL,
            maker_price REAL,
            fee_rate REAL,
            ev_taker REAL,
            ev_maker REAL,
            stake_taker_usd REAL,
            stake_maker_usd REAL,
            is_actionable_taker INTEGER,
            is_actionable_maker INTEGER,
            status TEXT DEFAULT 'open',
            winner_side TEXT,
            pnl_taker_usd REAL,
            pnl_maker_usd REAL,
            settled_at TEXT
        )
        """
        ddl_heartbeats = f"""
        CREATE TABLE IF NOT EXISTS watcher_heartbeats (
            id {id_col},
            recorded_at TEXT,
            active_events INTEGER,
            live_matches INTEGER,
            new_trades INTEGER,
            settled_trades INTEGER,
            errors_count INTEGER,
            status_note TEXT
        )
        """
        ddl_snapshots = f"""
        CREATE TABLE IF NOT EXISTS market_snapshots (
            id {id_col},
            market_id TEXT,
            event_id TEXT,
            match_id BIGINT,
            label TEXT,
            captured_at TEXT,
            game_time INTEGER,
            rad_best_bid REAL,
            rad_best_ask REAL,
            dire_best_bid REAL,
            dire_best_ask REAL,
            p_market_radiant REAL
        )
        """
        ddl_kv = """
        CREATE TABLE IF NOT EXISTS kv_state (
            key TEXT PRIMARY KEY,
            value TEXT,
            updated_at TEXT
        )
        """
        with self._connection() as conn:
            cur = conn.cursor()
            cur.execute(ddl_trades)
            cur.execute(ddl_heartbeats)
            cur.execute(ddl_snapshots)
            cur.execute(ddl_kv)
            if self.is_postgres:
                cur.execute("ALTER TABLE paper_trades ALTER COLUMN match_id TYPE BIGINT;")
            self._ensure_columns(cur, "paper_trades", EXTRA_TRADE_COLUMNS)

    def _ensure_columns(self, cur, table: str, columns: Dict[str, str]) -> None:
        if self.is_postgres:
            for name, col_type in columns.items():
                cur.execute(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {name} {col_type};")
            return
        cur.execute(f"PRAGMA table_info({table})")
        existing = {row[1] for row in cur.fetchall()}
        for name, col_type in columns.items():
            if name not in existing:
                cur.execute(f"ALTER TABLE {table} ADD COLUMN {name} {col_type}")

    def get_seen_market_ids(self) -> Set[str]:
        with self._connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT market_id FROM paper_trades")
            return {str(r[0]) for r in cur.fetchall()}

    def get_seen_match_ids(self) -> Set[int]:
        with self._connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT DISTINCT match_id FROM paper_trades WHERE match_id IS NOT NULL")
            return {int(r[0]) for r in cur.fetchall()}

    def insert_paper_trade(self, record: Dict[str, Any]) -> bool:
        """Insere um registro em paper_trades de forma idempotente (ignora se market_id já existir)."""
        cols = TRADE_INSERT_COLUMNS
        placeholders = ", ".join(["?"] * len(cols))
        col_list = ", ".join(cols)
        if self.is_postgres:
            sql = f"INSERT INTO paper_trades ({col_list}) VALUES ({placeholders}) ON CONFLICT (market_id) DO NOTHING"
        else:
            sql = f"INSERT OR IGNORE INTO paper_trades ({col_list}) VALUES ({placeholders})"

        row = dict(record)
        for json_col, list_key in (
            ("radiant_heroes_json", "radiant_heroes"),
            ("dire_heroes_json", "dire_heroes"),
            ("radiant_account_ids_json", "radiant_account_ids"),
            ("dire_account_ids_json", "dire_account_ids"),
            ("radiant_bans_json", "radiant_bans"),
            ("dire_bans_json", "dire_bans"),
        ):
            if row.get(json_col) is None:
                row[json_col] = json.dumps(row.get(list_key) or [])
        row["market_id"] = str(row["market_id"])
        row["detected_at"] = row.get("detected_at") or _utc_now_iso()
        for int_col in ("game_time", "radiant_lead", "total_kills"):
            row[int_col] = int(row.get(int_col) or 0)
        for flag_col in ("is_neutral_entry", "is_actionable_taker", "is_actionable_maker", "remake_suspected", "rating_updated"):
            row[flag_col] = 1 if row.get(flag_col) else 0
        row["status"] = row.get("status") or "open"

        vals = tuple(row.get(c) for c in cols)
        with self._connection() as conn:
            cur = conn.cursor()
            cur.execute(self._sql(sql), vals)
            return cur.rowcount > 0

    def get_trade(self, market_id: str) -> Optional[Dict[str, Any]]:
        with self._connection() as conn:
            cur = conn.cursor()
            cur.execute(self._sql("SELECT * FROM paper_trades WHERE market_id = ?"), (str(market_id),))
            rows = self._rows_to_dicts(cur, cur.fetchall())
            return rows[0] if rows else None

    def get_event_exposure_usd(self, event_id: str) -> float:
        """Stake comprometido em todos os mapas já negociados de uma série/evento."""
        with self._connection() as conn:
            cur = conn.cursor()
            cur.execute(self._sql("SELECT * FROM paper_trades WHERE event_id = ?"), (str(event_id),))
            return round(sum(trade_exposure_usd(t) for t in self._rows_to_dicts(cur, cur.fetchall())), 2)

    def get_open_exposure_usd(self) -> float:
        """Stake comprometido em trades ainda não liquidados."""
        with self._connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT * FROM paper_trades WHERE status = 'open'")
            return round(sum(trade_exposure_usd(t) for t in self._rows_to_dicts(cur, cur.fetchall())), 2)

    def flag_remake(self, market_id: str) -> None:
        with self._connection() as conn:
            cur = conn.cursor()
            cur.execute(self._sql("UPDATE paper_trades SET remake_suspected = 1 WHERE market_id = ?"), (str(market_id),))

    def mark_rating_updated(self, market_id: str) -> None:
        with self._connection() as conn:
            cur = conn.cursor()
            cur.execute(self._sql("UPDATE paper_trades SET rating_updated = 1 WHERE market_id = ?"), (str(market_id),))

    # --- Snapshots de mercado (Fase 1: CLV e simulação de fill maker) ---------------------

    def insert_snapshot(self, snapshot: Dict[str, Any]) -> None:
        cols = SNAPSHOT_COLUMNS
        sql = f"INSERT INTO market_snapshots ({', '.join(cols)}) VALUES ({', '.join(['?'] * len(cols))})"
        row = dict(snapshot)
        row["market_id"] = str(row["market_id"])
        row["captured_at"] = row.get("captured_at") or _utc_now_iso()
        with self._connection() as conn:
            cur = conn.cursor()
            cur.execute(self._sql(sql), tuple(row.get(c) for c in cols))

    def get_snapshot_labels(self, market_id: str) -> Set[str]:
        with self._connection() as conn:
            cur = conn.cursor()
            cur.execute(self._sql("SELECT DISTINCT label FROM market_snapshots WHERE market_id = ?"), (str(market_id),))
            return {str(r[0]) for r in cur.fetchall()}

    def list_snapshots(self, market_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            cur = conn.cursor()
            if market_id is None:
                cur.execute("SELECT * FROM market_snapshots ORDER BY id ASC")
            else:
                cur.execute(self._sql("SELECT * FROM market_snapshots WHERE market_id = ? ORDER BY id ASC"), (str(market_id),))
            return self._rows_to_dicts(cur, cur.fetchall())

    # --- Estado chave-valor (Fase 2: rating online persistido entre deploys) ---------------

    def set_state(self, key: str, value: str) -> None:
        if self.is_postgres:
            sql = (
                "INSERT INTO kv_state (key, value, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = EXCLUDED.updated_at"
            )
        else:
            sql = "INSERT OR REPLACE INTO kv_state (key, value, updated_at) VALUES (?, ?, ?)"
        with self._connection() as conn:
            cur = conn.cursor()
            cur.execute(self._sql(sql), (key, value, _utc_now_iso()))

    def get_state(self, key: str) -> Optional[str]:
        with self._connection() as conn:
            cur = conn.cursor()
            cur.execute(self._sql("SELECT value FROM kv_state WHERE key = ?"), (key,))
            row = cur.fetchone()
            return str(row[0]) if row else None

    def _rows_to_dicts(self, cur, rows) -> List[Dict[str, Any]]:
        col_names = [desc[0] for desc in cur.description]
        return [dict(zip(col_names, row)) for row in rows]

    def get_open_trades(self) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT * FROM paper_trades WHERE status = 'open' ORDER BY detected_at ASC")
            return self._rows_to_dicts(cur, cur.fetchall())

    def settle_trade(
        self,
        market_id: str,
        winner_side: str,
        pnl_taker_usd: float,
        pnl_maker_usd: float,
        settled_at: Optional[str] = None,
        payout: Optional[float] = None,
    ) -> None:
        """Liquida o trade. ``payout`` é o valor por share do lado Radiant (1, 0 ou 0.5 em 50-50)."""
        sql = """
        UPDATE paper_trades
        SET status = 'settled',
            winner_side = ?,
            pnl_taker_usd = ?,
            pnl_maker_usd = ?,
            settled_at = ?,
            payout = ?
        WHERE market_id = ?
        """
        with self._connection() as conn:
            cur = conn.cursor()
            cur.execute(
                self._sql(sql),
                (
                    winner_side,
                    float(pnl_taker_usd),
                    float(pnl_maker_usd),
                    settled_at or _utc_now_iso(),
                    payout,
                    str(market_id),
                ),
            )

    def list_all_trades(self, limit: int = 500) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM paper_trades ORDER BY detected_at DESC LIMIT ?"
        with self._connection() as conn:
            cur = conn.cursor()
            cur.execute(self._sql(sql), (int(limit),))
            return self._rows_to_dicts(cur, cur.fetchall())

    def record_heartbeat(
        self,
        active_events: int,
        live_matches: int,
        new_trades: int,
        settled_trades: int,
        errors_count: int,
        status_note: str = "ok",
    ) -> None:
        sql = """
        INSERT INTO watcher_heartbeats
        (recorded_at, active_events, live_matches, new_trades, settled_trades, errors_count, status_note)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """
        with self._connection() as conn:
            cur = conn.cursor()
            cur.execute(
                self._sql(sql),
                (_utc_now_iso(), int(active_events), int(live_matches), int(new_trades), int(settled_trades), int(errors_count), status_note),
            )

    def get_latest_heartbeat(self) -> Optional[Dict[str, Any]]:
        sql = "SELECT * FROM watcher_heartbeats ORDER BY id DESC LIMIT 1"
        with self._connection() as conn:
            cur = conn.cursor()
            cur.execute(sql)
            rows = self._rows_to_dicts(cur, cur.fetchall())
            return rows[0] if rows else None
