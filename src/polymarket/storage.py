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
        with self._connection() as conn:
            cur = conn.cursor()
            cur.execute(ddl_trades)
            cur.execute(ddl_heartbeats)
            if self.is_postgres:
                cur.execute("ALTER TABLE paper_trades ALTER COLUMN match_id TYPE BIGINT;")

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
        cols = [
            "market_id", "event_id", "event_title", "game_number", "match_id", "source",
            "radiant_team", "dire_team", "radiant_outcome_index", "radiant_heroes_json", "dire_heroes_json",
            "detected_at", "game_time", "radiant_lead", "total_kills", "is_neutral_entry", "neutrality_reason",
            "p_lr", "p_nn", "p_ensemble", "market_prob_radiant",
            "chosen_side", "preferred_mode", "best_bid", "best_ask", "spread",
            "vwap_taker", "effective_taker_price", "maker_price", "fee_rate",
            "ev_taker", "ev_maker", "stake_taker_usd", "stake_maker_usd",
            "is_actionable_taker", "is_actionable_maker", "status",
        ]
        placeholders = ", ".join(["?"] * len(cols))
        col_list = ", ".join(cols)
        if self.is_postgres:
            sql = f"INSERT INTO paper_trades ({col_list}) VALUES ({placeholders}) ON CONFLICT (market_id) DO NOTHING"
        else:
            sql = f"INSERT OR IGNORE INTO paper_trades ({col_list}) VALUES ({placeholders})"

        rad_heroes = record.get("radiant_heroes_json")
        if rad_heroes is None:
            rad_heroes = json.dumps(record.get("radiant_heroes") or [])
        dire_heroes = record.get("dire_heroes_json")
        if dire_heroes is None:
            dire_heroes = json.dumps(record.get("dire_heroes") or [])

        vals = (
            str(record["market_id"]),
            record.get("event_id"),
            record.get("event_title"),
            record.get("game_number"),
            record.get("match_id"),
            record.get("source"),
            record.get("radiant_team"),
            record.get("dire_team"),
            record.get("radiant_outcome_index"),
            rad_heroes,
            dire_heroes,
            record.get("detected_at") or _utc_now_iso(),
            int(record.get("game_time") or 0),
            int(record.get("radiant_lead") or 0),
            int(record.get("total_kills") or 0),
            1 if record.get("is_neutral_entry") else 0,
            record.get("neutrality_reason"),
            record.get("p_lr"),
            record.get("p_nn"),
            record.get("p_ensemble"),
            record.get("market_prob_radiant"),
            record.get("chosen_side"),
            record.get("preferred_mode"),
            record.get("best_bid"),
            record.get("best_ask"),
            record.get("spread"),
            record.get("vwap_taker"),
            record.get("effective_taker_price"),
            record.get("maker_price"),
            record.get("fee_rate"),
            record.get("ev_taker"),
            record.get("ev_maker"),
            record.get("stake_taker_usd"),
            record.get("stake_maker_usd"),
            1 if record.get("is_actionable_taker") else 0,
            1 if record.get("is_actionable_maker") else 0,
            record.get("status") or "open",
        )
        with self._connection() as conn:
            cur = conn.cursor()
            cur.execute(self._sql(sql), vals)
            return cur.rowcount > 0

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
    ) -> None:
        sql = """
        UPDATE paper_trades
        SET status = 'settled',
            winner_side = ?,
            pnl_taker_usd = ?,
            pnl_maker_usd = ?,
            settled_at = ?
        WHERE market_id = ?
        """
        with self._connection() as conn:
            cur = conn.cursor()
            cur.execute(
                self._sql(sql),
                (winner_side, float(pnl_taker_usd), float(pnl_maker_usd), settled_at or _utc_now_iso(), str(market_id)),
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
