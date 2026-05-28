"""
State store: SQLite tabanlı kalıcı audit trail.

Amaç:
- Her trade, sinyal ve risk kararını değiştirilemez kayıt olarak saklamak.
- CSV dosyaları kaybolsa bile audit trail'den geçmişi yeniden oluşturmak.
- Run idempotency: aynı tarih için aynı verinin iki kez yazılmasını önlemek.

Kullanım:
    store = StateStore(Path("outputs/paper_trading/audit.db"))
    store.log_trade(trade_dict)
    store.log_signal(signal_dict)
    store.log_risk_decision(risk_dict)
"""
from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

logger = logging.getLogger(__name__)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS trade_audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    inserted_at TEXT NOT NULL,
    trade_date TEXT,
    ticker TEXT,
    side TEXT,
    entry_date TEXT,
    exit_date TEXT,
    entry_price REAL,
    exit_price REAL,
    return_pct REAL,
    exit_reason TEXT,
    ranking_score REAL,
    breakout_strength REAL,
    volume_ratio REAL,
    rs_score REAL,
    trend_strength REAL,
    raw_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS signal_audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    inserted_at TEXT NOT NULL,
    signal_date TEXT,
    ticker TEXT,
    ranking_score REAL,
    market_regime_pass INTEGER,
    raw_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS risk_audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    inserted_at TEXT NOT NULL,
    decision_date TEXT,
    decision TEXT,
    max_drawdown REAL,
    open_positions INTEGER,
    raw_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS run_audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    inserted_at TEXT NOT NULL,
    run_date TEXT,
    run_type TEXT,
    status TEXT,
    overridden_params TEXT,
    raw_json TEXT NOT NULL
);
"""


class StateStore:
    """SQLite tabanlı audit trail store."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        logger.info("StateStore başlatıldı: %s", db_path)

    @contextmanager
    def _conn(self) -> Generator[sqlite3.Connection, None, None]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.executescript(_SCHEMA_SQL)

    def _now(self) -> str:
        return datetime.utcnow().isoformat()

    def log_trade(self, trade: Dict[str, Any]) -> None:
        """Kapanan trade'i audit tablosuna yazar. Idempotent değil — her çağrı yazar."""
        with self._conn() as conn:
            conn.execute(
                """INSERT INTO trade_audit
                   (inserted_at, trade_date, ticker, side, entry_date, exit_date,
                    entry_price, exit_price, return_pct, exit_reason,
                    ranking_score, breakout_strength, volume_ratio, rs_score,
                    trend_strength, raw_json)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    self._now(),
                    trade.get("exit_date"),
                    trade.get("ticker"),
                    trade.get("side", "buy"),
                    trade.get("entry_date"),
                    trade.get("exit_date"),
                    trade.get("entry_price"),
                    trade.get("exit_price"),
                    trade.get("return_pct"),
                    trade.get("exit_reason"),
                    trade.get("ranking_score"),
                    trade.get("breakout_strength"),
                    trade.get("volume_ratio"),
                    trade.get("rs_score"),
                    trade.get("trend_strength"),
                    json.dumps(trade, default=str),
                ),
            )

    def log_signal(self, signal: Dict[str, Any]) -> None:
        """Sinyal kararını audit tablosuna yazar."""
        with self._conn() as conn:
            conn.execute(
                """INSERT INTO signal_audit
                   (inserted_at, signal_date, ticker, ranking_score,
                    market_regime_pass, raw_json)
                   VALUES (?,?,?,?,?,?)""",
                (
                    self._now(),
                    signal.get("signal_date") or signal.get("date"),
                    signal.get("ticker"),
                    signal.get("ranking_score"),
                    int(bool(signal.get("market_regime_pass", True))),
                    json.dumps(signal, default=str),
                ),
            )

    def log_risk_decision(self, decision: Dict[str, Any]) -> None:
        """Risk kararını audit tablosuna yazar."""
        with self._conn() as conn:
            conn.execute(
                """INSERT INTO risk_audit
                   (inserted_at, decision_date, decision, max_drawdown,
                    open_positions, raw_json)
                   VALUES (?,?,?,?,?,?)""",
                (
                    self._now(),
                    decision.get("date"),
                    decision.get("decision"),
                    decision.get("max_drawdown"),
                    decision.get("open_positions"),
                    json.dumps(decision, default=str),
                ),
            )

    def log_run(
        self,
        run_date: str,
        run_type: str,
        status: str,
        overridden_params: Optional[List[str]] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Orchestrator run kaydını audit tablosuna yazar."""
        with self._conn() as conn:
            conn.execute(
                """INSERT INTO run_audit
                   (inserted_at, run_date, run_type, status,
                    overridden_params, raw_json)
                   VALUES (?,?,?,?,?,?)""",
                (
                    self._now(),
                    run_date,
                    run_type,
                    status,
                    json.dumps(overridden_params or []),
                    json.dumps(extra or {}, default=str),
                ),
            )

    def get_trades(
        self,
        ticker: Optional[str] = None,
        since_date: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Trade audit kayıtlarını filtreli döndürür."""
        query = "SELECT * FROM trade_audit WHERE 1=1"
        params: List[Any] = []
        if ticker:
            query += " AND ticker = ?"
            params.append(ticker)
        if since_date:
            query += " AND entry_date >= ?"
            params.append(since_date)
        query += " ORDER BY entry_date ASC"
        with self._conn() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    def is_trade_date_logged(self, ticker: str, entry_date: str) -> bool:
        """
        Aynı ticker + entry_date kombinasyonu zaten loglandı mı?
        Idempotency kontrolü için.
        """
        with self._conn() as conn:
            row = conn.execute(
                "SELECT id FROM trade_audit WHERE ticker=? AND entry_date=? LIMIT 1",
                (ticker, entry_date),
            ).fetchone()
        return row is not None

