"""Durable SQLite Metadata & Governance Persistence Layer (v3 with Token & Latency Analytics).

Persists across restarts:
  - `sys_session_turns`  : Multi-turn conversation state & resolved slots per session_id
  - `sys_audit_logs`     : Full compliance audit trail + OpenTelemetry Spans + Token Usage/Savings
  - `sys_flywheel_queue` : Bad-case annotation & human review queue (PENDING -> APPROVED)
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.models import AuditRecord, ConversationTurn, RouteLevel, SpanRecord


METADATA_DDL = """
CREATE TABLE IF NOT EXISTS sys_session_turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    resolved_slots_json TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sess_turns ON sys_session_turns(session_id, id);

CREATE TABLE IF NOT EXISTS sys_audit_logs (
    audit_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    user_id TEXT NOT NULL,
    role TEXT NOT NULL,
    raw_query TEXT NOT NULL,
    rewritten_query TEXT NOT NULL,
    route TEXT NOT NULL,
    status TEXT NOT NULL,
    executed_sqls_json TEXT NOT NULL,
    spans_json TEXT NOT NULL,
    row_count INTEGER NOT NULL,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    saved_tokens INTEGER NOT NULL DEFAULT 0,
    token_saving_pct REAL NOT NULL DEFAULT 0.0,
    blocked_reason TEXT,
    latency_ms REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS sys_flywheel_queue (
    item_id TEXT PRIMARY KEY,
    audit_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    raw_query TEXT NOT NULL,
    root_cause TEXT,
    candidate_sql TEXT,
    comment TEXT,
    review_status TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


class MetadataStore:
    """SQLite-backed governance store for sessions, audit trail, token metrics, and flywheel."""

    def __init__(self, meta_db_path: Path):
        self.meta_db_path = meta_db_path
        self.meta_db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as conn:
            conn.executescript(METADATA_DDL)
            # Smooth schema migration if older v2 meta DB exists without token columns
            existing_cols = {
                r["name"] for r in conn.execute("PRAGMA table_info(sys_audit_logs)").fetchall()
            }
            if "total_tokens" not in existing_cols:
                conn.execute("ALTER TABLE sys_audit_logs ADD COLUMN total_tokens INTEGER NOT NULL DEFAULT 0")
            if "saved_tokens" not in existing_cols:
                conn.execute("ALTER TABLE sys_audit_logs ADD COLUMN saved_tokens INTEGER NOT NULL DEFAULT 0")
            if "token_saving_pct" not in existing_cols:
                conn.execute("ALTER TABLE sys_audit_logs ADD COLUMN token_saving_pct REAL NOT NULL DEFAULT 0.0")

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.meta_db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def append_turn(
        self,
        session_id: str,
        role: str,
        content: str,
        resolved_slots: Optional[Dict[str, Any]] = None,
    ) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO sys_session_turns (session_id, role, content, resolved_slots_json, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    session_id,
                    role,
                    content,
                    json.dumps(resolved_slots, ensure_ascii=False) if resolved_slots else None,
                    datetime.now().isoformat(timespec="seconds"),
                ),
            )

    def load_session_history(self, session_id: str, limit: int = 12) -> List[ConversationTurn]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT role, content, resolved_slots_json FROM sys_session_turns "
                "WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                (session_id, limit),
            ).fetchall()
        turns: List[ConversationTurn] = []
        for r in reversed(rows):
            slots = json.loads(r["resolved_slots_json"]) if r["resolved_slots_json"] else None
            turns.append(ConversationTurn(role=r["role"], content=r["content"], resolved_slots=slots))
        return turns

    def save_audit(self, record: AuditRecord) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO sys_audit_logs "
                "(audit_id, session_id, timestamp, user_id, role, raw_query, rewritten_query, "
                "route, status, executed_sqls_json, spans_json, row_count, total_tokens, "
                "saved_tokens, token_saving_pct, blocked_reason, latency_ms) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record.audit_id,
                    record.session_id,
                    record.timestamp,
                    record.user_id,
                    record.role,
                    record.raw_query,
                    record.rewritten_query,
                    record.route.value,
                    record.status,
                    json.dumps(record.executed_sqls, ensure_ascii=False),
                    json.dumps([s.model_dump() for s in record.spans], ensure_ascii=False),
                    record.row_count,
                    record.total_tokens,
                    record.saved_tokens,
                    record.token_saving_pct,
                    record.blocked_reason,
                    record.latency_ms,
                ),
            )

    def get_audit_by_id(self, audit_id: str) -> Optional[AuditRecord]:
        with self._conn() as conn:
            r = conn.execute("SELECT * FROM sys_audit_logs WHERE audit_id = ?", (audit_id,)).fetchone()
        return self._row_to_audit(r) if r else None

    def list_audits(self, limit: int = 50) -> List[AuditRecord]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM sys_audit_logs ORDER BY rowid DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._row_to_audit(r) for r in reversed(rows)]

    def get_observability_summary(self) -> Dict[str, Any]:
        """Aggregate system-wide latency percentiles, token consumption, and token savings."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT route, status, latency_ms, total_tokens, saved_tokens FROM sys_audit_logs"
            ).fetchall()
        if not rows:
            return {
                "total_requests": 0,
                "p50_latency_ms": 0.0,
                "p95_latency_ms": 0.0,
                "total_tokens_consumed": 0,
                "total_tokens_saved": 0,
                "overall_token_saving_pct": 0.0,
                "route_distribution": {},
            }

        latencies = sorted(float(r["latency_ms"]) for r in rows)
        p50 = latencies[len(latencies) // 2]
        p95 = latencies[min(int(len(latencies) * 0.95), len(latencies) - 1)]
        consumed = sum(int(r["total_tokens"]) for r in rows)
        saved = sum(int(r["saved_tokens"]) for r in rows)
        baseline = consumed + saved
        saving_pct = round((saved / baseline * 100.0), 1) if baseline > 0 else 0.0

        dist: Dict[str, int] = {}
        for r in rows:
            rt = r["route"]
            dist[rt] = dist.get(rt, 0) + 1

        return {
            "total_requests": len(rows),
            "p50_latency_ms": round(p50, 2),
            "p95_latency_ms": round(p95, 2),
            "total_tokens_consumed": consumed,
            "total_tokens_saved": saved,
            "overall_token_saving_pct": saving_pct,
            "route_distribution": dist,
        }

    @staticmethod
    def _row_to_audit(r: sqlite3.Row) -> AuditRecord:
        spans_raw = json.loads(r["spans_json"]) if r["spans_json"] else []
        return AuditRecord(
            audit_id=r["audit_id"],
            session_id=r["session_id"],
            timestamp=r["timestamp"],
            user_id=r["user_id"],
            role=r["role"],
            raw_query=r["raw_query"],
            rewritten_query=r["rewritten_query"],
            route=RouteLevel(r["route"]),
            status=r["status"],
            executed_sqls=json.loads(r["executed_sqls_json"]),
            spans=[SpanRecord(**s) for s in spans_raw],
            row_count=r["row_count"],
            total_tokens=r["total_tokens"],
            saved_tokens=r["saved_tokens"],
            token_saving_pct=r["token_saving_pct"],
            blocked_reason=r["blocked_reason"],
            latency_ms=r["latency_ms"],
        )

    def enqueue_flywheel_item(
        self,
        audit_id: str,
        user_id: str,
        raw_query: str,
        root_cause: Optional[str],
        candidate_sql: Optional[str],
        comment: Optional[str],
        review_status: str = "PENDING",
    ) -> str:
        item_id = f"FW-{uuid.uuid4().hex[:8].upper()}"
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO sys_flywheel_queue VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    item_id,
                    audit_id,
                    user_id,
                    raw_query,
                    root_cause,
                    candidate_sql,
                    comment,
                    review_status,
                    datetime.now().isoformat(timespec="seconds"),
                ),
            )
        return item_id

    def approve_flywheel_item(self, item_id: str) -> Optional[Dict[str, Any]]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM sys_flywheel_queue WHERE item_id = ?", (item_id,)
            ).fetchone()
            if not row:
                return None
            conn.execute(
                "UPDATE sys_flywheel_queue SET review_status = 'APPROVED' WHERE item_id = ?",
                (item_id,),
            )
            return dict(row) | {"review_status": "APPROVED"}

    def list_flywheel_items(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM sys_flywheel_queue WHERE review_status = ? ORDER BY created_at DESC",
                    (status,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM sys_flywheel_queue ORDER BY created_at DESC"
                ).fetchall()
        return [dict(r) for r in rows]
