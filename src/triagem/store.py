"""SQLite local: fila de escalonamento + log de auditoria.

Só o texto mascarado é gravado (e-mail, CPF, telefone). O atendente recebe o motivo, a
intenção, um resumo e os trechos candidatos.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from triagem.pipeline import Decision, Trace
from triagem.sanitize import mask_pii

SCHEMA = """
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    decision TEXT NOT NULL,
    intent TEXT,
    reason TEXT NOT NULL,
    total_ms REAL,
    trace_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS escalations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    intent TEXT,
    reason TEXT NOT NULL,
    priority INTEGER NOT NULL DEFAULT 0,
    summary TEXT NOT NULL,
    attendant_note TEXT,
    candidates_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'aberto'
);
"""

SUMMARY_CHARS = 280  # [ASSUMIDO] cabe numa linha da fila; resumo por LLM custaria latência.


class Store:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with self._conn() as conn:
            conn.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def record(self, trace: Trace) -> None:
        trace_json = mask_pii(trace.model_dump_json())
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO audit_log (request_id, created_at, decision, intent, reason, "
                "total_ms, trace_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    trace.request_id,
                    trace.created_at,
                    trace.decision.value,
                    trace.intent,
                    trace.reason,
                    trace.total_ms,
                    trace_json,
                ),
            )
            if trace.decision is Decision.ESCALAR:
                summary = trace.message_masked
                if len(summary) > SUMMARY_CHARS:
                    summary = summary[:SUMMARY_CHARS].rstrip() + "…"
                candidates = [h.model_dump() for h in trace.hits]
                conn.execute(
                    "INSERT OR IGNORE INTO escalations (request_id, created_at, intent, reason, "
                    "priority, summary, attendant_note, candidates_json) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        trace.request_id,
                        trace.created_at,
                        trace.intent,
                        trace.reason,
                        int(trace.priority),
                        summary,
                        trace.attendant_note,
                        json.dumps(candidates, ensure_ascii=False),
                    ),
                )

    def escalations(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM escalations ORDER BY priority DESC, id DESC LIMIT ?", (limit,)
            ).fetchall()
        out = []
        for row in rows:
            item = dict(row)
            item["candidates"] = json.loads(item.pop("candidates_json"))
            item["priority"] = bool(item["priority"])
            out.append(item)
        return out
