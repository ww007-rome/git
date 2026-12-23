"""业务数据的查询与写入。所有 SQL 都集中在这里，便于审计和测试。"""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from typing import Any

from .db import connect, now_iso, transaction


TICKET_STATUSES = ("待受理", "处理中", "已解决", "已关闭")
HANDOFF_STATUSES = ("待接入", "处理中", "已解决")


def _row(row: Any) -> dict[str, Any] | None:
    return dict(row) if row is not None else None


# ---------- conversations & messages ----------


def create_conversation(title: str = "新的对话") -> dict[str, Any]:
    conversation_id = uuid.uuid4().hex[:12]
    stamp = now_iso()
    with transaction() as conn:
        conn.execute(
            "INSERT INTO conversations(id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (conversation_id, title, stamp, stamp),
        )
        conn.execute(
            "INSERT INTO session_state(conversation_id, state_json, updated_at) VALUES (?, '{}', ?)",
            (conversation_id, stamp),
        )
    return get_conversation(conversation_id)  # type: ignore[return-value]


def get_conversation(conversation_id: str) -> dict[str, Any] | None:
    conn = connect()
    try:
        item = _row(
            conn.execute("SELECT * FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
        )
        return item
    finally:
        conn.close()


def maybe_set_title(conversation_id: str, text: str) -> None:
    compact = " ".join(text.split())
    if not compact:
        return
    title = compact[:26] + ("…" if len(compact) > 26 else "")
    with transaction() as conn:
        conn.execute(
            """UPDATE conversations SET title = ?, updated_at = ?
               WHERE id = ? AND title = '新的对话'""",
            (title, now_iso(), conversation_id),
        )


def touch_conversation(conversation_id: str) -> None:
    with transaction() as conn:
        conn.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?", (now_iso(), conversation_id)
        )


def add_message(
    conversation_id: str, role: str, content: str, meta: dict[str, Any] | None = None
) -> dict[str, Any]:
    stamp = now_iso()
    with transaction() as conn:
        cursor = conn.execute(
            """INSERT INTO messages(conversation_id, role, content, meta_json, created_at)
               VALUES (?, ?, ?, ?, ?)""",
            (conversation_id, role, content, json.dumps(meta or {}, ensure_ascii=False), stamp),
        )
        conn.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?", (stamp, conversation_id)
        )
        message_id = cursor.lastrowid
    return {
        "id": message_id,
        "role": role,
        "content": content,
        "meta": meta or {},
        "created_at": stamp,
    }


def get_messages(conversation_id: str) -> list[dict[str, Any]]:
    conn = connect()
    try:
        rows = conn.execute(
            "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id ASC",
            (conversation_id,),
        ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            try:
                meta = json.loads(item.pop("meta_json") or "{}")
            except json.JSONDecodeError:
                meta = {}
            item["meta"] = meta
            result.append(item)
        return result
    finally:
        conn.close()


# ---------- per-conversation state & idempotency ----------


def get_state(conversation_id: str) -> dict[str, Any]:
    conn = connect()
    try:
        row = conn.execute(
            "SELECT state_json FROM session_state WHERE conversation_id = ?", (conversation_id,)
        ).fetchone()
        return json.loads(row["state_json"]) if row else {}
    finally:
        conn.close()


def save_state(conversation_id: str, state: dict[str, Any]) -> None:
    with transaction() as conn:
        conn.execute(
            """INSERT INTO session_state(conversation_id, state_json, updated_at)
               VALUES (?, ?, ?)
               ON CONFLICT(conversation_id) DO UPDATE SET state_json = excluded.state_json,
                                                         updated_at = excluded.updated_at""",
            (conversation_id, json.dumps(state, ensure_ascii=False), now_iso()),
        )


def get_cached_turn(request_id: str) -> dict[str, Any] | None:
    conn = connect()
    try:
        row = conn.execute(
            "SELECT response_json FROM turn_requests WHERE request_id = ?", (request_id,)
        ).fetchone()
        return json.loads(row["response_json"]) if row else None
    finally:
        conn.close()


def save_cached_turn(request_id: str, conversation_id: str, response: dict[str, Any]) -> None:
    with transaction() as conn:
        conn.execute(
            """INSERT OR IGNORE INTO turn_requests(request_id, conversation_id, response_json, created_at)
               VALUES (?, ?, ?, ?)""",
            (request_id, conversation_id, json.dumps(response, ensure_ascii=False), now_iso()),
        )


# ---------- accounts ----------


def get_account(employee_id: str) -> dict[str, Any] | None:
    conn = connect()
    try:
        item = _row(
            conn.execute(
                "SELECT * FROM accounts WHERE UPPER(employee_id) = UPPER(?)", (employee_id,)
            ).fetchone()
        )
        if item:
            item["mfa_enabled"] = bool(item["mfa_enabled"])
        return item
    finally:
        conn.close()


# ---------- tickets ----------


def _next_daily_no(conn: Any, table: str, column: str, prefix: str) -> str:
    day = datetime.now().strftime("%Y%m%d")
    like = f"{prefix}-{day}-%"
    row = conn.execute(
        f"SELECT {column} FROM {table} WHERE {column} LIKE ? ORDER BY {column} DESC LIMIT 1",
        (like,),
    ).fetchone()
    next_seq = int(str(row[0]).rsplit("-", 1)[1]) + 1 if row else 1
    return f"{prefix}-{day}-{next_seq:03d}"


def create_ticket(
    *,
    conversation_id: str,
    employee_id: str,
    department: str,
    device_id: str,
    symptom: str,
    started_at: str,
    urgency: str,
    summary: str,
) -> dict[str, Any]:
    stamp = now_iso()
    with transaction() as conn:
        ticket_no = _next_daily_no(conn, "tickets", "ticket_no", "TK")
        conn.execute(
            """INSERT INTO tickets
            (ticket_no, conversation_id, employee_id, department, device_id, symptom,
             started_at, urgency, summary, status, assignee, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, '待受理', '', ?, ?)""",
            (
                ticket_no, conversation_id, employee_id, department, device_id, symptom,
                started_at, urgency, summary, stamp, stamp,
            ),
        )
    return get_ticket(ticket_no)  # type: ignore[return-value]


def get_ticket(ticket_no: str) -> dict[str, Any] | None:
    conn = connect()
    try:
        return _row(conn.execute("SELECT * FROM tickets WHERE ticket_no = ?", (ticket_no,)).fetchone())
    finally:
        conn.close()


def list_tickets(limit: int = 100) -> list[dict[str, Any]]:
    conn = connect()
    try:
        rows = conn.execute(
            """SELECT * FROM tickets ORDER BY
               CASE status WHEN '待受理' THEN 0 WHEN '处理中' THEN 1 WHEN '已解决' THEN 2 ELSE 3 END,
               created_at DESC LIMIT ?""",
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def update_ticket_status(ticket_no: str, status: str, assignee: str | None = None) -> dict[str, Any] | None:
    if status not in TICKET_STATUSES:
        raise ValueError("不支持的工单状态")
    stamp = now_iso()
    with transaction() as conn:
        existing = conn.execute("SELECT * FROM tickets WHERE ticket_no = ?", (ticket_no,)).fetchone()
        if not existing:
            return None
        next_assignee = assignee if assignee is not None else existing["assignee"]
        if status == "处理中" and not next_assignee:
            next_assignee = "值班工程师 陈工"
        conn.execute(
            "UPDATE tickets SET status = ?, assignee = ?, updated_at = ? WHERE ticket_no = ?",
            (status, next_assignee, stamp, ticket_no),
        )
    return get_ticket(ticket_no)


# ---------- handoffs ----------


def create_handoff(
    *,
    conversation_id: str,
    ticket_no: str,
    trigger_reason: str,
    summary: str,
    priority: str,
) -> dict[str, Any]:
    stamp = now_iso()
    with transaction() as conn:
        handoff_no = _next_daily_no(conn, "handoffs", "handoff_no", "HO")
        conn.execute(
            """INSERT INTO handoffs
            (handoff_no, conversation_id, ticket_no, trigger_reason, summary, priority,
             status, assignee, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, '待接入', '', ?, ?)""",
            (handoff_no, conversation_id, ticket_no, trigger_reason, summary, priority, stamp, stamp),
        )
    return get_handoff(handoff_no)  # type: ignore[return-value]


def get_handoff(handoff_no: str) -> dict[str, Any] | None:
    conn = connect()
    try:
        return _row(
            conn.execute("SELECT * FROM handoffs WHERE handoff_no = ?", (handoff_no,)).fetchone()
        )
    finally:
        conn.close()


def list_handoffs(limit: int = 100) -> list[dict[str, Any]]:
    conn = connect()
    try:
        rows = conn.execute(
            """SELECT * FROM handoffs ORDER BY
               CASE status WHEN '待接入' THEN 0 WHEN '处理中' THEN 1 ELSE 2 END,
               created_at DESC LIMIT ?""",
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def update_handoff_status(handoff_no: str, status: str, assignee: str | None = None) -> dict[str, Any] | None:
    if status not in HANDOFF_STATUSES:
        raise ValueError("不支持的人工队列状态")
    with transaction() as conn:
        existing = conn.execute("SELECT * FROM handoffs WHERE handoff_no = ?", (handoff_no,)).fetchone()
        if not existing:
            return None
        next_assignee = assignee or existing["assignee"]
        if status == "处理中" and not next_assignee:
            next_assignee = "值班工程师 陈工"
        conn.execute(
            "UPDATE handoffs SET status = ?, assignee = ?, updated_at = ? WHERE handoff_no = ?",
            (status, next_assignee, now_iso(), handoff_no),
        )
    return get_handoff(handoff_no)


# ---------- interaction logs ----------


def add_log(
    *,
    conversation_id: str,
    intent: str,
    route: str,
    confidence: float | None,
    citations: list[dict[str, Any]],
    latency_ms: int,
    status: str,
    detail: str = "",
) -> int:
    with transaction() as conn:
        cursor = conn.execute(
            """INSERT INTO interaction_logs
            (conversation_id, intent, route, confidence, citations_json, latency_ms, status, detail, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                conversation_id, intent, route, confidence,
                json.dumps(citations, ensure_ascii=False), latency_ms, status, detail, now_iso(),
            ),
        )
        return int(cursor.lastrowid)


def list_logs(limit: int = 100) -> list[dict[str, Any]]:
    conn = connect()
    try:
        rows = conn.execute(
            "SELECT * FROM interaction_logs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["citations"] = json.loads(item.pop("citations_json") or "[]")
            result.append(item)
        return result
    finally:
        conn.close()


def dashboard_stats() -> dict[str, Any]:
    conn = connect()
    try:
        count = lambda sql: int(conn.execute(sql).fetchone()[0])  # noqa: E731
        total_logs = count("SELECT COUNT(*) FROM interaction_logs")
        handoff_logs = count("SELECT COUNT(*) FROM interaction_logs WHERE route = 'handoff'")
        unresolved = count(
            "SELECT COUNT(*) FROM interaction_logs WHERE status IN ('unresolved', 'abstained')"
        )
        average_latency = conn.execute(
            "SELECT COALESCE(AVG(latency_ms), 0) FROM interaction_logs WHERE route != 'greeting'"
        ).fetchone()[0]
        metrics = {
            "total_interactions": total_logs,
            "self_service_rate": round(100 * (1 - (handoff_logs + unresolved) / total_logs), 1)
            if total_logs else 0.0,
            "handoff_rate": round(100 * handoff_logs / total_logs, 1) if total_logs else 0.0,
            "avg_latency_ms": round(float(average_latency or 0), 1),
        }
        return {
            "metrics": metrics,
            "open_tickets": count("SELECT COUNT(*) FROM tickets WHERE status IN ('待受理', '处理中')"),
            "open_handoffs": count("SELECT COUNT(*) FROM handoffs WHERE status IN ('待接入', '处理中')"),
            "waiting_handoffs": count("SELECT COUNT(*) FROM handoffs WHERE status = '待接入'"),
            "total_tickets": count("SELECT COUNT(*) FROM tickets"),
            "total_conversations": count("SELECT COUNT(*) FROM conversations"),
            "total_handoffs": count("SELECT COUNT(*) FROM handoffs"),
        }
    finally:
        conn.close()
