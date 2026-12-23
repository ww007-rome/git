"""SQLite 数据访问层。"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from typing import Iterator

from . import config


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def connect() -> sqlite3.Connection:
    config.ensure_data_dir()
    conn = sqlite3.connect(str(config.DB_PATH), timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 8000")
    return conn


@contextmanager
def transaction() -> Iterator[sqlite3.Connection]:
    conn = connect()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL DEFAULT '新的对话',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    meta_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id, id);
CREATE TABLE IF NOT EXISTS session_state (
    conversation_id TEXT PRIMARY KEY REFERENCES conversations(id) ON DELETE CASCADE,
    state_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS tickets (
    ticket_no TEXT PRIMARY KEY,
    conversation_id TEXT,
    employee_id TEXT NOT NULL,
    department TEXT NOT NULL,
    device_id TEXT NOT NULL,
    symptom TEXT NOT NULL,
    started_at TEXT NOT NULL,
    urgency TEXT NOT NULL,
    summary TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT '待受理',
    assignee TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS accounts (
    employee_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    department TEXT NOT NULL,
    status TEXT NOT NULL,
    locked_reason TEXT NOT NULL DEFAULT '',
    password_expires_in_days INTEGER NOT NULL,
    mfa_enabled INTEGER NOT NULL DEFAULT 1,
    last_login TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS handoffs (
    handoff_no TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    ticket_no TEXT NOT NULL DEFAULT '',
    trigger_reason TEXT NOT NULL,
    summary TEXT NOT NULL,
    priority TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT '待接入',
    assignee TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS interaction_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL,
    intent TEXT NOT NULL,
    route TEXT NOT NULL,
    confidence REAL,
    citations_json TEXT NOT NULL DEFAULT '[]',
    latency_ms INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    detail TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS turn_requests (
    request_id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    response_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


SEED_ACCOUNTS = [
    (
        "IT2026001", "林晓宇（演示）", "研发部", "正常", "", 12, 1,
        "2026-12-22T09:10:00+08:00",
    ),
    (
        "FN2026018", "周明（演示）", "财务部", "已锁定", "连续 5 次输入错误密码", 3, 1,
        "2026-12-22T08:35:00+08:00",
    ),
    (
        "MK2026032", "陈思（演示）", "市场部", "正常", "", 45, 0,
        "2026-12-21T18:20:00+08:00",
    ),
]


SEED_TICKETS = [
    (
        "TK-20261218-001", "演示会话", "IT2026001", "研发部", "PC-2024-018",
        "无法开机，电源指示灯不亮", "2026-12-18 上午", "普通",
        "研发部员工林晓宇反馈设备 PC-2024-018 无法开机，电源指示灯不亮。",
        "处理中", "值班工程师 陈工", "2026-12-18T09:20:00+08:00", "2026-12-18T10:05:00+08:00",
    ),
    (
        "TK-20261219-002", "演示会话", "FN2026018", "财务部", "PR-2023-006",
        "打印机卡纸，无法出票", "2026-12-19 14:30", "紧急",
        "财务部员工周明反馈打印机 PR-2023-006 卡纸，无法打印票据，影响月底结算。",
        "待受理", "", "2026-12-19T14:36:00+08:00", "2026-12-19T14:36:00+08:00",
    ),
    (
        "TK-20261220-003", "演示会话", "MK2026032", "市场部", "NB-2025-011",
        "无线网络频繁掉线", "2026-12-20 下午", "普通",
        "市场部员工陈思反馈笔记本 NB-2025-011 在工位连接无线网络时频繁掉线。",
        "已解决", "网络组 李工", "2026-12-20T15:10:00+08:00", "2026-12-21T11:25:00+08:00",
    ),
]


def init_db() -> None:
    config.ensure_data_dir()
    conn = connect()
    try:
        conn.executescript(SCHEMA)
        if conn.execute("SELECT COUNT(*) FROM accounts").fetchone()[0] == 0:
            conn.executemany(
                """INSERT INTO accounts
                (employee_id, name, department, status, locked_reason,
                 password_expires_in_days, mfa_enabled, last_login)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                SEED_ACCOUNTS,
            )
        if conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] == 0:
            conn.executemany(
                """INSERT INTO tickets
                (ticket_no, conversation_id, employee_id, department, device_id,
                 symptom, started_at, urgency, summary, status, assignee, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                SEED_TICKETS,
            )
        conn.commit()
    finally:
        conn.close()
