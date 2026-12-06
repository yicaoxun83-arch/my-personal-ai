"""基于 SQLite 的会话历史、长期记忆与个性化配置存储模块。"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from config import DB_PATH, ensure_directories


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@dataclass
class Conversation:
    id: int
    title: str
    created_at: str
    updated_at: str


@dataclass
class ChatMessage:
    id: int
    conversation_id: int
    role: str
    content: str
    tool_traces: list[dict[str, Any]]
    citations: list[dict[str, Any]]
    created_at: str


@dataclass
class MemoryItem:
    id: int
    category: str
    content: str
    importance: int
    created_at: str
    updated_at: str


def _search_memory_items(
    items: list[MemoryItem], query: str, limit: int = 10
) -> list[MemoryItem]:
    q = query.strip().lower()
    if not q:
        return items[:limit]

    q_tokens = [tok for tok in q.replace("，", " ").replace(",", " ").split() if tok]
    scored: list[tuple[float, MemoryItem]] = []
    for item in items:
        text = item.content.lower()
        score = 0.0
        if q in text:
            score += 5.0
        for tok in q_tokens:
            if tok in text:
                score += 2.0
        if score > 0:
            scored.append((score + item.importance * 0.2, item))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored[:limit]]


def _format_memory_items(items: list[MemoryItem]) -> str:
    if not items:
        return "暂无已保存的长期记忆。"
    return "\n".join(
        f"- [{item.category} | 重要度 {item.importance}] {item.content}" for item in items
    )


class MemoryStore:
    """管理对话记录、长期记忆及应用设置的 SQLite 存储类。"""

    def __init__(self, db_path: Path | None = None) -> None:
        ensure_directories()
        self.db_path = db_path or DB_PATH
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tool_traces_json TEXT NOT NULL DEFAULT '[]',
                    citations_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    category TEXT NOT NULL DEFAULT 'general',
                    content TEXT NOT NULL,
                    importance INTEGER NOT NULL DEFAULT 3,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS app_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )

    # ---------- 会话与消息 ----------

    def create_conversation(self, title: str = "新对话") -> Conversation:
        now = _now_iso()
        with self._connect() as conn:
            cursor = conn.execute(
                "INSERT INTO conversations (title, created_at, updated_at) VALUES (?, ?, ?)",
                (title, now, now),
            )
            conv_id = int(cursor.lastrowid)
        return Conversation(id=conv_id, title=title, created_at=now, updated_at=now)

    def list_conversations(self) -> list[Conversation]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, title, created_at, updated_at FROM conversations ORDER BY updated_at DESC, id DESC"
            ).fetchall()
        return [
            Conversation(
                id=row["id"],
                title=row["title"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )
            for row in rows
        ]

    def rename_conversation(self, conversation_id: int, new_title: str) -> None:
        now = _now_iso()
        with self._connect() as conn:
            conn.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                (new_title.strip() or "未命名对话", now, conversation_id),
            )

    def delete_conversation(self, conversation_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))

    def add_message(
        self,
        conversation_id: int,
        role: str,
        content: str,
        tool_traces: list[dict[str, Any]] | None = None,
        citations: list[dict[str, Any]] | None = None,
    ) -> ChatMessage:
        now = _now_iso()
        traces_json = json.dumps(tool_traces or [], ensure_ascii=False)
        citations_json = json.dumps(citations or [], ensure_ascii=False)
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO messages (conversation_id, role, content, tool_traces_json, citations_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (conversation_id, role, content, traces_json, citations_json, now),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conversation_id),
            )
            msg_id = int(cursor.lastrowid)
        return ChatMessage(
            id=msg_id,
            conversation_id=conversation_id,
            role=role,
            content=content,
            tool_traces=tool_traces or [],
            citations=citations or [],
            created_at=now,
        )

    def get_messages(self, conversation_id: int) -> list[ChatMessage]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, conversation_id, role, content, tool_traces_json, citations_json, created_at
                FROM messages
                WHERE conversation_id = ?
                ORDER BY id ASC
                """,
                (conversation_id,),
            ).fetchall()
        return [
            ChatMessage(
                id=row["id"],
                conversation_id=row["conversation_id"],
                role=row["role"],
                content=row["content"],
                tool_traces=json.loads(row["tool_traces_json"] or "[]"),
                citations=json.loads(row["citations_json"] or "[]"),
                created_at=row["created_at"],
            )
            for row in rows
        ]

    # ---------- 长期记忆 ----------

    def add_memory(
        self,
        content: str,
        category: str = "general",
        importance: int = 3,
    ) -> MemoryItem:
        cleaned = content.strip()
        if not cleaned:
            raise ValueError("记忆内容不能为空")
        clamped_importance = max(1, min(5, int(importance)))
        now = _now_iso()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM memories WHERE content = ?",
                (cleaned,),
            ).fetchone()
            if existing:
                conn.execute(
                    "UPDATE memories SET category = ?, importance = ?, updated_at = ? WHERE id = ?",
                    (category, clamped_importance, now, existing["id"]),
                )
                row = conn.execute(
                    "SELECT * FROM memories WHERE id = ?", (existing["id"],)
                ).fetchone()
            else:
                cursor = conn.execute(
                    """
                    INSERT INTO memories (category, content, importance, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (category, cleaned, clamped_importance, now, now),
                )
                row = conn.execute(
                    "SELECT * FROM memories WHERE id = ?", (cursor.lastrowid,)
                ).fetchone()
        return MemoryItem(
            id=row["id"],
            category=row["category"],
            content=row["content"],
            importance=row["importance"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def list_memories(self, limit: int = 100) -> list[MemoryItem]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, category, content, importance, created_at, updated_at
                FROM memories
                ORDER BY importance DESC, updated_at DESC, id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            MemoryItem(
                id=row["id"],
                category=row["category"],
                content=row["content"],
                importance=row["importance"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )
            for row in rows
        ]

    def search_memories(self, query: str, limit: int = 10) -> list[MemoryItem]:
        return _search_memory_items(self.list_memories(limit=200), query, limit=limit)

    def delete_memory(self, memory_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))

    def format_memories_for_prompt(self, limit: int = 15) -> str:
        return _format_memory_items(self.list_memories(limit=limit))

    # ---------- 应用配置 ----------

    def get_setting(self, key: str, default: str = "") -> str:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM app_settings WHERE key = ?",
                (key,),
            ).fetchone()
        return row["value"] if row else default

    def set_setting(self, key: str, value: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO app_settings (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (key, value),
            )


class EphemeralMemoryStore:
    """仅保存在当前访客内存状态中的隔离存储（用于公开分享模式，避免跨用户串数据）。"""

    def __init__(self, state_dict: dict[str, Any] | None = None) -> None:
        self._state = state_dict if state_dict is not None else {}
        self._state.setdefault("next_conv_id", 1)
        self._state.setdefault("next_msg_id", 1)
        self._state.setdefault("next_mem_id", 1)
        self._state.setdefault("conversations", [])
        self._state.setdefault("messages", [])
        self._state.setdefault("memories", [])
        self._state.setdefault("settings", {})

    def create_conversation(self, title: str = "新对话") -> Conversation:
        now = _now_iso()
        cid = int(self._state["next_conv_id"])
        self._state["next_conv_id"] = cid + 1
        conv = Conversation(id=cid, title=title, created_at=now, updated_at=now)
        self._state["conversations"].append(conv)
        return conv

    def list_conversations(self) -> list[Conversation]:
        return sorted(
            self._state["conversations"],
            key=lambda c: (c.updated_at, c.id),
            reverse=True,
        )

    def rename_conversation(self, conversation_id: int, new_title: str) -> None:
        now = _now_iso()
        for conv in self._state["conversations"]:
            if conv.id == conversation_id:
                conv.title = new_title.strip() or "未命名对话"
                conv.updated_at = now
                break

    def delete_conversation(self, conversation_id: int) -> None:
        self._state["conversations"] = [
            c for c in self._state["conversations"] if c.id != conversation_id
        ]
        self._state["messages"] = [
            m for m in self._state["messages"] if m.conversation_id != conversation_id
        ]

    def add_message(
        self,
        conversation_id: int,
        role: str,
        content: str,
        tool_traces: list[dict[str, Any]] | None = None,
        citations: list[dict[str, Any]] | None = None,
    ) -> ChatMessage:
        now = _now_iso()
        mid = int(self._state["next_msg_id"])
        self._state["next_msg_id"] = mid + 1
        msg = ChatMessage(
            id=mid,
            conversation_id=conversation_id,
            role=role,
            content=content,
            tool_traces=tool_traces or [],
            citations=citations or [],
            created_at=now,
        )
        self._state["messages"].append(msg)
        for conv in self._state["conversations"]:
            if conv.id == conversation_id:
                conv.updated_at = now
                break
        return msg

    def get_messages(self, conversation_id: int) -> list[ChatMessage]:
        return [m for m in self._state["messages"] if m.conversation_id == conversation_id]

    def add_memory(
        self,
        content: str,
        category: str = "general",
        importance: int = 3,
    ) -> MemoryItem:
        cleaned = content.strip()
        if not cleaned:
            raise ValueError("记忆内容不能为空")
        clamped = max(1, min(5, int(importance)))
        now = _now_iso()
        for item in self._state["memories"]:
            if item.content == cleaned:
                item.category = category
                item.importance = clamped
                item.updated_at = now
                return item
        mem_id = int(self._state["next_mem_id"])
        self._state["next_mem_id"] = mem_id + 1
        item = MemoryItem(
            id=mem_id,
            category=category,
            content=cleaned,
            importance=clamped,
            created_at=now,
            updated_at=now,
        )
        self._state["memories"].append(item)
        return item

    def list_memories(self, limit: int = 100) -> list[MemoryItem]:
        items = sorted(
            self._state["memories"],
            key=lambda m: (m.importance, m.updated_at, m.id),
            reverse=True,
        )
        return items[:limit]

    def search_memories(self, query: str, limit: int = 10) -> list[MemoryItem]:
        return _search_memory_items(self.list_memories(limit=200), query, limit=limit)

    def delete_memory(self, memory_id: int) -> None:
        self._state["memories"] = [m for m in self._state["memories"] if m.id != memory_id]

    def format_memories_for_prompt(self, limit: int = 15) -> str:
        return _format_memory_items(self.list_memories(limit=limit))

    def get_setting(self, key: str, default: str = "") -> str:
        return str(self._state["settings"].get(key, default))

    def set_setting(self, key: str, value: str) -> None:
        self._state["settings"][key] = value
