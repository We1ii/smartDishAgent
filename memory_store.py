"""
长期记忆：跨会话记住用户偏好（忌口、口味、设备限制等）。

设计：
  - SQLite data/memory.db（data/*.db 已 gitignore）
  - 按内容去重（同一句话不存两遍）
  - agent 通过 save_memory 工具写入；每次对话启动时注入 system prompt
  - AI 页面提供查看/清空入口
"""
import os
import sqlite3
from datetime import datetime

DB_PATH = os.environ.get("MEMORY_DB_PATH") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "data", "memory.db"
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    content    TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL
);
"""


def _connect():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.executescript(_SCHEMA)
    return conn


def add_memory(content):
    """写入一条记忆，返回是否新增（重复内容不写）"""
    content = (content or "").strip()
    if not content:
        return False
    with _connect() as conn:
        cur = conn.execute(
            "INSERT OR IGNORE INTO memories (content, created_at) VALUES (?, ?)",
            (content, datetime.now().isoformat(timespec="seconds")),
        )
        return cur.rowcount > 0


def list_memories(limit=50):
    """按时间升序返回全部记忆 [{id, content, created_at}, ...]"""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT id, content, created_at FROM memories ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in reversed(rows)]


def clear_memories():
    with _connect() as conn:
        conn.execute("DELETE FROM memories")


def delete_memory(content):
    """
    删除一条记忆（AI 通过 forget_memory 工具调用，需用户批准），返回是否删到。
    先精确匹配；未命中再做双向包含（用户说"忘记我不吃香菜"也能删掉"不吃香菜"）。
    """
    content = (content or "").strip()
    if not content:
        return False
    with _connect() as conn:
        cur = conn.execute("DELETE FROM memories WHERE content = ?", (content,))
        if cur.rowcount == 0:
            cur = conn.execute(
                "DELETE FROM memories WHERE instr(?, content) > 0 OR instr(content, ?) > 0",
                (content, content),
            )
        return cur.rowcount > 0


def count():
    with _connect() as conn:
        return conn.execute("SELECT COUNT(*) AS n FROM memories").fetchone()["n"]


def format_for_prompt(max_items=10):
    """格式化成注入 system prompt 的文本；无记忆时返回空串"""
    items = list_memories(limit=max_items)
    if not items:
        return ""
    lines = [f"- {m['content']}" for m in items]
    more = count() - len(items)
    if more > 0:
        lines.append(f"- （另有 {more} 条较早记忆略）")
    return "\n".join(lines)
