# 会话持久化（base 层）：把聊天历史按 session_id 存进 SQLite
#
# 在整条链路中的位置：与 ratelimit.py 同类——纯存储基础设施，不含业务逻辑。
# 为什么放 base 层：它只做「按 key 读写 JSON」这一件事，不知道什么叫提问、
# 什么叫 Agent；业务语义（历史怎么组装、存档前怎么清洗）都在 api.py。
#
# 为什么用 SQLite：现阶段单进程单机，文件级数据库零部署零运维，
# 标准库自带（不进 requirements.txt）。每次调用独立开短连接，
# 不做跨线程共享连接——避免 sqlite3 的跨线程限制，也省掉手工加锁。
# 将来多实例部署换 Redis/Postgres 时只改本文件，函数签名不变。
#
# 由 api.py 调用：chat 接口带 session_id 时，回答完成后存档，
# 下一轮请求没带 history 就从这里接上（清单 1.1 会话持久化）。

import json
import sqlite3
import time
from pathlib import Path

from app.base.config import SESSIONS_DB_PATH

# 建表语句：session_id 是主键（一个会话一行），history 存整段对话的 JSON 文本
_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    history    TEXT NOT NULL,
    updated_at REAL NOT NULL
)
"""


def _connect():
    """打开一个独立短连接并确保表存在。目录不存在时先建目录。"""
    Path(SESSIONS_DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(SESSIONS_DB_PATH)
    conn.execute(_CREATE_TABLE)
    return conn


def load_history(session_id: str) -> list[dict]:
    """按 session_id 读出整段聊天历史（OpenAI messages 格式）；没有则返回空列表。

    何时被调：POST /api/chat 带了 session_id 但没传 history——
    服务端自己把上一轮接上，调用方不用每次携带全部历史。
    """
    with _connect() as conn:  # with 自动 commit/close，异常时回滚
        row = conn.execute(
            "SELECT history FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
    return json.loads(row[0]) if row else []


def save_history(session_id: str, history: list[dict]) -> None:
    """把整段聊天历史写回（同一 session_id 覆盖旧值，取最新完整版）。

    何时被调：一次回答流式输出完成后，把「之前的历史 + 本轮问答」整体存档。
    注意这里不做内容清洗（引用来源行等噪音在 api.py 存档前处理）——
    本文件只管存取，不管内容对不对，职责单一。
    """
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO sessions (session_id, history, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE
            SET history = excluded.history, updated_at = excluded.updated_at
            """,
            (session_id, json.dumps(history, ensure_ascii=False), time.time()),
        )
