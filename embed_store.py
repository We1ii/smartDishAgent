"""
语义检索（RAG）：菜谱 embedding 的构建、存储与相似度搜索。

启用条件（.env）：
  EMBEDDING_MODEL=text-embedding-3-small   # 必填，填了才启用
  EMBEDDING_BASE_URL=...                    # 选填，默认复用 LLM_BASE_URL
  EMBEDDING_API_KEY=...                     # 选填，默认复用 LLM_API_KEY

未启用时 is_enabled()=False——Agent 的语义工具会返回配置提示，
关键词检索（search_recipes）完全不受影响。

存储：data/embeddings.db（data/*.db 已 gitignore），菜名 → JSON 向量。
相似度：纯 Python 余弦（120 道量级无性能问题，零额外依赖）。
"""
import json
import math
import os
import sqlite3

# 加载 .env（与 agent.py 一致）——test_embedding/build_embeddings 等独立脚本依赖这里
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
except ImportError:
    pass

DB_PATH = os.environ.get("EMBED_DB_PATH") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "data", "embeddings.db"
)
_BATCH_SIZE = 64  # 单次 API 批量上限（部分提供商限制 100，留余量）

_SCHEMA = """
CREATE TABLE IF NOT EXISTS recipe_embeddings (
    name  TEXT PRIMARY KEY,
    vector TEXT NOT NULL,
    built_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


def is_enabled():
    """是否配置了 embedding 模型"""
    return bool(os.getenv("EMBEDDING_MODEL"))


def _connect():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.executescript(_SCHEMA)
    return conn


def embed_texts(texts):
    """调 embedding API，返回向量列表。未配置或失败时抛异常（由调用方转成用户提示）"""
    if not is_enabled():
        raise RuntimeError("EMBEDDING_MODEL 未配置")
    from openai import OpenAI  # 懒加载：未启用时不 import
    client = OpenAI(
        api_key=(os.getenv("EMBEDDING_API_KEY")
                 or os.getenv("LLM_API_KEY")
                 or os.getenv("OPENAI_API_KEY")),
        base_url=os.getenv("EMBEDDING_BASE_URL") or os.getenv("LLM_BASE_URL") or None,
    )
    model = os.getenv("EMBEDDING_MODEL")
    vectors = []
    for i in range(0, len(texts), _BATCH_SIZE):
        resp = client.embeddings.create(model=model, input=texts[i:i + _BATCH_SIZE])
        vectors.extend(d.embedding for d in resp.data)
    return vectors


def recipe_text(recipe):
    """把菜谱压成一段适合 embedding 的文本：名称+分类+口味+食材+标签+前3步"""
    parts = [
        recipe["name"], recipe["category"], " ".join(recipe.get("taste", [])),
    ]
    parts += [i["name"] for i in recipe.get("main_ingredients", [])]
    parts += [i["name"] for i in recipe.get("seasonings", [])]
    parts += recipe.get("tags", [])
    parts += recipe.get("steps", [])[:3]
    return " ".join(p for p in parts if p)


def ensure_embeddings():
    """补齐缺失的菜谱 embedding，返回 (总菜谱数, 本次新增数)。失败抛异常。"""
    from core import load_recipes
    recipes, _ = load_recipes()
    with _connect() as conn:
        have = {r["name"] for r in conn.execute("SELECT name FROM recipe_embeddings")}
    missing = [r for r in recipes if r["name"] not in have]
    if not missing:
        return len(recipes), 0
    vectors = embed_texts([recipe_text(r) for r in missing])
    with _connect() as conn:
        for r, vec in zip(missing, vectors):
            conn.execute(
                "INSERT OR REPLACE INTO recipe_embeddings (name, vector) VALUES (?, ?)",
                (r["name"], json.dumps(vec, ensure_ascii=False)),
            )
    return len(recipes), len(missing)


def clear_embeddings():
    with _connect() as conn:
        conn.execute("DELETE FROM recipe_embeddings")


def stats():
    with _connect() as conn:
        n = conn.execute("SELECT COUNT(*) AS n FROM recipe_embeddings").fetchone()["n"]
    return {"enabled": is_enabled(), "embedded": n, "model": os.getenv("EMBEDDING_MODEL")}


def _cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def semantic_search(query, top_k=10):
    """
    语义检索：query 向量 vs 全库菜谱向量的余弦相似度。
    返回 [{"name", "score"}, ...] 按相似度降序。未建库先自动构建。
    """
    ensure_embeddings()
    qv = embed_texts([query])[0]
    with _connect() as conn:
        rows = conn.execute("SELECT name, vector FROM recipe_embeddings").fetchall()
    scored = [(r["name"], _cosine(qv, json.loads(r["vector"]))) for r in rows]
    scored.sort(key=lambda x: -x[1])
    return [{"name": n, "score": round(s, 4)} for n, s in scored[:top_k]]
