"""
混合检索（Hybrid Search）：BM25 稀疏检索 + 向量稠密检索 + RRF 倒排融合重排。

启用条件（.env）：
  EMBEDDING_MODEL=text-embedding-3-small   # 必填，填了才启用向量通道
  EMBEDDING_BASE_URL=...                    # 选填，默认复用 LLM_BASE_URL
  EMBEDDING_API_KEY=...                     # 选填，默认复用 LLM_API_KEY

未配置向量模型或调用失败时，hybrid_search 自动降级为纯 BM25 检索，主流程零中断。
存储：data/embeddings.db（data/*.db 已 gitignore），菜名 → JSON 向量。
相似度：纯 Python 余弦（120 道量级无性能问题，零额外依赖）。
"""
import json
import math
import os
import re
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


# ============================================================
# 稀疏检索（BM25） + RRF 混合重排
# ============================================================

_ZH_STOPWORDS = frozenset(
    "的了和与或有在是我你能做什什么菜想吃点半个一种这些那剩边角料凑个"
)
_CJK_SPAN_RE = re.compile(r"[\u4e00-\u9fff]+")
_ASCII_WORD_RE = re.compile(r"[a-zA-Z0-9]+")


def _tokenize(text):
    """
    轻量中英文分词（零外部依赖）：
      - 英文/数字按词切分并小写
      - 中文抽取去停用词后的单字 + 相邻 2-gram（兼顾词组精确度与单字召回）
    """
    text = text or ""
    tokens = [w.lower() for w in _ASCII_WORD_RE.findall(text)]
    for span in _CJK_SPAN_RE.findall(text):
        chars = [ch for ch in span if ch not in _ZH_STOPWORDS]
        tokens.extend(chars)
        for i in range(len(span) - 1):
            bg = span[i:i + 2]
            if not (bg[0] in _ZH_STOPWORDS and bg[1] in _ZH_STOPWORDS):
                tokens.append(bg)
    return tokens


def _recipe_sparse_tokens(recipe):
    """构造用于 BM25 的字段加权词袋：菜名×3、主料×2、其余字段×1"""
    name_toks = _tokenize(recipe.get("name", "")) * 3
    main_toks = _tokenize(" ".join(i["name"] for i in recipe.get("main_ingredients", []))) * 2
    other_parts = [
        recipe.get("category", ""),
        " ".join(recipe.get("taste", [])),
        " ".join(i["name"] for i in recipe.get("seasonings", [])),
        " ".join(recipe.get("tags", [])),
        " ".join(recipe.get("steps", [])[:3]),
    ]
    return name_toks + main_toks + _tokenize(" ".join(other_parts))


def bm25_search(query, recipes, top_k=20, k1=1.5, b=0.75):
    """
    Okapi BM25 稀疏检索，返回 [{"name", "score"}, ...]（仅保留 score > 0 的命中项）。
    """
    q_tokens = _tokenize(query)
    if not q_tokens or not recipes:
        return []

    docs = [_recipe_sparse_tokens(r) for r in recipes]
    n_docs = len(docs)
    avgdl = sum(len(d) for d in docs) / n_docs if n_docs else 1.0

    # 文档频次统计
    df = {}
    tfs = []
    for doc in docs:
        tf = {}
        for tok in doc:
            tf[tok] = tf.get(tok, 0) + 1
        tfs.append(tf)
        for tok in tf:
            df[tok] = df.get(tok, 0) + 1

    # 去重 query tokens 以避免长句重复放大单字权重
    unique_q = list(dict.fromkeys(q_tokens))
    scored = []
    for recipe, doc, tf in zip(recipes, docs, tfs):
        dl = len(doc) or 1
        score = 0.0
        for tok in unique_q:
            f = tf.get(tok, 0)
            if f == 0:
                continue
            n_q = df.get(tok, 0)
            idf = math.log((n_docs - n_q + 0.5) / (n_q + 0.5) + 1.0)
            denom = f + k1 * (1.0 - b + b * dl / avgdl)
            score += idf * (f * (k1 + 1.0)) / denom
        if score > 0:
            scored.append((recipe["name"], score))

    scored.sort(key=lambda x: -x[1])
    return [{"name": n, "score": round(s, 4)} for n, s in scored[:top_k]]


def rrf_fuse(ranked_lists, k=60, weights=None):
    """
    Reciprocal Rank Fusion (RRF) 多路召回融合重排：
      score(d) = sum_i weight_i / (k + rank_i(d))  （rank 从 1 开始）
    ranked_lists: 多个有序菜名列表
    返回按融合分降序排列的 [{"name", "score"}, ...]
    """
    if not ranked_lists:
        return []
    weights = weights or [1.0] * len(ranked_lists)
    scores = {}
    for w, names in zip(weights, ranked_lists):
        for rank, name in enumerate(names, start=1):
            scores[name] = scores.get(name, 0.0) + w / (k + rank)
    ordered = sorted(scores.items(), key=lambda x: -x[1])
    return [{"name": n, "score": round(s, 6)} for n, s in ordered]


def hybrid_search(query, top_k=10, category=None, difficulty=None, rrf_k=60):
    """
    混合检索 + RRF 重排：
      1) 按 category / difficulty 硬过滤候选集
      2) 稀疏通道：BM25 关键词与食材匹配
      3) 稠密通道：向量余弦语义检索（启用 EMBEDDING_MODEL 时）
      4) RRF 融合两路排名；若向量通道未启用或异常，自动降级为 BM25
    返回 {"results": [{name, score, bm25_rank?, vector_rank?, vector_score?}], "mode": str}
    """
    from core import load_recipes

    recipes, _ = load_recipes()
    candidates = [
        r for r in recipes
        if (not category or r["category"] == category)
        and (not difficulty or r["difficulty"] == difficulty)
    ]
    if not candidates:
        return {"results": [], "mode": "empty"}

    allowed = {r["name"] for r in candidates}
    recall_k = max(top_k * 3, 30)

    bm25_hits = bm25_search(query, candidates, top_k=recall_k)
    bm25_ranks = {h["name"]: idx + 1 for idx, h in enumerate(bm25_hits)}

    vec_hits = []
    vec_error = None
    if is_enabled():
        try:
            raw_vec = semantic_search(query, top_k=len(recipes))
            vec_hits = [h for h in raw_vec if h["name"] in allowed][:recall_k]
        except Exception as e:
            vec_error = str(e)

    vec_ranks = {h["name"]: idx + 1 for idx, h in enumerate(vec_hits)}
    vec_scores = {h["name"]: h["score"] for h in vec_hits}

    if vec_hits and bm25_hits:
        fused = rrf_fuse(
            [[h["name"] for h in bm25_hits], [h["name"] for h in vec_hits]],
            k=rrf_k,
        )
        mode = "hybrid"
    elif vec_hits:
        fused = rrf_fuse([[h["name"] for h in vec_hits]], k=rrf_k)
        mode = "hybrid_vector_only"
    else:
        fused = rrf_fuse([[h["name"] for h in bm25_hits]], k=rrf_k)
        mode = "bm25_fallback" if (not is_enabled() or vec_error) else "bm25_only"

    results = []
    for item in fused[:top_k]:
        name = item["name"]
        row = {"name": name, "score": item["score"]}
        if name in bm25_ranks:
            row["bm25_rank"] = bm25_ranks[name]
        if name in vec_ranks:
            row["vector_rank"] = vec_ranks[name]
            row["vector_score"] = vec_scores[name]
        results.append(row)

    out = {"results": results, "mode": mode}
    if vec_error:
        out["warning"] = f"向量通道已降级为 BM25：{vec_error}"
    return out
