#!/usr/bin/env python3
"""
菜谱 embedding 构建工具。

用法：
  python scripts/build_embeddings.py           # 增量补齐缺失的 embedding
  python scripts/build_embeddings.py --rebuild # 清空重建（换模型后用）
  python scripts/build_embeddings.py --status  # 查看状态
  python scripts/build_embeddings.py --query "半个洋葱和一点肉末"   # 试一次语义检索

前提：.env 配置 EMBEDDING_MODEL（可选 EMBEDDING_BASE_URL / EMBEDDING_API_KEY）。
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import embed_store  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="菜谱 embedding 构建工具")
    parser.add_argument("--rebuild", action="store_true", help="清空重建")
    parser.add_argument("--status", action="store_true", help="查看状态")
    parser.add_argument("--query", default="", help="试一次语义检索")
    args = parser.parse_args()

    if not embed_store.is_enabled():
        print("❌ 未配置 EMBEDDING_MODEL。在 .env 中加入：")
        print("   EMBEDDING_MODEL=text-embedding-3-small")
        print("   # 可选：EMBEDDING_BASE_URL / EMBEDDING_API_KEY（默认复用 LLM 配置）")
        return 1

    if args.status:
        s = embed_store.stats()
        print(f"启用: {s['enabled']} | 模型: {s['model']} | 已向量化: {s['embedded']} 道")
        return 0

    if args.rebuild:
        embed_store.clear_embeddings()
        print("已清空，开始重建…")

    try:
        total, added = embed_store.ensure_embeddings()
    except Exception as e:
        print(f"❌ 构建失败: {e}")
        return 1

    print(f"完成：共 {total} 道菜谱，本次新增 {added} 条向量（重复执行自动跳过已有）")

    if args.query:
        hits = embed_store.semantic_search(args.query, top_k=5)
        print(f"\n纯向量检索「{args.query}」Top5：")
        for h in hits:
            print(f"  {h['score']:.4f}  {h['name']}")

        hyb = embed_store.hybrid_search(args.query, top_k=5)
        print(f"\n混合检索+RRF「{args.query}」({hyb['mode']}) Top5：")
        for h in hyb["results"]:
            print(
                f"  rrf={h['score']:.5f}  bm25_rank={h.get('bm25_rank', '-')}"
                f"  vec_rank={h.get('vector_rank', '-')}  {h['name']}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
