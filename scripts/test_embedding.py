#!/usr/bin/env python3
"""
Embedding 接口探测：验证 .env 里的 EMBEDDING_* 配置能否真正调通。

用法：
  1. 先在 .env 配置（示例见脚本输出）
  2. python scripts/test_embedding.py

通过标准：打印向量维度，说明接口可用。
"""
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

import embed_store  # noqa: E402


def main():
    if not embed_store.is_enabled():
        print("❌ 未配置 EMBEDDING_MODEL。在 .env 中加入以下三行后重试：\n")
        print("  # 方案一：如果你的 LLM 服务商也有 embeddings 接口")
        print("  EMBEDDING_MODEL=他们的embedding模型名")
        print("  EMBEDDING_BASE_URL=（默认复用 LLM_BASE_URL）")
        print("  EMBEDDING_API_KEY=（默认复用 LLM_API_KEY）")
        print()
        print("  # 方案二：SiliconFlow 免费额度（有 BAAI/bge-m3 中文向量模型）")
        print("  EMBEDDING_MODEL=BAAI/bge-m3")
        print("  EMBEDDING_BASE_URL=https://api.siliconflow.cn/v1")
        print("  EMBEDDING_API_KEY=你的SiliconFlow密钥")
        print()
        print("  # 方案三：阿里 DashScope 兼容模式")
        print("  EMBEDDING_MODEL=text-embedding-v3")
        print("  EMBEDDING_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1")
        print("  EMBEDDING_API_KEY=你的DashScope密钥")
        return 1

    model = os.getenv("EMBEDDING_MODEL")
    base = os.getenv("EMBEDDING_BASE_URL") or os.getenv("LLM_BASE_URL") or "(OpenAI官方)"
    print(f"配置: model={model}")
    print(f"      base_url={base}")
    print(f"      api_key={'已设置(' + (os.getenv('EMBEDDING_API_KEY') or os.getenv('LLM_API_KEY') or '')[:6] + '…)' if (os.getenv('EMBEDDING_API_KEY') or os.getenv('LLM_API_KEY')) else '❌ 未设置'}")

    print("\n调用 embeddings 接口…")
    try:
        vectors = embed_store.embed_texts(["番茄炒蛋是一道家常菜"])
    except Exception as e:
        print(f"❌ 调用失败: {type(e).__name__}: {str(e)[:300]}")
        print("\n排查建议：")
        print("  1. EMBEDDING_BASE_URL 是否指向支持 /embeddings 的服务？")
        print("     很多 LLM 网关只有 chat/completions，没有 embeddings——换一家或查服务商文档")
        print("  2. EMBEDDING_MODEL 名称是否正确？")
        print("  3. EMBEDDING_API_KEY 是否有效？")
        return 1

    dim = len(vectors[0])
    print(f"✅ 可用！向量维度 = {dim}")
    print(f"   前5维: {[round(x, 4) for x in vectors[0][:5]]}")
    print("\n下一步：python scripts/build_embeddings.py --query '半个洋葱一点肉末'")
    return 0


if __name__ == "__main__":
    sys.exit(main())
