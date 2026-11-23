#!/usr/bin/env python3
"""
MCP Server 冒烟测试：不需要 Claude Desktop，直接用 MCP 客户端连本机 stdio 服务。

用法：
  python scripts/test_mcp.py

通过标准：列出 6 个工具 + search_recipes 真实调用返回菜谱数据。
依赖：pip install -r requirements-mcp.txt（已含 mcp 客户端）
"""
import asyncio
import json
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)


async def main():
    try:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
    except ImportError:
        print("❌ 缺少 mcp 包，请先执行：pip install -r requirements-mcp.txt")
        return 1

    server = StdioServerParameters(
        command=sys.executable,
        args=[os.path.join(BASE, "mcp_server.py")],
        cwd=BASE,
    )

    print("连接 MCP Server（stdio）…")
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            print("✅ 握手成功\n")

            tools = await session.list_tools()
            names = [t.name for t in tools.tools]
            print(f"工具列表（{len(names)} 个）:")
            for n in names:
                print(f"  - {n}")
            expected = {"search_recipes", "get_recipe_detail",
                        "generate_shopping_list", "save_memory",
                        "forget_memory", "search_recipes_by_description"}
            missing = expected - set(names)
            if missing:
                print(f"❌ 缺少工具: {missing}")
                return 1

            print("\n调用 search_recipes(ingredients=['鸡蛋'])…")
            result = await session.call_tool(
                "search_recipes", {"ingredients": ["鸡蛋"]}
            )
            if result.isError:
                print(f"❌ 工具调用报错: {result.content}")
                return 1
            payload = json.loads(result.content[0].text)
            total = payload.get("total", 0)
            first = payload["recipes"][0]["name"] if payload.get("recipes") else "-"
            print(f"✅ 返回 {total} 道菜，首选: {first}")

            print("\n调用 get_recipe_detail(name='宫保鸡丁')…")
            result = await session.call_tool("get_recipe_detail", {"name": "宫保鸡丁"})
            payload = json.loads(result.content[0].text)
            print(f"✅ {payload['name']}，{len(payload.get('steps', []))} 步做法")

    print("\n🎉 MCP Server 全部通过——可以去配置 Claude Desktop 了")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
