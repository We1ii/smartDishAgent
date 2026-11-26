#!/usr/bin/env python3
"""
MCP Server：把菜谱 Agent 的工具暴露为标准 Model Context Protocol 服务。
任何支持 MCP 的客户端（Claude Desktop、其他 Agent 框架）都能挂载这套工具——
一次实现，处处复用。

启动：
  python mcp_server.py            # stdio 传输（Claude Desktop 用这个）
  python mcp_server.py --http     # Streamable HTTP，默认 8000 端口

依赖：pip install mcp
（本服务只暴露确定性工具，不调 LLM，因此不需要 API Key）

Claude Desktop 配置示例（claude_desktop_config.json）：
  {
    "mcpServers": {
      "smart-dish": {
        "command": "python",
        "args": ["D:/code/personalCode/smartDishAgent/mcp_server.py"]
      }
    }
  }
"""
import argparse
import os
import sys
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mcp.server.fastmcp import FastMCP

from agent import execute_tool, TOOL_ARGS

mcp = FastMCP(
    "smart-dish-agent",
    instructions=(
        "智能菜谱 Agent 工具集：按食材/口味/分类搜索菜谱（120道）、查做法步骤、"
        "生成购物清单、管理跨会话的用户长期记忆。菜名必须来自搜索结果。"
    ),
)


def _run(tool_name: str, **kwargs):
    """
    用与 Agent 内部完全相同的 Pydantic 模型校验入参，再执行。
    None 参数剔除后走模型默认值（与 Agent 的 function calling 路径一致）。
    """
    clean = {k: v for k, v in kwargs.items() if v is not None}
    args = TOOL_ARGS[tool_name].model_validate(clean).model_dump()
    return execute_tool(tool_name, args)


@mcp.tool()
def search_recipes(
    ingredients: Optional[list[str]] = None,
    tastes: Optional[list[str]] = None,
    category: Optional[str] = None,
    difficulty: Optional[str] = None,
    max_results: Optional[int] = None,
) -> dict:
    """按食材、口味、分类、难度搜索菜谱，返回匹配菜谱的简要列表。
    用户给出食材或口味偏好时调用。食材如 ["鸡蛋", "番茄"]，口味如 ["麻辣"]。"""
    return _run(
        "search_recipes",
        ingredients=ingredients, tastes=tastes, category=category,
        difficulty=difficulty, max_results=max_results,
    )


@mcp.tool()
def get_recipe_detail(name: str) -> dict:
    """按菜名获取某道菜的完整信息：主料、调料、用量、份量、做法步骤。"""
    return _run("get_recipe_detail", name=name)


@mcp.tool()
def generate_shopping_list(
    recipe_names: list[str],
    owned_ingredients: Optional[list[str]] = None,
) -> dict:
    """根据选中的菜谱和已有的食材，生成需要购买的清单（按食材分类分组，自动合并用量）。"""
    return _run(
        "generate_shopping_list",
        recipe_names=recipe_names, owned_ingredients=owned_ingredients,
    )


@mcp.tool()
def save_memory(fact: str) -> dict:
    """当用户陈述个人偏好、忌口或限制条件（如"不吃香菜"）时调用，跨会话长期记住。"""
    return _run("save_memory", fact=fact)


@mcp.tool()
def forget_memory(fact: str) -> dict:
    """删除一条已记住的用户偏好。危险/不可逆操作——调用前应先向用户确认。"""
    return _run("forget_memory", fact=fact)


@mcp.tool()
def search_recipes_by_description(
    description: str,
    category: Optional[str] = None,
    difficulty: Optional[str] = None,
    top_k: Optional[int] = None,
) -> dict:
    """当食材是模糊描述（边角料、半个洋葱、剩的肉末）或关键词搜索无结果时，
    使用混合检索（BM25 + 语义向量 + RRF 融合重排）返回最相近的菜谱。"""
    return _run(
        "search_recipes_by_description",
        description=description, category=category,
        difficulty=difficulty, top_k=top_k,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="菜谱 Agent MCP Server")
    parser.add_argument("--http", action="store_true",
                        help="使用 Streamable HTTP 传输（默认 stdio）")
    parser.add_argument("--port", type=int, default=8000, help="HTTP 端口，默认 8000")
    cli_args = parser.parse_args()

    if cli_args.http:
        mcp.settings.port = cli_args.port
        mcp.run(transport="streamable-http")
    else:
        mcp.run()  # stdio
