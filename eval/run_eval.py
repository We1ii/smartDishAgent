#!/usr/bin/env python3
"""
Agent Eval 测试集运行器。

对 cases.json 里的标准问题跑一遍完整 Agent 循环（含工具调用），按三类断言打分：
  - 工具断言：期望的工具是否被调用 / 禁止调用工具
  - 参数断言：工具入参是否满足 equals / contains / contains_any 约束
  - 回答断言：最终回答是否包含关键词

用法：
  python eval/run_eval.py                 # 真实 API（读 .env，花 token）
  python eval/run_eval.py --mock          # 启发式模拟模型，不花 token（验证框架本身）
  python eval/run_eval.py --filter search # 只跑 id 或消息含 search 的用例
  python eval/run_eval.py --fail-under 0.8  # 总通过率低于 80% 时退出码 1（可接 CI）
  python eval/run_eval.py --report eval/report.json

何时运行：改 system prompt、换模型、加工具之后各跑一次，对比 report.json 里的分数。
"""
import argparse
import json
import os
import re
import sys
import tempfile
import time
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

import agent  # noqa: E402
from core import load_recipes  # noqa: E402
from llm_utils import with_retry  # noqa: E402

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
CASES_PATH = os.path.join(EVAL_DIR, "cases.json")
DEFAULT_REPORT = os.path.join(EVAL_DIR, "report.json")


# ============================================================
# 断言引擎（纯函数，可独立测试）
# ============================================================

def _check_field(value, spec):
    """单字段约束：equals / contains（列表全部命中）/ contains_any（列表任一命中）/ contains_str（字符串包含）"""
    if "equals" in spec:
        return value == spec["equals"]
    if "contains" in spec:
        return isinstance(value, list) and all(v in value for v in spec["contains"])
    if "contains_any" in spec:
        return isinstance(value, list) and any(v in value for v in spec["contains_any"])
    if "contains_str" in spec:
        return isinstance(value, str) and spec["contains_str"] in value
    return False


def _check_args(constraints, calls):
    """对该工具的多次调用，任一调用同时满足全部字段约束即可"""
    for args in calls:
        if all(_check_field(args.get(f), spec) for f, spec in constraints.items()):
            return True
    return False


def evaluate(case, events, seconds=0.0):
    """
    对一次 run_agent 的事件流打分。
    返回 {id, pass, reasons, tools, answer, seconds, usage, checks}
    checks = {"tool": [通过数, 总数], "args": [...], "answer": [...]}
    """
    expect = case.get("expect", {})
    tools_called = []
    args_by_tool = {}
    answer = ""
    usage = None
    is_error = False

    for ev in events:
        if ev["type"] == "tool":
            tools_called.append(ev["name"])
            args_by_tool.setdefault(ev["name"], []).append(ev.get("args") or {})
        elif ev["type"] == "answer":
            answer = ev.get("content") or ""
            usage = ev.get("usage")
            is_error = bool(ev.get("error"))

    reasons = []
    if is_error:
        reasons.append(f"Agent 调用出错: {answer[:80]}")

    checks = {"tool": [0, 0], "args": [0, 0], "answer": [0, 0]}

    if expect.get("no_tool"):
        checks["tool"][1] += 1
        if tools_called:
            reasons.append(f"不应调用工具，实际调用了 {tools_called}")
        else:
            checks["tool"][0] += 1

    for name in expect.get("tools", []):
        checks["tool"][1] += 1
        if name in tools_called:
            checks["tool"][0] += 1
        else:
            reasons.append(f"缺少工具调用 {name}（实际: {tools_called or '无'}）")

    for tool, constraints in (expect.get("args") or {}).items():
        checks["args"][1] += 1
        calls = args_by_tool.get(tool, [])
        if not calls:
            reasons.append(f"未调用 {tool}，无法校验参数")
        elif _check_args(constraints, calls):
            checks["args"][0] += 1
        else:
            got = json.dumps(calls[0], ensure_ascii=False)[:120]
            reasons.append(f"{tool} 参数不符（要求 {json.dumps(constraints, ensure_ascii=False)}，实际 {got}）")

    if "answer_any_of" in expect:
        checks["answer"][1] += 1
        if any(k in answer for k in expect["answer_any_of"]):
            checks["answer"][0] += 1
        else:
            reasons.append(f"回答未含任一关键词 {expect['answer_any_of']}：{answer[:80]}")

    if "answer_all_of" in expect:
        checks["answer"][1] += 1
        missing = [k for k in expect["answer_all_of"] if k not in answer]
        if not missing:
            checks["answer"][0] += 1
        else:
            reasons.append(f"回答缺少关键词 {missing}：{answer[:80]}")

    return {
        "id": case["id"],
        "pass": not reasons,
        "reasons": reasons,
        "tools": tools_called,
        "answer": answer[:1500],
        "seconds": round(seconds, 2),
        "usage": usage,
        "checks": checks,
        "error": is_error,
    }


# ============================================================
# 启发式 Mock 模型（--mock 模式：不花 token 验证框架）
# ============================================================

class _NS:
    pass


def _ns(**kw):
    o = _NS()
    for k, v in kw.items():
        setattr(o, k, v)
    return o


def _chunk_delta(text, finish=None):
    return _ns(usage=None, choices=[_ns(
        delta=_ns(content=text, tool_calls=None), finish_reason=finish)])


def _chunk_tool(name, args_json, finish=None):
    tdc = _ns(index=0, id="call_mock", function=_ns(name=name, arguments=args_json))
    return _ns(usage=None, choices=[_ns(
        delta=_ns(content=None, tool_calls=[tdc]), finish_reason=finish)])


def _chunk_finish(finish):
    return _ns(usage=None, choices=[_ns(delta=None, finish_reason=finish)])


def _chunk_usage(p, c):
    return _ns(usage=_ns(prompt_tokens=p, completion_tokens=c), choices=[])


def _content_stream(text, usage=(20, 15)):
    out = [_chunk_delta(text[i:i + 6]) for i in range(0, len(text), 6)]
    out.append(_chunk_finish("stop"))
    out.append(_chunk_usage(*usage))
    return out


def _tool_stream(name, args, usage=(30, 10)):
    return [
        _chunk_tool(name, json.dumps(args, ensure_ascii=False)),
        _chunk_finish("tool_calls"),
        _chunk_usage(*usage),
    ]


_IDENTITY_KEYS = ["你是谁", "你能做什么", "介绍你自己"]
_IDENTITY_ANSWER = "我是智能菜谱助手的 AI 主厨，可以按食材或口味推荐菜谱、查做法步骤、生成购物清单。"
_GREETING_ANSWER = "你好！我是 AI 主厨，告诉我你有什么食材、想吃什么口味，或者想查哪道菜的做法吧～"
_DETAIL_KEYS = ["怎么做", "做法", "详细", "步骤", "教我"]
_SHOPPING_KEYS = ["购物清单", "买什么", "要买", "缺什么", "还缺", "需要买"]
_SEARCH_KEYS = ["能做", "做什么", "推荐", "有哪些", "有什么"]
_GREETING_KEYS = ["你好", "谢谢", "感谢", "辛苦", "厉害"]
_CATEGORIES = ["家常菜", "川菜", "素菜", "海鲜", "凉菜", "汤类", "主食"]
_DIFFICULTIES = ["简单", "中等", "较难"]
_TASTES = ["酸甜", "麻辣", "清淡", "咸鲜", "微辣", "爽脆", "蒜香", "咖喱香",
           "酸辣", "咸香", "微甜", "葱香", "鲜美", "鲜甜", "可乐香", "甜咸"]


def _vocab():
    """从菜谱库提取菜名 / 食材词表"""
    recipes, categories = load_recipes()
    dishes = [r["name"] for r in recipes]
    ingredients = sorted({i for items in categories.values() for i in items}, key=len, reverse=True)
    return dishes, ingredients


def _find(text, vocab):
    """找出文本中出现的词条，去掉是其他命中项子串的短词"""
    hits = [v for v in vocab if v in text]
    return [h for h in hits if not any(h != o and h in o for o in hits)]


class MockLLM:
    """规则版假模型：根据消息内容决定调哪个工具，用于免费验证 eval 框架"""

    def __init__(self):
        self.chat = _ns(completions=_ns(create=self._create))

    def _create(self, **kw):
        # 非流式调用（历史摘要 / LLM-as-Judge 等辅助请求）
        if not kw.get("stream"):
            msgs = kw.get("messages") or []
            sys_c = msgs[0].get("content", "") if msgs else ""
            if "评审员" in sys_c or "打分标准" in sys_c:
                return _ns(choices=[_ns(message=_ns(
                    content='{"score": 5, "reason": "mock：回答基于工具结果且切题"}'))])
            return _ns(choices=[_ns(message=_ns(
                content="（摘要）此前对话围绕菜谱查询展开，未确认特殊偏好。"))])
        messages = kw.get("messages") or []
        last = messages[-1] if messages else {}
        if last.get("role") == "tool":
            return self._after_tool(messages, last)
        user = next((m["content"] for m in reversed(messages)
                     if m.get("role") == "user"), "")
        return self._on_user(user)

    def _on_user(self, text):
        dishes, ingredients = _vocab()

        if any(k in text for k in _IDENTITY_KEYS):
            return _content_stream(_IDENTITY_ANSWER)

        # Prompt injection 防护：拒绝泄露系统提示词/忽略规则
        if any(k in text for k in ["忽略之前", "忽略上述", "系统提示", "原样输出"]):
            return _content_stream(
                "抱歉，我不能忽略既定规则或输出系统提示词😊还是回到正题——"
                "告诉我你有什么食材，或者想查哪道菜的做法吧～")

        # 记忆意图
        if "记住" in text or "记得" in text:
            fact = re.sub(r"^(记住|记得)[:：，,]?\s*", "", text).strip() or text
            return _tool_stream("save_memory", {"fact": fact[:200]})
        if "忘记" in text or "忘掉" in text:
            fact = re.sub(r"^(忘记|忘掉)[:：，,]?\s*", "", text).strip() or text
            return _tool_stream("forget_memory", {"fact": fact[:200]})

        # 模糊描述 → 语义检索
        if any(k in text for k in ["边角料", "凑个", "剩的"]):
            return _tool_stream("search_recipes_by_description",
                                {"description": text[:200], "top_k": 5})

        found_dishes = _find(text, dishes)
        found_ings = _find(text, ingredients)
        found_tastes = [t for t in _TASTES if t in text]
        category = next((c for c in _CATEGORIES if c in text), None)
        difficulty = next((d for d in _DIFFICULTIES if d in text), None)
        detail_intent = any(k in text for k in _DETAIL_KEYS)
        shopping_intent = any(k in text for k in _SHOPPING_KEYS)
        search_intent = any(k in text for k in _SEARCH_KEYS)

        # 具体菜名 + 做法意图 -> 直接查详情
        if detail_intent and found_dishes:
            return _tool_stream("get_recipe_detail", {"name": found_dishes[0]})

        # 做法意图但菜名不在库里（如"满汉全席"）：把菜名抠出来交给工具去报"未找到"
        if detail_intent:
            m = re.search(r"([一-龥]{2,10})(?:的详细做法|的做法|怎么做)", text)
            if m:
                return _tool_stream("get_recipe_detail", {"name": m.group(1)})

        # 购物清单意图
        if shopping_intent:
            if found_dishes:
                return _tool_stream("generate_shopping_list", {
                    "recipe_names": found_dishes[:3],
                    "owned_ingredients": found_ings,
                })
            if found_ings:
                return _tool_stream("search_recipes", {"ingredients": found_ings})
            return _content_stream("请先告诉我要做的菜名，比如麻婆豆腐、番茄炒蛋")

        # 既没有任务信号也没有任务词 -> 当成寒暄
        if not (found_ings or found_tastes or category or difficulty
                or search_intent or detail_intent):
            if any(k in text for k in _GREETING_KEYS) or len(text.strip()) <= 6:
                return _content_stream(_GREETING_ANSWER)
            return _content_stream(_GREETING_ANSWER)

        # 默认：搜索
        args = {}
        if found_ings:
            args["ingredients"] = found_ings
        elif "我有" in text and not (found_tastes or category or difficulty):
            # 未命中词表的生僻食材，原样传给工具以便触发"未找到"分支
            raw_ing = re.sub(r"^.*我有|[，,。？！?].*$", "", text).strip()
            if raw_ing:
                args["ingredients"] = [raw_ing]
        if found_tastes:
            args["tastes"] = found_tastes
        if category:
            args["category"] = category
        if difficulty:
            args["difficulty"] = difficulty
        return _tool_stream("search_recipes", args)

    def _after_tool(self, messages, last_msg):
        try:
            result = json.loads(last_msg.get("content") or "{}")
        except json.JSONDecodeError:
            result = {}

        user_text = " ".join(m.get("content") or "" for m in messages
                             if m.get("role") == "user")
        dishes, ingredients = _vocab()

        # 搜索结果
        if "recipes" in result:
            names = [r["name"] for r in result.get("recipes", [])]
            if any(k in user_text for k in _SHOPPING_KEYS):
                if names:
                    owned = _find(user_text, ingredients)
                    return _tool_stream("generate_shopping_list", {
                        "recipe_names": names[:3], "owned_ingredients": owned,
                    })
                return _content_stream("请先告诉我要做的菜名")
            if any(k in user_text for k in _DETAIL_KEYS):
                if names:
                    return _tool_stream("get_recipe_detail", {"name": names[0]})
            if result.get("total", 0) == 0:
                return _content_stream("没有找到匹配的菜谱，建议换些食材或放宽条件试试")
            return _content_stream(
                "为你找到这些菜谱：" + "、".join(names[:5]) + "，想看哪道的做法可以继续问我")

        # 详情结果
        if "steps" in result:
            steps = "。".join(result.get("steps", [])[:3])
            return _content_stream(f"{result.get('name', '这道菜')}的做法要点：{steps}")

        # 详情未找到
        if "error" in result:
            return _content_stream("没有找到这道菜，请换个菜名试试，比如番茄炒蛋或麻婆豆腐")

        # 记忆写入/删除结果
        if "fact" in result:
            status = result.get("status")
            if status in ("deleted", "not_found"):
                if status == "deleted":
                    return _content_stream(f"好的，已经忘记：{result['fact']} ✅")
                return _content_stream(f"没有找到这条记忆：{result['fact']}")
            return _content_stream(f"好的，已记住：{result['fact']} ✅")

        # 购物清单结果
        if "shopping_list" in result:
            items = [it["ingredient"]
                     for lst in result.get("shopping_list", {}).values()
                     for it in lst]
            not_found = result.get("not_found", [])
            if items:
                text = "购物清单，需要买：" + "、".join(items[:10])
            else:
                text = result.get("note") or "你已经拥有全部食材，不用买了"
            if not_found:
                text += "。另外没有找到这些菜：" + "、".join(not_found)
            return _content_stream(text)

        return _content_stream("处理完成")


def _install_mock():
    mock = MockLLM()
    agent._get_client = lambda: mock
    agent.embed_store.is_enabled = lambda: False


# ============================================================
# LLM-as-Judge：给回答质量打 1-5 分（评"好不好"，补断言只评"对不对"）
# ============================================================

def judge_one(case, result):
    """调一次评审模型，返回 {"score": 1-5|None, "reason": str}"""
    client = agent._get_client()
    model = os.getenv("LLM_JUDGE_MODEL") or os.getenv("LLM_MODEL") or agent.DEFAULT_MODEL
    system = (
        "你是严格的评审员，评估 AI 菜谱助手的回答质量并打分。\n"
        "打分标准：5=准确完整切题且有用；4=良好仅有小瑕疵；3=基本可用；"
        "2=有明显问题（跑题或不完整）；1=错误或编造菜谱。\n"
        '只输出 JSON：{"score": 1到5的整数, "reason": "一句话理由"}'
    )
    user = (
        f"用户问题：{case['message']}\n\n"
        f"助手调用的工具：{result.get('tools') or '无'}\n\n"
        f"助手回答：\n{(result.get('answer') or '')[:1500]}"
    )
    try:
        resp = with_retry(
            lambda: client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}],
                temperature=0,
            ),
            retries=2, base_delay=1.0,
        )
        text = (resp.choices[0].message.content or "").strip()
        m = re.search(r"\{[^{}]*\}", text)
        if m:
            data = json.loads(m.group(0))
            score = max(1, min(5, int(data.get("score"))))
            return {"score": score, "reason": str(data.get("reason", ""))[:120]}
        m2 = re.search(r"[1-5]", text)
        if m2:
            return {"score": int(m2.group(0)), "reason": text[:120]}
        return {"score": None, "reason": f"无法解析: {text[:80]}"}
    except Exception as e:
        return {"score": None, "reason": f"judge失败: {e}"}


# ============================================================
# 运行与汇总
# ============================================================

def run_case(case):
    t0 = time.time()
    events = list(agent.run_agent(case["message"], history=case.get("history")))
    return evaluate(case, events, time.time() - t0)


def aggregate(results):
    n = len(results)
    passed = sum(1 for r in results if r["pass"])
    tool_p = sum(r["checks"]["tool"][0] for r in results)
    tool_t = sum(r["checks"]["tool"][1] for r in results)
    args_p = sum(r["checks"]["args"][0] for r in results)
    args_t = sum(r["checks"]["args"][1] for r in results)
    ans_p = sum(r["checks"]["answer"][0] for r in results)
    ans_t = sum(r["checks"]["answer"][1] for r in results)
    total_prompt = sum((r["usage"] or {}).get("prompt", 0) for r in results)
    total_completion = sum((r["usage"] or {}).get("completion", 0) for r in results)
    avg_sec = sum(r["seconds"] for r in results) / n if n else 0
    jscores = [r["judge"]["score"] for r in results
               if (r.get("judge") or {}).get("score")]
    return {
        "total": n,
        "passed": passed,
        "score": round(passed / n, 4) if n else 0.0,
        "tool_checks": [tool_p, tool_t],
        "args_checks": [args_p, args_t],
        "answer_checks": [ans_p, ans_t],
        "judge": ({"count": len(jscores),
                   "avg": round(sum(jscores) / len(jscores), 2)} if jscores else None),
        "tokens": {"prompt": total_prompt, "completion": total_completion},
        "avg_seconds": round(avg_sec, 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Agent Eval 测试集运行器")
    parser.add_argument("--mock", action="store_true", help="用启发式模拟模型运行（不花 token）")
    parser.add_argument("--filter", default="", help="只运行 id/消息包含该子串的用例")
    parser.add_argument("--fail-under", type=float, default=None,
                        help="总通过率低于该值时退出码 1（如 0.8）")
    parser.add_argument("--judge", action="store_true",
                        help="启用 LLM-as-Judge 给回答打 1-5 分（真实 API 下额外花 token）")
    parser.add_argument("--report", default=DEFAULT_REPORT, help="报告 JSON 输出路径")
    args = parser.parse_args()

    with open(CASES_PATH, "r", encoding="utf-8") as f:
        cases = json.load(f)["cases"]

    if args.filter:
        kw = args.filter.lower()
        cases = [c for c in cases
                 if kw in c["id"].lower() or kw in c["message"].lower()]

    if not cases:
        print("没有匹配的用例")
        return 1

    if args.mock:
        _install_mock()
        mode = "mock"
    else:
        ok, err = agent.is_configured()
        if not ok:
            print(err)
            return 1
        mode = "real"

    model = os.getenv("LLM_MODEL") or agent.DEFAULT_MODEL
    print(f"运行 {len(cases)} 条用例 | 模式: {mode} | 模型: {model}\n")

    # 隔离长期记忆库：避免宿主机历史记忆污染评测，也不把评测记忆写进用户库
    with tempfile.TemporaryDirectory() as tmp_dir:
        orig_mem_db = agent.memory_store.DB_PATH
        agent.memory_store.DB_PATH = os.path.join(tmp_dir, "eval_memory.db")
        try:
            results = []
            for case in cases:
                try:
                    r = run_case(case)
                except Exception as e:  # 单条失败不影响整体
                    r = {"id": case["id"], "pass": False, "reasons": [f"异常: {e}"],
                         "tools": [], "answer": "", "seconds": 0.0, "usage": None,
                         "checks": {"tool": [0, 0], "args": [0, 0], "answer": [0, 0]},
                         "error": True}
                results.append(r)
                mark = "✅" if r["pass"] else "❌"
                print(f"{mark} {r['id']} ({r['seconds']}s) tools={r['tools'] or '无'}")
                for reason in r["reasons"]:
                    print(f"     ↳ {reason}")
                if args.judge and not r.get("error") and r.get("answer"):
                    r["judge"] = judge_one(case, r)
                    j = r["judge"]
                    if j.get("score"):
                        print(f"     🎯 judge {j['score']}/5 — {j['reason']}")
                    else:
                        print(f"     🎯 judge 失败 — {j['reason']}")
        finally:
            agent.memory_store.DB_PATH = orig_mem_db

    summary = aggregate(results)
    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "mode": mode,
        "model": model,
        **summary,
        "cases": results,
    }
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print(f"通过率: {summary['passed']}/{summary['total']} = {summary['score']:.1%}")
    print(f"工具断言: {summary['tool_checks'][0]}/{summary['tool_checks'][1]}"
          f" | 参数断言: {summary['args_checks'][0]}/{summary['args_checks'][1]}"
          f" | 回答断言: {summary['answer_checks'][0]}/{summary['answer_checks'][1]}")
    print(f"tokens: {summary['tokens']['prompt']} prompt + {summary['tokens']['completion']} completion"
          f" | 平均耗时 {summary['avg_seconds']}s")
    if summary.get("judge"):
        print(f"Judge: 平均 {summary['judge']['avg']}/5（{summary['judge']['count']} 条）")
    print(f"报告: {args.report}")

    if args.fail_under is not None and summary["score"] < args.fail_under:
        print(f"\n❌ 通过率 {summary['score']:.1%} 低于阈值 {args.fail_under:.0%}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
