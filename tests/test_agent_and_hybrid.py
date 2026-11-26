import json
import agent
import core
import embed_store
import llm_utils
import memory_store
import trace_store


class _NS:
    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


def _stream_tool_call(name, args_json, call_id="call_1", prompt_tok=10, comp_tok=5):
    tdc = _NS(index=0, id=call_id, function=_NS(name=name, arguments=args_json))
    return [
        _NS(usage=None, choices=[_NS(delta=_NS(content=None, tool_calls=[tdc]), finish_reason=None)]),
        _NS(usage=None, choices=[_NS(delta=None, finish_reason="tool_calls")]),
        _NS(usage=_NS(prompt_tokens=prompt_tok, completion_tokens=comp_tok), choices=[]),
    ]


def _stream_text(text, prompt_tok=15, comp_tok=8):
    return [
        _NS(usage=None, choices=[_NS(delta=_NS(content=text, tool_calls=None), finish_reason=None)]),
        _NS(usage=None, choices=[_NS(delta=None, finish_reason="stop")]),
        _NS(usage=_NS(prompt_tokens=prompt_tok, completion_tokens=comp_tok), choices=[]),
    ]


class _FakeClient:
    def __init__(self, handler):
        self.calls = []
        self._handler = handler
        self.chat = _NS(completions=_NS(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        return self._handler(kw, len(self.calls))


def test_sanitize_input_and_llm_utils():
    cleaned = agent.sanitize_user_input("  hello\x00world\x07  ")
    assert cleaned == "helloworld"
    long_txt = agent.sanitize_user_input("a" * (agent.MAX_INPUT_CHARS + 50))
    assert long_txt.endswith("（输入过长，已截断）")

    # retryable vs non-retryable
    class RateLimitError(Exception):
        pass

    class AuthenticationError(Exception):
        pass

    assert llm_utils.is_retryable(RateLimitError("429")) is True
    assert llm_utils.is_retryable(AuthenticationError("bad key")) is False

    attempts = {"n": 0}

    def flaky():
        attempts["n"] += 1
        if attempts["n"] < 2:
            raise RateLimitError("try again")
        return "ok"

    assert llm_utils.with_retry(flaky, retries=3, base_delay=0.0) == "ok"
    assert attempts["n"] == 2
    assert "API Key" in llm_utils.classify_error(AuthenticationError())


def test_validation_error_triggers_self_correction(tmp_path, monkeypatch):
    monkeypatch.setattr(trace_store, "TRACE_PATH", str(tmp_path / "traces.jsonl"))
    monkeypatch.setattr(memory_store, "DB_PATH", str(tmp_path / "memory.db"))
    monkeypatch.setenv("LLM_API_KEY", "test-key")

    def handler(kw, call_no):
        if call_no == 1:
            # max_results=999 超出 <=50 范围，触发 Pydantic 校验失败并回填错误
            return _stream_tool_call("search_recipes", json.dumps({"ingredients": ["鸡蛋"], "max_results": 999}))
        if call_no == 2:
            # 模型收到校验错误后，第二轮修正参数
            last_tool = kw["messages"][-1]["content"]
            assert "入参校验失败" in last_tool
            return _stream_tool_call("search_recipes", json.dumps({"ingredients": ["鸡蛋"], "max_results": 5}))
        return _stream_text("为你找到番茄炒蛋等菜谱。")

    fake = _FakeClient(handler)
    monkeypatch.setattr(agent, "_get_client", lambda: fake)

    events = list(agent.run_agent("我有鸡蛋能做什么"))
    tool_events = [e for e in events if e["type"] == "tool"]
    ans_events = [e for e in events if e["type"] == "answer"]
    assert "入参校验失败" in tool_events[0]["brief"]
    assert "鸡蛋" in tool_events[1]["brief"]
    assert ans_events[-1]["content"] == "为你找到番茄炒蛋等菜谱。"


def test_hitl_checkpoint_approve_and_reject(tmp_path, monkeypatch):
    monkeypatch.setattr(trace_store, "TRACE_PATH", str(tmp_path / "traces.jsonl"))
    monkeypatch.setattr(memory_store, "DB_PATH", str(tmp_path / "memory.db"))
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    memory_store.add_memory("不吃香菜")

    def handler(kw, call_no):
        last = kw["messages"][-1]
        if last.get("role") == "tool":
            payload = json.loads(last["content"])
            return _stream_text(f"结果:{payload['status']}")
        return _stream_tool_call("forget_memory", json.dumps({"fact": "不吃香菜"}, ensure_ascii=False))

    fake = _FakeClient(handler)
    monkeypatch.setattr(agent, "_get_client", lambda: fake)

    # 1) 首次执行：暂停并输出 confirm checkpoint，记忆尚未删除，仅调 1 次 LLM
    ev1 = list(agent.run_agent("忘记我不吃香菜"))
    confirm_ev = next(e for e in ev1 if e["type"] == "confirm")
    assert memory_store.count() == 1
    assert len(fake.calls) == 1

    # 2) 用户拒绝：直接从 checkpoint 续跑，只再调 1 次 LLM（总计 2 次，不重跑第 1 轮），记忆保留
    ev_reject = list(agent.run_agent("忘记我不吃香菜", checkpoint=confirm_ev["checkpoint"], decision="reject"))
    assert memory_store.count() == 1
    assert len(fake.calls) == 2
    assert any(e["type"] == "answer" and "rejected" in e["content"] for e in ev_reject)

    # 3) 用户批准：从 checkpoint 续跑并真正删除记忆
    ev_approve = list(agent.run_agent("忘记我不吃香菜", checkpoint=confirm_ev["checkpoint"], decision="approve"))
    assert memory_store.count() == 0
    assert len(fake.calls) == 3
    assert any(e["type"] == "answer" and "deleted" in e["content"] for e in ev_approve)


def test_token_budget_circuit_breaker(tmp_path, monkeypatch):
    monkeypatch.setattr(trace_store, "TRACE_PATH", str(tmp_path / "traces.jsonl"))
    monkeypatch.setattr(memory_store, "DB_PATH", str(tmp_path / "memory.db"))
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_TOKEN_BUDGET", "20")

    def handler(kw, call_no):
        return _stream_tool_call("search_recipes", json.dumps({"ingredients": ["鸡蛋"]}), prompt_tok=18, comp_tok=5)

    monkeypatch.setattr(agent, "_get_client", lambda: _FakeClient(handler))
    events = list(agent.run_agent("查菜"))
    ans = events[-1]
    assert ans["type"] == "answer" and ans.get("error") is True
    assert "预算上限" in ans["content"]


def test_prepare_history_compression(monkeypatch):
    monkeypatch.setenv("LLM_HISTORY_TOKENS", "10")
    history = [{"role": "user", "content": "历史消息" * 10} for _ in range(10)]

    fake = _FakeClient(lambda kw, n: _NS(choices=[_NS(message=_NS(content="摘要：用户查过菜谱"))]))
    kept, summary = agent._prepare_history(history, fake, "mock-model", llm_utils.get_logger())
    assert len(kept) == agent.HISTORY_RECENT
    assert summary == "摘要：用户查过菜谱"


def test_hybrid_search_rrf_and_bm25_fallback(monkeypatch):
    sample_recipes = [
        {
            "name": "洋葱肉末炒饭",
            "category": "主食",
            "taste": ["咸香"],
            "difficulty": "简单",
            "time": "15分钟",
            "main_ingredients": [{"name": "洋葱", "amount": "半个"}, {"name": "肉末", "amount": "50克"}],
            "seasonings": [],
            "steps": ["翻炒洋葱和肉末"],
            "tags": ["快手"],
        },
        {
            "name": "番茄炒蛋",
            "category": "家常菜",
            "taste": ["酸甜"],
            "difficulty": "简单",
            "time": "15分钟",
            "main_ingredients": [{"name": "番茄", "amount": "2个"}, {"name": "鸡蛋", "amount": "3个"}],
            "seasonings": [],
            "steps": ["炒蛋"],
            "tags": ["经典"],
        },
    ]
    monkeypatch.setattr(core, "load_recipes", lambda: (sample_recipes, {}))

    # 1) 未启用 embedding 时自动降级为 BM25
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    fb = embed_store.hybrid_search("半个洋葱和一点肉末", top_k=5)
    assert fb["mode"] == "bm25_fallback"
    assert fb["results"][0]["name"] == "洋葱肉末炒饭"

    # 2) 启用向量检索时使用 RRF 融合两路排名
    monkeypatch.setenv("EMBEDDING_MODEL", "mock-embed")
    monkeypatch.setattr(
        embed_store,
        "semantic_search",
        lambda q, top_k=10: [
            {"name": "洋葱肉末炒饭", "score": 0.91},
            {"name": "番茄炒蛋", "score": 0.42},
        ],
    )
    hyb = embed_store.hybrid_search("半个洋葱和一点肉末", top_k=5)
    assert hyb["mode"] == "hybrid"
    assert hyb["results"][0]["name"] == "洋葱肉末炒饭"
    assert hyb["results"][0]["bm25_rank"] == 1
    assert hyb["results"][0]["vector_rank"] == 1
    assert hyb["results"][0]["vector_score"] == 0.91
