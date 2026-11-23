"""
结构化追踪（Tracing）：把每次 Agent 调用记录为一条结构化 trace。

默认写本地 JSONL（logs/traces.jsonl，每行一个完整 trace），
Streamlit 的「📈 调用追踪」页面直接读它展示时间线。

可选上报 Langfuse（开源可自托管）：配置 LANGFUSE_PUBLIC_KEY /
LANGFUSE_SECRET_KEY（可选 LANGFUSE_HOST）并 pip install langfuse 后自动启用；
任何上报失败都不影响本地记录和主流程。
"""
import json
import os
import time
import uuid
from datetime import datetime

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
TRACE_PATH = os.environ.get("TRACE_PATH") or os.path.join(LOG_DIR, "traces.jsonl")

_langfuse_state = {"client": None, "checked": False}


def start_trace(user_message, model):
    """开始一次追踪（对应一次 run_agent 调用）"""
    return {
        "trace_id": uuid.uuid4().hex[:12],
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "model": model,
        "user_message": (user_message or "")[:120],
        "spans": [],
        "status": "ok",
        "usage_total": {},
        "answer_chars": 0,
        "tool_sequence": [],
        "_t0": time.time(),
        "_finished": False,
    }


def add_span(trace, span_type, **fields):
    """往当前 trace 追加一个 span（llm / tool / summarize / confirm / error / budget）"""
    if trace is None or trace.get("_finished"):
        return
    trace["spans"].append({"type": span_type, **fields})


def finish_trace(trace, status=None, usage=None, answer_chars=None, error=None):
    """结束并落盘（幂等：重复调用只写一次）。异常路径由 finally 兜底。"""
    if trace is None or trace.get("_finished"):
        return
    trace["_finished"] = True
    if status:
        trace["status"] = status
    if usage:
        trace["usage_total"] = usage
    if answer_chars is not None:
        trace["answer_chars"] = answer_chars
    if error:
        trace["error"] = str(error)[:300]
    trace["duration_ms"] = int((time.time() - trace.pop("_t0", time.time())) * 1000)
    trace["tool_sequence"] = [
        s.get("name") for s in trace["spans"] if s.get("type") == "tool"
    ]

    record = {k: v for k, v in trace.items() if not k.startswith("_")}
    try:
        os.makedirs(os.path.dirname(TRACE_PATH), exist_ok=True)
        with open(TRACE_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass  # 追踪失败绝不影响主流程

    _export_langfuse(record)


def tail(n=30):
    """读最近 n 条 trace（新→旧），文件不存在返回空列表"""
    if not os.path.exists(TRACE_PATH):
        return []
    records = []
    with open(TRACE_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return list(reversed(records))[:n]


# ---- 可选：Langfuse 上报（配置了 key 才启用，失败静默） ----

def _get_langfuse():
    if _langfuse_state["checked"]:
        return _langfuse_state["client"]
    _langfuse_state["checked"] = True
    pub = os.getenv("LANGFUSE_PUBLIC_KEY")
    sec = os.getenv("LANGFUSE_SECRET_KEY")
    if not (pub and sec):
        return None
    try:
        from langfuse import Langfuse
        _langfuse_state["client"] = Langfuse(
            public_key=pub,
            secret_key=sec,
            host=os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com"),
        )
    except Exception:
        _langfuse_state["client"] = None
    return _langfuse_state["client"]


def _export_langfuse(record):
    lf = _get_langfuse()
    if lf is None:
        return
    try:
        trace = lf.trace(
            name=f"agent:{record.get('user_message', '')[:40]}",
            input={"user_message": record.get("user_message")},
            output={"status": record.get("status"),
                    "answer_chars": record.get("answer_chars")},
            metadata={
                "model": record.get("model"),
                "usage_total": record.get("usage_total"),
                "tool_sequence": record.get("tool_sequence"),
                "spans": record.get("spans"),
                "local_trace_id": record.get("trace_id"),
            },
        )
        trace.update(end_time=datetime.now())
        lf.flush()
    except Exception:
        pass  # Langfuse 版本差异/网络问题不影响主流程
