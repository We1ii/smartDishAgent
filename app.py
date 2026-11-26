import streamlit as st

from core import (
    load_recipes,
    find_matching_recipes,
    generate_shopping_list,
    get_category,
    format_ingredients,
)
from recipe_store import KNOWN_CATEGORIES

# 页面配置
st.set_page_config(
    page_title="智能菜谱助手",
    page_icon="🍳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义样式
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #FF6B35;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .recipe-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        margin-bottom: 1rem;
    }
    .tag {
        display: inline-block;
        background: rgba(255,255,255,0.2);
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        font-size: 0.8rem;
        margin: 0.2rem;
    }
    .stButton > button {
        background: linear-gradient(135deg, #FF6B35 0%, #F7931E 100%);
        color: white;
        border: none;
        padding: 0.5rem 2rem;
        border-radius: 25px;
        font-weight: bold;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #F7931E 0%, #FF6B35 100%);
    }
    div[data-testid="stExpander"] {
        border: 1px solid #FF6B35;
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)


# 数据加载与匹配逻辑见 core.py；Agent 对话逻辑见 agent.py

# 加载数据
recipes, categories = load_recipes()

# 侧边栏
with st.sidebar:
    st.markdown("## 🍳 功能导航")
    page = st.radio(
        "选择功能",
        ["🏠 首页", "⚙️ AI 助手", "🔍 按食材找菜", "🌶️ 按口味找菜", "📝 生成购物清单", "📖 菜谱大全", "📈 调用追踪"],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown("### 📊 数据统计")
    st.info(f"收录菜谱: **{len(recipes)}** 道")
    st.info(f"食材种类: **{sum(len(v) for v in categories.values())}** 种")

# 主页面
st.markdown('<div class="main-header">🍳 智能菜谱助手</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">根据食材和口味，为你推荐最合适的菜谱</div>', unsafe_allow_html=True)

# 首页
if page == "🏠 首页":
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### 🥘 食材推荐")
        st.write("告诉我你有什么食材，我来推荐能做的菜")

    with col2:
        st.markdown("### 🌶️ 口味筛选")
        st.write("想吃什么口味？酸甜、麻辣、清淡...")

    with col3:
        st.markdown("### 📝 购物清单")
        st.write("选择想做的菜，自动生成购物清单")

    st.markdown("---")
    st.markdown("### 🔥 热门菜谱")

    # 显示热门菜谱
    popular_recipes = ["番茄炒蛋", "宫保鸡丁", "麻婆豆腐", "红烧肉", "可乐鸡翅"]
    cols = st.columns(5)
    for col, name in zip(cols, popular_recipes):
        recipe = next((r for r in recipes if r["name"] == name), None)
        if recipe:
            with col:
                with st.container():
                    st.markdown(f"**{recipe['name']}**")
                    st.caption(f"{recipe['difficulty']} | {recipe['time']}")
                    st.caption(f"{' '.join(recipe['taste'])}")

# AI 助手（Agent + 大模型）
elif page == "⚙️ AI 助手":
    from agent import is_configured, run_agent
    from chat_store import (
        new_session_id,
        sanitize_sid,
        load_messages,
        append_message,
        clear_session,
    )
    from memory_store import list_memories, clear_memories

    st.markdown("### 🤖 AI 主厨")
    st.caption("用自然语言和我对话：'我有鸡蛋和番茄能做什么？' / '宫保鸡丁怎么做？' / '帮我列购物清单'")

    ok, err = is_configured()
    if not ok:
        st.error(err)
    else:
        # 会话 ID 存在 URL 参数里——浏览器刷新后 URL 不变，历史对话可恢复
        sid = sanitize_sid(st.query_params.get("sid"))
        if not sid:
            sid = new_session_id()
            st.query_params["sid"] = sid

        history = load_messages(sid)  # SQLite 是权威数据源

        # 渲染历史消息
        for msg in history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("caption"):
                    st.caption(msg["caption"])

        # 长期记忆（跨会话，由 AI 通过 save_memory 工具写入）
        memories = list_memories()
        if memories:
            with st.expander(f"🧠 长期记忆（{len(memories)} 条 · 跨会话生效）"):
                for m in memories:
                    st.markdown(f"- {m['content']}")
                if st.button("🗑️ 清空全部记忆"):
                    clear_memories()
                    st.rerun()

        # HITL 会话状态：挂起的断点（checkpoint）与用户本次确认动作
        if "await_confirm" not in st.session_state:
            st.session_state.await_confirm = None
        if "confirm_decision" not in st.session_state:
            st.session_state.confirm_decision = None

        prompt = st.chat_input("试试：我有鸡蛋和番茄，能做什么？")

        # 确定本次要执行的任务：新输入，或用户点击批准/拒绝后的断点续跑
        run_prompt, run_history, run_checkpoint, run_decision, is_resume = (
            None, None, None, None, False
        )
        prior_tools = []
        if prompt:
            st.session_state.await_confirm = None
            st.session_state.confirm_decision = None
            append_message(sid, "user", prompt)
            run_prompt, run_history = prompt, history
        elif st.session_state.await_confirm and st.session_state.confirm_decision:
            ctx = st.session_state.await_confirm
            run_prompt = ctx["prompt"]
            run_checkpoint = ctx["pending"]["checkpoint"]
            run_decision = st.session_state.confirm_decision
            prior_tools = ctx.get("prior_tools", [])
            st.session_state.confirm_decision = None
            is_resume = True

        # 待确认状态（尚未点击批准/拒绝）：直接从断点渲染确认卡片，不重复调 LLM
        if not run_prompt and st.session_state.await_confirm:
            ctx = st.session_state.await_confirm
            pending = ctx["pending"]
            with st.chat_message("assistant"):
                with st.status("⏸️ 等待用户确认...", expanded=True):
                    for line in ctx.get("prior_tools", []):
                        st.write(line)
                st.warning(
                    f"⚠️ AI 请求执行危险操作：**{pending['brief']}**"
                    f"（`{pending['name']}`）——需要你确认"
                )
                b1, b2 = st.columns(2)
                if b1.button("✅ 批准执行", key=f"approve_{pending['name']}", type="primary"):
                    st.session_state.confirm_decision = "approve"
                    st.rerun()
                if b2.button("❌ 拒绝", key=f"reject_{pending['name']}"):
                    st.session_state.confirm_decision = "reject"
                    st.rerun()

        if run_prompt:
            if not is_resume:
                with st.chat_message("user"):
                    st.markdown(run_prompt)

            with st.chat_message("assistant"):
                # status 放工具日志；answer_box 在其下方流式吐字；caption_box 放 token 统计
                status = st.status("🍳 AI 主厨思考中...", expanded=True)
                for line in prior_tools:
                    status.write(line)
                answer_box = st.empty()
                caption_box = st.empty()

                accumulated = ""
                stream_started = False
                answer, usage, is_error = "", None, False
                pending = None  # 危险工具待确认
                tool_logs = list(prior_tools)

                try:
                    for ev in run_agent(
                        run_prompt,
                        history=run_history,
                        checkpoint=run_checkpoint,
                        decision=run_decision,
                    ):
                        if ev["type"] == "tool":
                            line = f"🔧 调用工具 `{ev['name']}` — {ev['brief']}"
                            tool_logs.append(line)
                            status.write(line)
                        elif ev["type"] == "confirm":
                            pending = ev
                        elif ev["type"] == "delta":
                            accumulated += ev["content"]
                            answer_box.markdown(accumulated + " ▌")
                            if not stream_started:
                                stream_started = True
                                # 第一个 token 到达后收起工具日志，让正文成为视觉主体
                                status.update(label="✍️ 正在回答...", expanded=False)
                        elif ev["type"] == "answer":
                            answer = ev["content"]
                            usage = ev.get("usage")
                            is_error = bool(ev.get("error"))
                except Exception as e:
                    answer, is_error = f"⚠️ 调用出错：{e}", True

                if pending:
                    # Human-in-the-loop：保存 checkpoint，立刻切到待确认渲染分支
                    st.session_state.await_confirm = {
                        "prompt": run_prompt,
                        "pending": pending,
                        "prior_tools": tool_logs,
                    }
                    st.rerun()
                else:
                    status.update(label="✅ 完成", state="complete", expanded=False)
                    st.session_state.await_confirm = None

                    # 流中断但已有部分内容时，用已收到的文本兜底
                    if not answer and accumulated:
                        answer = accumulated

                    caption = ""
                    if usage and (usage.get("prompt") or usage.get("completion")):
                        caption = (
                            f"🔄 {usage['turns']} 轮 · "
                            f"tokens {usage['prompt']} prompt + {usage['completion']} completion"
                        )

                    if is_error:
                        answer_box.error(answer)
                    elif answer:
                        answer_box.markdown(answer)
                        if caption:
                            caption_box.caption(caption)
                    else:
                        answer = "模型没有返回内容，请重试。"
                        answer_box.warning(answer)

                    # 持久化（错误提示不入库，避免污染后续对话上下文）
                    if answer and not is_error:
                        append_message(sid, "assistant", answer, caption)

        if st.button("🗑️ 清空对话"):
            clear_session(sid)
            st.rerun()

# 按食材找菜
elif page == "🔍 按食材找菜":
    st.markdown("### 🥕 输入你现有的食材")

    # 食材选择
    all_ingredients = []
    for items in categories.values():
        all_ingredients.extend(items)
    all_ingredients = sorted(set(all_ingredients))

    selected_ingredients = st.multiselect(
        "选择你有的食材（可多选）",
        all_ingredients,
        placeholder="点击选择或输入..."
    )

    # 额外输入
    custom_ingredients = st.text_input("或者手动输入食材（用逗号分隔）", placeholder="如：鸡蛋, 番茄, 牛肉")
    if custom_ingredients:
        custom_list = [x.strip() for x in custom_ingredients.split(",") if x.strip()]
        selected_ingredients = list(set(selected_ingredients + custom_list))

    # 筛选条件
    col1, col2 = st.columns(2)
    with col1:
        filter_taste = st.selectbox("筛选口味", ["不限", "酸甜", "麻辣", "清淡", "咸鲜", "微辣"])
    with col2:
        filter_difficulty = st.selectbox("筛选难度", ["不限", "简单", "中等", "较难"])

    if st.button("🔍 查找推荐菜谱", type="primary"):
        if selected_ingredients:
            taste = None if filter_taste == "不限" else filter_taste
            difficulty = None if filter_difficulty == "不限" else filter_difficulty

            results = find_matching_recipes(recipes, selected_ingredients, taste, difficulty=difficulty)

            if results:
                st.markdown(f"### 找到 {len(results)} 道匹配的菜谱")
                for recipe in results[:10]:
                    with st.expander(f"**{recipe['name']}** - {recipe['category']} | {recipe['difficulty']} | {recipe['time']}"):
                        col1, col2 = st.columns(2)
                        with col1:
                            st.markdown("**食材**")
                            st.write(f"主料: {format_ingredients(recipe['main_ingredients'])}")
                            st.write(f"调料: {format_ingredients(recipe['seasonings'])}")
                        with col2:
                            st.markdown("**口味与标签**")
                            st.write(f"口味: {', '.join(recipe['taste'])}")
                            st.write(f"标签: {', '.join(recipe['tags'])}")

                        st.markdown("**做法步骤**")
                        for i, step in enumerate(recipe["steps"], 1):
                            st.write(f"{i}. {step}")
            else:
                st.warning("没有找到完全匹配的菜谱，试试调整食材或筛选条件")
        else:
            st.warning("请先选择或输入食材")

# 按口味找菜
elif page == "🌶️ 按口味找菜":
    st.markdown("### 🌶️ 选择你想要的口味")

    # 口味选项
    taste_options = ["酸甜", "麻辣", "清淡", "咸鲜", "微辣", "爽脆", "蒜香", "咖喱香"]
    selected_tastes = st.multiselect("选择口味偏好（可多选）", taste_options)

    # 额外筛选
    col1, col2, col3 = st.columns(3)
    with col1:
        filter_category = st.selectbox("筛选分类", ["不限"] + KNOWN_CATEGORIES)
    with col2:
        filter_difficulty = st.selectbox("筛选难度", ["不限", "简单", "中等", "较难"])
    with col3:
        filter_time = st.selectbox("筛选时间", ["不限", "15分钟以内", "30分钟以内", "1小时以内"])

    if st.button("🌶️ 查找推荐菜谱", type="primary"):
        if selected_tastes:
            results = []
            for recipe in recipes:
                if any(any(t in rt for t in selected_tastes) for rt in recipe["taste"]):
                    if filter_category != "不限" and recipe["category"] != filter_category:
                        continue
                    if filter_difficulty != "不限" and recipe["difficulty"] != filter_difficulty:
                        continue
                    results.append(recipe)

            if results:
                st.markdown(f"### 找到 {len(results)} 道匹配的菜谱")
                for recipe in results:
                    with st.expander(f"**{recipe['name']}** - {recipe['category']} | {recipe['difficulty']} | {recipe['time']}"):
                        col1, col2 = st.columns(2)
                        with col1:
                            st.markdown("**食材**")
                            st.write(f"主料: {format_ingredients(recipe['main_ingredients'])}")
                            st.write(f"调料: {format_ingredients(recipe['seasonings'])}")
                        with col2:
                            st.markdown("**口味与标签**")
                            st.write(f"口味: {', '.join(recipe['taste'])}")
                            st.write(f"标签: {', '.join(recipe['tags'])}")

                        st.markdown("**做法步骤**")
                        for i, step in enumerate(recipe["steps"], 1):
                            st.write(f"{i}. {step}")
            else:
                st.warning("没有找到匹配的菜谱，试试调整筛选条件")
        else:
            st.warning("请先选择至少一种口味")

# 生成购物清单
elif page == "📝 生成购物清单":
    st.markdown("### 📝 选择你想做的菜，生成购物清单")

    # 选择菜谱
    recipe_names = [r["name"] for r in recipes]
    selected_recipes = st.multiselect("选择菜谱（可多选）", recipe_names, placeholder="点击选择...")

    # 输入已有食材
    st.markdown("### 🏠 你已经有的食材")
    owned_ingredients = st.text_input("输入你已有的食材（用逗号分隔）", placeholder="如：盐, 糖, 食用油, 鸡蛋")

    if st.button("📝 生成购物清单", type="primary"):
        if selected_recipes:
            # 获取选中的菜谱
            selected = [r for r in recipes if r["name"] in selected_recipes]

            # 解析已有食材
            owned = [x.strip() for x in owned_ingredients.split(",") if x.strip()] if owned_ingredients else []

            # 生成购物清单
            shopping_list = generate_shopping_list(selected, owned)

            if shopping_list:
                st.markdown("### 🛒 购物清单")

                # 按分类显示
                grouped = {}
                for ing, info in shopping_list.items():
                    cat = get_category(ing, categories)
                    if cat not in grouped:
                        grouped[cat] = []
                    grouped[cat].append((ing, info))

                for cat, items in grouped.items():
                    with st.expander(f"📦 {cat}（{len(items)}项）", expanded=True):
                        for ing, info in sorted(items):
                            amount = f" {info['amount']}" if info["amount"] else ""
                            suffix = f" ×{info['dishes']}道菜" if info["dishes"] > 1 else ""
                            st.checkbox(f"{ing}{amount}{suffix}", key=f"shop_{ing}")

                st.markdown("---")
                st.info(f"共 **{len(shopping_list)}** 项需要购买")
            else:
                st.success("✅ 你已经拥有所有需要的食材！")

            # 显示选中菜谱的简要信息
            st.markdown("---")
            st.markdown("### 📋 选中的菜谱")
            for recipe in selected:
                st.write(f"• **{recipe['name']}** - {recipe['difficulty']} | {recipe['time']} | {', '.join(recipe['taste'])}")
        else:
            st.warning("请先选择至少一道菜谱")

# 菜谱大全
elif page == "📖 菜谱大全":
    st.markdown("### 📖 所有菜谱")

    # 筛选
    col1, col2, col3 = st.columns(3)
    with col1:
        filter_category = st.selectbox("筛选分类", ["全部"] + KNOWN_CATEGORIES)
    with col2:
        filter_difficulty = st.selectbox("筛选难度", ["全部", "简单", "中等", "较难"])
    with col3:
        search_name = st.text_input("搜索菜名", placeholder="输入菜名...")

    # 过滤
    filtered = recipes
    if filter_category != "全部":
        filtered = [r for r in filtered if r["category"] == filter_category]
    if filter_difficulty != "全部":
        filtered = [r for r in filtered if r["difficulty"] == filter_difficulty]
    if search_name:
        filtered = [r for r in filtered if search_name in r["name"]]

    st.markdown(f"共找到 **{len(filtered)}** 道菜谱")

    for recipe in filtered:
        with st.expander(f"**{recipe['name']}** - {recipe['category']} | {recipe['difficulty']} | {recipe['time']}"):
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**食材**")
                st.write(f"主料: {format_ingredients(recipe['main_ingredients'])}")
                st.write(f"调料: {format_ingredients(recipe['seasonings'])}")
            with col2:
                st.markdown("**口味与标签**")
                st.write(f"口味: {', '.join(recipe['taste'])}")
                st.write(f"标签: {', '.join(recipe['tags'])}")

            st.markdown("**做法步骤**")
            for i, step in enumerate(recipe["steps"], 1):
                st.write(f"{i}. {step}")

# 调用追踪（结构化 trace，数据来自 logs/traces.jsonl）
elif page == "📈 调用追踪":
    import json as _json
    import trace_store

    traces = trace_store.tail(30)
    st.markdown("### 📈 最近调用追踪")
    st.caption(
        "每次 Agent 调用一条记录（LLM 轮次 / 工具链 / token / 耗时 / 状态）；"
        "配置 LANGFUSE_PUBLIC_KEY + LANGFUSE_SECRET_KEY 并安装 langfuse 后会同时上报 Langfuse"
    )

    if not traces:
        st.info("暂无记录——去「AI 助手」聊几句就有了")
    else:
        # 汇总条
        ok_n = sum(1 for t in traces if t.get("status") == "ok")
        total_tok = sum(
            (t.get("usage_total") or {}).get("prompt", 0)
            + (t.get("usage_total") or {}).get("completion", 0)
            for t in traces
        )
        c1, c2, c3 = st.columns(3)
        c1.metric("最近调用", len(traces))
        c2.metric("成功率", f"{ok_n}/{len(traces)}")
        c3.metric("总 tokens", f"{total_tok:,}")

        for t in traces:
            seq = " → ".join(t.get("tool_sequence") or []) or "（无工具）"
            u = t.get("usage_total") or {}
            dur = (t.get("duration_ms") or 0) / 1000
            status = t.get("status", "?")
            mark = {"ok": "✅", "error": "❌", "budget": "🛑",
                    "pending_confirm": "⚠️", "max_turns": "🔁"}.get(status, "•")
            title = (
                f"{mark} {str(t.get('started_at', ''))[11:19]} · {status} · {dur:.1f}s · "
                f"tokens {u.get('prompt', 0)}+{u.get('completion', 0)} · "
                f"{t.get('user_message', '')[:26]}"
            )
            with st.expander(title):
                st.markdown(f"**工具链**：{seq}")
                st.markdown(
                    f"**trace_id** `{t.get('trace_id')}` · **模型** `{t.get('model')}` · "
                    f"**回答** {t.get('answer_chars', 0)} 字"
                )
                if t.get("error"):
                    st.error(t["error"])
                st.markdown("**Spans**")
                for s in t.get("spans", []):
                    detail = ", ".join(
                        f"{k}={_json.dumps(v, ensure_ascii=False)}"
                        for k, v in s.items() if k != "type"
                    )
                    st.markdown(f"- `{s.get('type')}` {detail}")

# 页脚
st.markdown("---")
st.markdown(
    f'<div style="text-align: center; color: #999; font-size: 0.8rem;">'
    f'智能菜谱助手 | 收录 {len(recipes)} 道精选菜谱'
    f'</div>',
    unsafe_allow_html=True
)
