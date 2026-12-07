"""专属个人 AI 助手（Streamlit Web 应用入口）。"""

from __future__ import annotations

import hmac
from pathlib import Path
from typing import Any

import streamlit as st

from agent_tools import ToolRegistry, resolve_workspace_path
from config import (
    PERSONA_PRESETS,
    PROVIDER_PRESETS,
    WORKSPACE_DIR,
    ensure_directories,
    get_server_secret,
    is_public_share_mode,
    load_env_file,
    parse_int_setting,
)
from knowledge_base import KnowledgeBase, SUPPORTED_EXTENSIONS, extract_text_from_bytes
from llm_client import (
    LLMConfig,
    run_agent_turn,
    stream_chat_completion,
    test_connection,
)
from memory_store import EphemeralMemoryStore, MemoryStore

ensure_directories()
load_env_file()

st.set_page_config(
    page_title="我的专属 AI 工作室",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_stores() -> tuple[MemoryStore, KnowledgeBase]:
    return MemoryStore(), KnowledgeBase()


persistent_store, kb = get_stores()

PUBLIC_MODE = is_public_share_mode()
SERVER_PROVIDER_TYPE = get_server_secret("AI_PROVIDER", "openai_compatible")
SERVER_BASE_URL = get_server_secret("AI_BASE_URL", "https://api.deepseek.com/v1")
SERVER_API_KEY = get_server_secret("AI_API_KEY", "")
SERVER_MODEL = get_server_secret("AI_MODEL", "deepseek-chat")
ACCESS_PASSWORD = get_server_secret("ACCESS_PASSWORD", "")
MAX_VISITOR_MSGS = parse_int_setting(get_server_secret("MAX_USER_MESSAGES_PER_SESSION", "0"), 0)

if PUBLIC_MODE:
    if "visitor_store_state" not in st.session_state:
        st.session_state.visitor_store_state = {}
    memory_store: Any = EphemeralMemoryStore(st.session_state.visitor_store_state)
else:
    memory_store = persistent_store


def _check_access_gate() -> None:
    """若配置了 ACCESS_PASSWORD，则先校验访问口令。"""
    if not ACCESS_PASSWORD:
        return
    if st.session_state.get("access_authenticated"):
        return

    st.markdown("### 🔐 请输入体验访问口令")
    st.caption("管理员已启用口令保护，验证后即可开始体验专属 AI。")
    with st.form("access_gate_form"):
        entered = st.text_input("访问口令", type="password")
        submitted = st.form_submit_button("进入工作室", type="primary")
    if submitted:
        if hmac.compare_digest(entered, ACCESS_PASSWORD):
            st.session_state.access_authenticated = True
            st.rerun()
        else:
            st.error("口令不正确，请重试。")
    st.stop()


_check_access_gate()


def _init_session_state() -> None:
    if "active_conv_id" not in st.session_state:
        convs = memory_store.list_conversations()
        if not convs:
            created = memory_store.create_conversation("新的对话")
            st.session_state.active_conv_id = created.id
        else:
            st.session_state.active_conv_id = convs[0].id

    if "visitor_msg_count" not in st.session_state:
        st.session_state.visitor_msg_count = 0

    default_ai_name = get_server_secret("AI_NAME", "") or (
        "小雅" if PUBLIC_MODE else persistent_store.get_setting("ai_name", "小雅")
    )
    default_preset = "全能贴心助手" if PUBLIC_MODE else persistent_store.get_setting(
        "persona_preset", "全能贴心助手"
    )
    default_prompt = get_server_secret("AI_PERSONA_PROMPT", "") or (
        PERSONA_PRESETS["全能贴心助手"]["system_prompt"]
        if PUBLIC_MODE
        else persistent_store.get_setting(
            "system_prompt", PERSONA_PRESETS["全能贴心助手"]["system_prompt"]
        )
    )

    defaults = {
        "provider_preset": "DeepSeek" if PUBLIC_MODE else persistent_store.get_setting("provider_preset", "DeepSeek"),
        "provider_type": SERVER_PROVIDER_TYPE if PUBLIC_MODE else persistent_store.get_setting("provider_type", SERVER_PROVIDER_TYPE),
        "base_url": SERVER_BASE_URL if PUBLIC_MODE else persistent_store.get_setting("base_url", SERVER_BASE_URL),
        "api_key": "" if PUBLIC_MODE else persistent_store.get_setting("api_key", SERVER_API_KEY),
        "model": SERVER_MODEL if PUBLIC_MODE else persistent_store.get_setting("model", SERVER_MODEL),
        "temperature": 0.7 if PUBLIC_MODE else float(persistent_store.get_setting("temperature", "0.7")),
        "ai_name": default_ai_name,
        "persona_preset": default_preset,
        "system_prompt": default_prompt,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_session_state()

SERVER_MANAGED_KEY = PUBLIC_MODE and bool(SERVER_API_KEY.strip())


def _on_provider_preset_change() -> None:
    preset_name = st.session_state.provider_preset
    preset = PROVIDER_PRESETS.get(preset_name)
    if preset:
        st.session_state.provider_type = preset.provider_type
        st.session_state.base_url = preset.base_url
        st.session_state.model = preset.default_model


def _build_system_prompt(user_query: str, use_agent_tools: bool) -> tuple[str, list[dict[str, Any]]]:
    ai_name = st.session_state.ai_name.strip() or "小雅"
    raw_prompt = st.session_state.system_prompt or PERSONA_PRESETS["全能贴心助手"]["system_prompt"]
    persona_prompt = raw_prompt.replace("{ai_name}", ai_name)

    memories_block = memory_store.format_memories_for_prompt(limit=15)
    parts = [
        persona_prompt,
        f"## 关于用户的长期记忆\n{memories_block}",
    ]

    auto_citations: list[dict[str, Any]] = []
    if not use_agent_tools and kb.list_documents():
        hits = kb.search(user_query, top_k=3)
        if hits:
            kb_lines = []
            for h in hits:
                auto_citations.append(
                    {
                        "filename": h.filename,
                        "chunk_index": h.chunk_index,
                        "score": h.score,
                        "content": h.content,
                    }
                )
                kb_lines.append(f"[{h.filename} 片段{h.chunk_index}] {h.content}")
            parts.append("## 个人知识库相关参考\n" + "\n\n".join(kb_lines))

    return "\n\n".join(parts), auto_citations


def _format_history_for_llm(conv_id: int, system_prompt: str, max_turns: int = 20) -> list[dict[str, Any]]:
    history = memory_store.get_messages(conv_id)
    recent = history[-(max_turns * 2) :]
    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    for msg in recent:
        if msg.role in {"user", "assistant"}:
            messages.append({"role": msg.role, "content": msg.content})
    return messages


def _render_message_extras(tool_traces: list[dict[str, Any]], citations: list[dict[str, Any]]) -> None:
    if tool_traces:
        with st.expander(f"🛠️ 工具调用过程（{len(tool_traces)} 步）", expanded=False):
            for idx, trace in enumerate(tool_traces, start=1):
                st.markdown(f"**步骤 {idx}：`{trace.get('tool', '')}`**")
                st.json({"参数": trace.get("arguments", {}), "结果": trace.get("result", "")})

    if citations:
        with st.expander(f"📚 参考的知识库片段（{len(citations)} 条）", expanded=False):
            for cite in citations:
                st.markdown(
                    f"**{cite.get('filename', '未知文档')}** · 片段 #{cite.get('chunk_index', 0)} "
                    f"(相关度 `{cite.get('score', 0)}`)"
                )
                st.caption(cite.get("content", ""))


def _get_effective_llm_config() -> LLMConfig:
    if SERVER_MANAGED_KEY:
        return LLMConfig(
            provider_type=SERVER_PROVIDER_TYPE,
            base_url=SERVER_BASE_URL,
            api_key=SERVER_API_KEY.strip(),
            model=SERVER_MODEL.strip(),
            temperature=float(st.session_state.temperature),
        )
    return LLMConfig(
        provider_type=st.session_state.provider_type,
        base_url=st.session_state.base_url,
        api_key=st.session_state.api_key.strip(),
        model=st.session_state.model.strip(),
        temperature=float(st.session_state.temperature),
    )


def _export_conversation_markdown(conv_id: int, title: str) -> str:
    msgs = memory_store.get_messages(conv_id)
    ai_name = st.session_state.ai_name or "AI"
    lines = [f"# {title}\n"]
    for msg in msgs:
        speaker = "我" if msg.role == "user" else ai_name
        lines.append(f"## {speaker} ({msg.created_at})\n\n{msg.content}\n")
    return "\n".join(lines)


# ---------- 侧边栏 ----------

with st.sidebar:
    st.markdown(f"### ✨ {st.session_state.ai_name} · 专属 AI 工作室")
    st.caption(f"当前人设：{st.session_state.persona_preset}")
    if PUBLIC_MODE:
        st.caption("🌐 公开体验模式（访客会话独立隔离）")

    st.divider()
    st.subheader("💬 会话管理")
    if st.button("➕ 新建对话", use_container_width=True):
        new_conv = memory_store.create_conversation("新的对话")
        st.session_state.active_conv_id = new_conv.id
        st.rerun()

    conversations = memory_store.list_conversations()
    if conversations:
        conv_map = {c.id: c for c in conversations}
        if st.session_state.active_conv_id not in conv_map:
            st.session_state.active_conv_id = conversations[0].id

        selected_id = st.selectbox(
            "选择历史会话",
            options=[c.id for c in conversations],
            index=[c.id for c in conversations].index(st.session_state.active_conv_id),
            format_func=lambda cid: f"{conv_map[cid].title} (#{cid})",
            label_visibility="collapsed",
        )
        if selected_id != st.session_state.active_conv_id:
            st.session_state.active_conv_id = selected_id
            st.rerun()

        col_ren, col_del = st.columns([3, 1])
        with col_ren:
            new_title = st.text_input(
                "重命名会话",
                value=conv_map[st.session_state.active_conv_id].title,
                label_visibility="collapsed",
                key="rename_conv_input",
            )
        with col_del:
            if st.button("🗑️", help="删除当前会话", use_container_width=True):
                memory_store.delete_conversation(st.session_state.active_conv_id)
                remaining = memory_store.list_conversations()
                if remaining:
                    st.session_state.active_conv_id = remaining[0].id
                else:
                    st.session_state.active_conv_id = memory_store.create_conversation("新的对话").id
                st.rerun()
        if new_title.strip() and new_title.strip() != conv_map[st.session_state.active_conv_id].title:
            memory_store.rename_conversation(st.session_state.active_conv_id, new_title.strip())
            st.rerun()

    st.divider()
    with st.expander(
        "⚙️ 模型与 API 配置",
        expanded=not SERVER_MANAGED_KEY and not bool(st.session_state.api_key),
    ):
        if SERVER_MANAGED_KEY:
            st.success("🔐 模型与 API Key 已由服务端 Secrets 托管")
            st.caption(f"当前模型：`{SERVER_MODEL}`")
            st.session_state.temperature = st.slider(
                "创造性 Temperature", 0.0, 1.5, float(st.session_state.temperature), 0.1
            )
        elif not PUBLIC_MODE:
            preset_keys = list(PROVIDER_PRESETS.keys())
            current_idx = (
                preset_keys.index(st.session_state.provider_preset)
                if st.session_state.provider_preset in preset_keys
                else 0
            )
            st.selectbox(
                "模型服务商预设",
                options=preset_keys,
                index=current_idx,
                key="provider_preset",
                on_change=_on_provider_preset_change,
            )
            st.session_state.provider_type = st.selectbox(
                "协议类型",
                options=["openai_compatible", "gemini"],
                index=0 if st.session_state.provider_type == "openai_compatible" else 1,
            )
            if st.session_state.provider_type == "openai_compatible":
                st.session_state.base_url = st.text_input("Base URL", value=st.session_state.base_url)
            st.session_state.api_key = st.text_input(
                "API Key（本地 Ollama 可随便填）",
                value=st.session_state.api_key,
                type="password",
            )
            st.session_state.model = st.text_input("模型名称", value=st.session_state.model)
            st.session_state.temperature = st.slider(
                "创造性 Temperature", 0.0, 1.5, float(st.session_state.temperature), 0.1
            )

            col_save, col_test = st.columns(2)
            with col_save:
                if not PUBLIC_MODE and st.button("💾 保存配置", use_container_width=True):
                    for key in (
                        "provider_preset",
                        "provider_type",
                        "base_url",
                        "api_key",
                        "model",
                        "temperature",
                    ):
                        memory_store.set_setting(key, str(st.session_state[key]))
                    st.success("已保存到本地数据库")
            with col_test:
                if st.button("🔌 测试连接", use_container_width=True):
                    try:
                        reply = test_connection(_get_effective_llm_config())
                        st.success(f"连通成功：{reply}")
                    except Exception as exc:
                        st.error(f"连接失败：{exc}")
        else:
            st.error("公开体验服务尚未配置模型 API Key。请服务管理员在 Render 的 Environment 中设置 AI_API_KEY。")

    with st.expander("🤖 智能体（Agent）能力", expanded=True):
        use_agent_tools = st.toggle("启用自主工具调用", value=True)
        enable_kb_tool = st.checkbox("📚 知识库检索", value=True, disabled=not use_agent_tools)
        enable_mem_tool = st.checkbox("🧠 自动记忆保存/检索", value=True, disabled=not use_agent_tools)
        if PUBLIC_MODE:
            enable_ws_tool = False
            enable_py_tool = False
            st.caption("🔒 公开分享模式下已自动禁用服务器文件读写与代码执行。")
        else:
            enable_ws_tool = st.checkbox("📁 工作区文件读写", value=True, disabled=not use_agent_tools)
            enable_py_tool = st.checkbox(
                "🐍 Python 代码执行（谨慎开启）",
                value=False,
                disabled=not use_agent_tools,
                help="允许 AI 在 workspace/ 目录内运行 Python 脚本进行计算或数据处理。",
            )


# ---------- 主区域 Tabs ----------

if PUBLIC_MODE:
    tab_chat, tab_kb, tab_memory = st.tabs(
        ["💬 对话", "📚 知识库（只读）", "🧠 本轮记忆"]
    )
    tab_workspace = None
else:
    tab_chat, tab_kb, tab_memory, tab_workspace = st.tabs(
        ["💬 对话", "📚 个人知识库", "🧠 记忆与人设", "📁 工作区文件"]
    )


# ===== Tab 1: 对话 =====
with tab_chat:
    active_conv_id = st.session_state.active_conv_id
    active_conv = next(
        (c for c in memory_store.list_conversations() if c.id == active_conv_id), None
    )
    conv_title = active_conv.title if active_conv else "对话"

    top_l, top_r = st.columns([4, 1])
    with top_l:
        st.subheader(f"💬 {conv_title}")
    with top_r:
        st.download_button(
            "⬇️ 导出记录",
            data=_export_conversation_markdown(active_conv_id, conv_title),
            file_name=f"{conv_title}.md",
            mime="text/markdown",
            use_container_width=True,
        )

    needs_key = not SERVER_MANAGED_KEY if PUBLIC_MODE else (
        not st.session_state.api_key.strip()
        and "localhost" not in st.session_state.base_url
        and "127.0.0.1" not in st.session_state.base_url
    )
    if needs_key:
        if PUBLIC_MODE:
            st.info("体验链接正在准备中：管理员配置好模型服务后，朋友打开链接即可直接聊天。")
        else:
            st.info(
                "👋 欢迎来到你的专属 AI 工作室！请先在左侧栏 **⚙️ 模型与 API 配置** 中填入你的 API Key"
                "（支持 DeepSeek、Google Gemini、OpenAI、通义千问、硅基流动或本地 Ollama），即可开始对话。"
            )

    if PUBLIC_MODE and MAX_VISITOR_MSGS > 0:
        used = int(st.session_state.visitor_msg_count)
        st.caption(f"⏳ 当前体验会话已发送 `{used}/{MAX_VISITOR_MSGS}` 条消息")

    chat_history = memory_store.get_messages(active_conv_id)
    if not chat_history:
        st.caption(
            f"你好，我是 **{st.session_state.ai_name}**。你可以和我聊天、让我记住你的偏好、检索知识库，或让我帮你处理问题。"
        )

    for msg in chat_history:
        avatar = "🧑" if msg.role == "user" else "✨"
        with st.chat_message(msg.role, avatar=avatar):
            st.markdown(msg.content)
            if msg.role == "assistant":
                _render_message_extras(msg.tool_traces, msg.citations)

    user_prompt = st.chat_input(f"给 {st.session_state.ai_name} 发消息...")
    if user_prompt:
        if needs_key:
            st.warning(
                "服务管理员尚未配置 AI_API_KEY，请稍后再试。"
                if PUBLIC_MODE
                else "请先在左侧边栏配置 API Key（或切换为本地 Ollama）后再发送消息。"
            )
            st.stop()
        if PUBLIC_MODE and MAX_VISITOR_MSGS > 0 and st.session_state.visitor_msg_count >= MAX_VISITOR_MSGS:
            st.warning(f"本轮体验已达到上限（{MAX_VISITOR_MSGS} 条消息），如需继续请刷新页面开启新会话。")
            st.stop()

        if PUBLIC_MODE:
            st.session_state.visitor_msg_count += 1

        is_first_message = len(chat_history) == 0
        memory_store.add_message(active_conv_id, "user", user_prompt)
        if is_first_message and conv_title in {"新的对话", "新对话"}:
            short_title = user_prompt.strip().replace("\n", " ")[:18]
            memory_store.rename_conversation(active_conv_id, short_title)

        with st.chat_message("user", avatar="🧑"):
            st.markdown(user_prompt)

        system_prompt, auto_citations = _build_system_prompt(user_prompt, use_agent_tools)
        llm_messages = _format_history_for_llm(active_conv_id, system_prompt)
        llm_config = _get_effective_llm_config()

        with st.chat_message("assistant", avatar="✨"):
            try:
                if use_agent_tools:
                    registry = ToolRegistry(
                        memory_store=memory_store,
                        knowledge_base=kb,
                        workspace_dir=WORKSPACE_DIR,
                        enable_kb=enable_kb_tool,
                        enable_memory=enable_mem_tool,
                        enable_workspace=enable_ws_tool,
                        enable_python=enable_py_tool,
                    )
                    with st.status(f"{st.session_state.ai_name} 正在思考中...", expanded=True) as status:
                        def _on_step(trace: dict[str, Any]) -> None:
                            status.write(f"🔧 调用工具 `{trace['tool']}` · 参数 `{trace['arguments']}`")

                        turn = run_agent_turn(
                            llm_config,
                            llm_messages,
                            registry,
                            on_tool_step=_on_step,
                        )
                        status.update(label="思考完成", state="complete", expanded=False)

                    st.markdown(turn.answer)
                    _render_message_extras(turn.tool_traces, turn.citations)
                    memory_store.add_message(
                        active_conv_id,
                        "assistant",
                        turn.answer,
                        tool_traces=turn.tool_traces,
                        citations=turn.citations,
                    )
                else:
                    full_answer = st.write_stream(stream_chat_completion(llm_config, llm_messages))
                    answer_str = str(full_answer)
                    _render_message_extras([], auto_citations)
                    memory_store.add_message(
                        active_conv_id,
                        "assistant",
                        answer_str,
                        citations=auto_citations,
                    )
            except Exception as exc:
                err_msg = f"请求出错：{exc}"
                st.error(err_msg)


# ===== Tab 2: 个人知识库 =====
with tab_kb:
    st.subheader("📚 知识库" if PUBLIC_MODE else "📚 个人知识库管理")
    if PUBLIC_MODE:
        st.info("🌐 当前为公开体验模式：你可以浏览并检索管理员预置的知识库，上传与删除功能已锁定。")
    else:
        st.caption(
            f"支持上传 {', '.join(sorted(SUPPORTED_EXTENSIONS))} 文档，或直接粘贴笔记文本。入库后 AI 会自动检索并引用其中的内容。"
        )

        col_up, col_paste = st.columns(2)
        with col_up:
            uploaded_files = st.file_uploader(
                "上传文档到知识库",
                type=[ext.lstrip(".") for ext in sorted(SUPPORTED_EXTENSIONS)],
                accept_multiple_files=True,
            )
            if uploaded_files and st.button("📥 解析并入库", type="primary"):
                ok_count = 0
                for uf in uploaded_files:
                    try:
                        text = extract_text_from_bytes(uf.name, uf.getvalue())
                        doc = kb.add_document(uf.name, text)
                        ok_count += 1
                        st.toast(f"已入库：{doc.filename}（{doc.chunk_count} 个片段）")
                    except Exception as exc:
                        st.error(f"{uf.name} 处理失败：{exc}")
                if ok_count:
                    st.rerun()

        with col_paste:
            note_title = st.text_input("笔记标题（例如：项目规划.md）", key="kb_note_title")
            note_body = st.text_area("直接粘贴笔记或资料内容", height=130, key="kb_note_body")
            if st.button("📝 保存文本到知识库"):
                if not note_body.strip():
                    st.warning("请先输入文本内容")
                else:
                    fname = (note_title.strip() or "随手笔记")
                    if not Path(fname).suffix:
                        fname += ".md"
                    doc = kb.add_document(fname, note_body)
                    st.success(f"已入库：{doc.filename}（{doc.chunk_count} 个片段）")
                    st.rerun()

        st.divider()

    col_list, col_search = st.columns([3, 2])
    with col_list:
        st.markdown("#### 已入库文档")
        docs = kb.list_documents()
        if not docs:
            st.info("知识库当前暂无文档。")
        for doc in docs:
            with st.expander(f"📄 {doc.filename} · {doc.char_count} 字 / {doc.chunk_count} 片段"):
                st.caption(f"入库时间：{doc.created_at}")
                chunks = kb.get_document_chunks(doc.id)
                if chunks:
                    st.text(chunks[0][:400] + ("..." if len(chunks[0]) > 400 else ""))
                if not PUBLIC_MODE and st.button("🗑️ 删除此文档", key=f"del_doc_{doc.id}"):
                    kb.delete_document(doc.id)
                    st.rerun()

    with col_search:
        st.markdown("#### 🔍 检索测试")
        test_q = st.text_input("输入关键词测试召回效果", key="kb_test_query")
        if test_q.strip():
            hits = kb.search(test_q, top_k=4)
            if not hits:
                st.warning("未匹配到相关片段")
            for h in hits:
                st.markdown(f"**{h.filename}** (片段 #{h.chunk_index}, 分数 `{h.score}`)")
                st.caption(h.content)
                st.divider()


# ===== Tab 3: 记忆与人设 =====
with tab_memory:
    col_persona, col_mem = st.columns([1, 1])

    with col_persona:
        st.subheader("🎭 AI 人设" if PUBLIC_MODE else "🎭 AI 人设定制")
        if PUBLIC_MODE:
            st.info(f"当前助手：**{st.session_state.ai_name}**（人设由管理员预设，访客之间互不干扰）")
            st.text_area(
                "当前人设提示词（只读）",
                value=st.session_state.system_prompt.replace("{ai_name}", st.session_state.ai_name),
                height=220,
                disabled=True,
            )
        else:
            preset_names = list(PERSONA_PRESETS.keys()) + ["自定义"]
            p_idx = preset_names.index(st.session_state.persona_preset) if st.session_state.persona_preset in preset_names else 0
            chosen_preset = st.selectbox("选择人设模板", options=preset_names, index=p_idx)
            if chosen_preset != st.session_state.persona_preset:
                st.session_state.persona_preset = chosen_preset
                if chosen_preset in PERSONA_PRESETS:
                    st.session_state.system_prompt = PERSONA_PRESETS[chosen_preset]["system_prompt"]
                    st.session_state.ai_name = PERSONA_PRESETS[chosen_preset]["name"]
                st.rerun()

            edited_name = st.text_input("AI 的名字", value=st.session_state.ai_name)
            edited_prompt = st.text_area(
                "系统提示词（可用 {ai_name} 代表 AI 名字）",
                value=st.session_state.system_prompt,
                height=220,
            )
            if st.button("💾 保存人设", type="primary"):
                st.session_state.ai_name = edited_name.strip() or "小雅"
                st.session_state.system_prompt = edited_prompt.strip()
                memory_store.set_setting("ai_name", st.session_state.ai_name)
                memory_store.set_setting("persona_preset", st.session_state.persona_preset)
                memory_store.set_setting("system_prompt", st.session_state.system_prompt)
                st.success("人设已保存！")
                st.rerun()

    with col_mem:
        st.subheader("🧠 本轮记忆管理" if PUBLIC_MODE else "🧠 长期记忆管理")
        st.caption(
            "仅对当前浏览器会话生效，刷新页面后重置，不会与其他访客共享。"
            if PUBLIC_MODE
            else "这里的内容会持续注入 AI 的上下文；开启记忆工具后，AI 也能在聊天中自动补充新记忆。"
        )

        with st.form("add_memory_form", clear_on_submit=True):
            mem_content = st.text_input("新增记忆内容（例如：我是一名 Python 开发者，喜欢简洁的回答）")
            c1, c2 = st.columns(2)
            with c1:
                mem_cat = st.selectbox("分类", ["preference", "fact", "goal", "general"])
            with c2:
                mem_imp = st.slider("重要度", 1, 5, 3)
            if st.form_submit_button("➕ 添加记忆"):
                if mem_content.strip():
                    memory_store.add_memory(mem_content, category=mem_cat, importance=mem_imp)
                    st.success("已添加记忆")
                    st.rerun()

        st.divider()
        memories = memory_store.list_memories()
        if not memories:
            st.info("暂无长期记忆，你可以在上方手动添加，或在对话中让 AI 帮你记住。")
        for mem in memories:
            m_l, m_r = st.columns([5, 1])
            with m_l:
                st.markdown(f"- **[{mem.category} · ★{mem.importance}]** {mem.content}")
            with m_r:
                if st.button("删", key=f"del_mem_{mem.id}"):
                    memory_store.delete_memory(mem.id)
                    st.rerun()


# ===== Tab 4: 工作区文件 =====
if tab_workspace is not None:
    with tab_workspace:
        st.subheader("📁 专属工作区文件")
        st.caption(f"工作区路径：`{WORKSPACE_DIR}`。AI 创建的笔记、报告、代码文件都会保存在这里。")

        ws_files = [
            str(p.relative_to(WORKSPACE_DIR)).replace("\\", "/")
            for p in sorted(WORKSPACE_DIR.rglob("*"))
            if p.is_file()
        ]
        if not ws_files:
            st.info("工作区暂无文件。你可以在对话中让 AI 帮你写一份笔记、计划或 Python 脚本并保存到工作区。")
        else:
            selected_file = st.selectbox("选择要查看的文件", options=ws_files)
            target_path = resolve_workspace_path(selected_file, WORKSPACE_DIR)
            raw_text = target_path.read_text(encoding="utf-8", errors="replace")
            col_dl, col_rm = st.columns([1, 1])
            with col_dl:
                st.download_button(
                    "⬇️ 下载文件",
                    data=raw_text,
                    file_name=target_path.name,
                    use_container_width=True,
                )
            with col_rm:
                if st.button("🗑️ 删除文件", use_container_width=True):
                    target_path.unlink(missing_ok=True)
                    st.rerun()
            st.code(raw_text, language=target_path.suffix.lstrip(".") or "markdown")
