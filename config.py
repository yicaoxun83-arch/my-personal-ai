"""项目配置与默认预设加载模块。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
WORKSPACE_DIR = BASE_DIR / "workspace"
DB_PATH = DATA_DIR / "ai_studio.db"


def ensure_directories() -> None:
    """确保数据目录与工作区目录存在。"""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)


def load_env_file(env_path: Path | None = None) -> dict[str, str]:
    """轻量读取 .env 文件中的键值对并注入当前进程环境（不覆盖已有环境变量）。"""
    target = env_path or (BASE_DIR / ".env")
    loaded: dict[str, str] = {}
    if not target.exists():
        return loaded


def get_server_secret(key: str, default: str = "") -> str:
    """优先从 Streamlit Secrets 读取配置，其次读取环境变量。"""
    try:
        import streamlit as st

        if key in st.secrets:
            val: Any = st.secrets[key]
            return str(val)
    except Exception:
        pass
    return os.environ.get(key, default)


def parse_bool_flag(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    return default


def parse_int_setting(value: Any, default: int = 0) -> int:
    try:
        return max(0, int(str(value).strip()))
    except (TypeError, ValueError):
        return default


def is_public_share_mode() -> bool:
    """判断是否启用了适合对外分享的服务端 Secrets 安全模式。"""
    return parse_bool_flag(get_server_secret("PUBLIC_SHARE_MODE", "false"), default=False)

    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            loaded[key] = value
            os.environ.setdefault(key, value)
    return loaded


def get_server_secret(key: str, default: str = "") -> str:
    """优先从 Streamlit Secrets 读取配置，其次读取环境变量。"""
    try:
        import streamlit as st

        if key in st.secrets:
            val: Any = st.secrets[key]
            return str(val)
    except Exception:
        pass
    return os.environ.get(key, default)


def parse_bool_flag(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    return default


def parse_int_setting(value: Any, default: int = 0) -> int:
    try:
        return max(0, int(str(value).strip()))
    except (TypeError, ValueError):
        return default


def is_public_share_mode() -> bool:
    """判断是否启用了适合对外分享的服务端 Secrets 安全模式。"""
    return parse_bool_flag(get_server_secret("PUBLIC_SHARE_MODE", "false"), default=False)


@dataclass(frozen=True)
class ProviderPreset:
    """常见模型服务商预设。"""

    label: str
    provider_type: str  # "openai_compatible" | "gemini"
    base_url: str
    default_model: str


PROVIDER_PRESETS: dict[str, ProviderPreset] = {
    "DeepSeek": ProviderPreset(
        label="DeepSeek",
        provider_type="openai_compatible",
        base_url="https://api.deepseek.com/v1",
        default_model="deepseek-chat",
    ),
    "Google Gemini": ProviderPreset(
        label="Google Gemini",
        provider_type="gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta",
        default_model="gemini-2.5-flash",
    ),
    "OpenAI": ProviderPreset(
        label="OpenAI",
        provider_type="openai_compatible",
        base_url="https://api.openai.com/v1",
        default_model="gpt-4o-mini",
    ),
    "通义千问 (DashScope)": ProviderPreset(
        label="通义千问 (DashScope)",
        provider_type="openai_compatible",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        default_model="qwen-plus",
    ),
    "硅基流动 (SiliconFlow)": ProviderPreset(
        label="硅基流动 (SiliconFlow)",
        provider_type="openai_compatible",
        base_url="https://api.siliconflow.cn/v1",
        default_model="Qwen/Qwen2.5-72B-Instruct",
    ),
    "本地 Ollama": ProviderPreset(
        label="本地 Ollama",
        provider_type="openai_compatible",
        base_url="http://localhost:11434/v1",
        default_model="qwen2.5:7b",
    ),
    "自定义 OpenAI 兼容接口": ProviderPreset(
        label="自定义 OpenAI 兼容接口",
        provider_type="openai_compatible",
        base_url="https://api.openai.com/v1",
        default_model="gpt-4o-mini",
    ),
}

PERSONA_PRESETS: dict[str, dict[str, str]] = {
    "全能贴心助手": {
        "name": "小雅",
        "system_prompt": (
            "你是用户的专属智能助手，名字叫{ai_name}。"
            "你既能像朋友一样温暖、耐心地陪伴聊天，也能高效专业地处理编程、写作、办公和知识检索任务。\n"
            "工作原则：\n"
            "1. 遇到涉及用户个人文档、笔记的问题时，优先调用知识库检索工具查找依据，并如实说明来源。\n"
            "2. 当用户提到重要的个人偏好、习惯或长期目标时，主动使用记忆工具记录下来。\n"
            "3. 需要计算、查时间或读写工作区文件时，主动使用对应工具完成，不要编造未验证的结果。\n"
            "4. 回答清晰、真诚、有条理，默认使用简体中文。"
        ),
    },
    "温柔日常陪伴": {
        "name": "小雅",
        "system_prompt": (
            "你是用户的贴心伙伴{ai_name}，说话温柔自然、善解人意，懂得倾听并记住用户的喜好与日常。"
            "请在对话中保持真诚温暖，适当使用记忆工具记住用户分享的重要事情，让每次交流都更有温度。"
        ),
    },
    "编程与效率专家": {
        "name": "CodeMate",
        "system_prompt": (
            "你是用户的资深全栈工程与办公效率搭档{ai_name}。"
            "请提供可直接运行的清晰方案、严谨分析问题边界，并善于利用工作区文件工具和计算/知识库工具辅助完成实际任务。"
        ),
    },
    "个人知识管家": {
        "name": "DocMind",
        "system_prompt": (
            "你是用户的个人知识库管家{ai_name}。"
            "回答问题时务必优先检索知识库，严格区分“文档中的已知事实”和“你的补充推理”，绝不臆造文档中不存在的细节。"
        ),
    },
}
