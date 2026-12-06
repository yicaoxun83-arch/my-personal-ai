"""多模型客户端与智能体（Agent）多轮工具调用引擎。"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

import httpx

from agent_tools import ToolRegistry


@dataclass
class LLMConfig:
    provider_type: str  # "openai_compatible" | "gemini"
    base_url: str
    api_key: str
    model: str
    temperature: float = 0.7


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    thought_signature: str | None = None


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)


@dataclass
class AgentTurnResult:
    answer: str
    tool_traces: list[dict[str, Any]]
    citations: list[dict[str, Any]]


def _parse_json_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {"value": parsed}
        except json.JSONDecodeError:
            return {"raw": raw}
    return {}


def _extract_http_error(resp: httpx.Response) -> str:
    try:
        data = resp.json()
        if isinstance(data, dict) and "error" in data:
            err = data["error"]
            if isinstance(err, dict):
                return f"HTTP {resp.status_code}: {err.get('message', err)}"
            return f"HTTP {resp.status_code}: {err}"
    except Exception:
        pass
    return f"HTTP {resp.status_code}: {resp.text[:300]}"


# ---------- OpenAI 兼容协议 ----------


def _openai_chat_completion(
    config: LLMConfig,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> LLMResponse:
    url = config.base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if config.api_key:
        headers["Authorization"] = f"Bearer {config.api_key}"

    payload: dict[str, Any] = {
        "model": config.model,
        "messages": messages,
        "temperature": config.temperature,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    with httpx.Client(timeout=90.0) as client:
        resp = client.post(url, headers=headers, json=payload)
    if resp.status_code >= 400:
        raise RuntimeError(_extract_http_error(resp))

    data = resp.json()
    choice = data["choices"][0]
    message = choice["message"]
    content = message.get("content") or ""
    parsed_calls: list[ToolCall] = []
    for tc in message.get("tool_calls") or []:
        func = tc.get("function") or {}
        parsed_calls.append(
            ToolCall(
                id=tc.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                name=func.get("name", ""),
                arguments=_parse_json_args(func.get("arguments")),
            )
        )
    return LLMResponse(content=content, tool_calls=parsed_calls)


def _openai_stream_chat(
    config: LLMConfig,
    messages: list[dict[str, Any]],
) -> Iterator[str]:
    url = config.base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if config.api_key:
        headers["Authorization"] = f"Bearer {config.api_key}"

    payload = {
        "model": config.model,
        "messages": messages,
        "temperature": config.temperature,
        "stream": True,
    }

    with httpx.Client(timeout=90.0) as client:
        with client.stream("POST", url, headers=headers, json=payload) as resp:
            if resp.status_code >= 400:
                resp.read()
                raise RuntimeError(_extract_http_error(resp))
            for line in resp.iter_lines():
                if not line or not line.startswith("data:"):
                    continue
                chunk_str = line[5:].strip()
                if chunk_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(chunk_str)
                except json.JSONDecodeError:
                    continue
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                piece = delta.get("content")
                if piece:
                    yield piece


# ---------- Google Gemini 原生 REST 协议 ----------


def _to_gemini_payload(
    config: LLMConfig,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    system_parts: list[dict[str, str]] = []
    contents: list[dict[str, Any]] = []
    tool_id_to_name: dict[str, str] = {}

    for msg in messages:
        role = msg.get("role", "user")
        if role == "system":
            text = str(msg.get("content") or "").strip()
            if text:
                system_parts.append({"text": text})
            continue

        if role == "assistant":
            parts: list[dict[str, Any]] = []
            text = str(msg.get("content") or "")
            if text:
                parts.append({"text": text})
            for tc in msg.get("tool_calls") or []:
                func = tc.get("function") or {}
                tc_id = tc.get("id", "")
                tc_name = func.get("name", "")
                if tc_id and tc_name:
                    tool_id_to_name[tc_id] = tc_name
                part: dict[str, Any] = {
                    "functionCall": {
                        "name": tc_name,
                        "args": _parse_json_args(func.get("arguments")),
                    }
                }
                if tc.get("thought_signature"):
                    part["thoughtSignature"] = tc["thought_signature"]
                parts.append(part)
            if parts:
                contents.append({"role": "model", "parts": parts})
            continue

        if role == "tool":
            tc_id = msg.get("tool_call_id", "")
            tc_name = msg.get("name") or tool_id_to_name.get(tc_id, "tool")
            raw_content = str(msg.get("content") or "")
            try:
                resp_obj = json.loads(raw_content)
                if not isinstance(resp_obj, dict):
                    resp_obj = {"result": resp_obj}
            except json.JSONDecodeError:
                resp_obj = {"result": raw_content}
            contents.append(
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "name": tc_name,
                                "response": resp_obj,
                            }
                        }
                    ],
                }
            )
            continue

        text = str(msg.get("content") or "")
        contents.append({"role": "user", "parts": [{"text": text}]})

    payload: dict[str, Any] = {
        "contents": contents,
        "generationConfig": {"temperature": config.temperature},
    }
    if system_parts:
        payload["systemInstruction"] = {"parts": system_parts}
    if tools:
        declarations = [
            {
                "name": t["function"]["name"],
                "description": t["function"].get("description", ""),
                "parameters": t["function"].get("parameters", {"type": "object", "properties": {}}),
            }
            for t in tools
        ]
        payload["tools"] = [{"functionDeclarations": declarations}]
    return payload


def _gemini_chat_completion(
    config: LLMConfig,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> LLMResponse:
    base = config.base_url.rstrip("/") or "https://generativelanguage.googleapis.com/v1beta"
    url = f"{base}/models/{config.model}:generateContent"
    headers = {"Content-Type": "application/json", "x-goog-api-key": config.api_key}
    payload = _to_gemini_payload(config, messages, tools)

    with httpx.Client(timeout=90.0) as client:
        resp = client.post(url, headers=headers, json=payload)
    if resp.status_code >= 400:
        raise RuntimeError(_extract_http_error(resp))

    data = resp.json()
    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError("Gemini 未返回有效内容")
    parts = (candidates[0].get("content") or {}).get("parts") or []

    texts: list[str] = []
    tool_calls: list[ToolCall] = []
    for part in parts:
        if "text" in part and part["text"]:
            texts.append(part["text"])
        if "functionCall" in part:
            fc = part["functionCall"]
            tool_calls.append(
                ToolCall(
                    id=f"gemini_{uuid.uuid4().hex[:8]}",
                    name=fc.get("name", ""),
                    arguments=_parse_json_args(fc.get("args")),
                    thought_signature=part.get("thoughtSignature"),
                )
            )
    return LLMResponse(content="\n".join(texts).strip(), tool_calls=tool_calls)


def _gemini_stream_chat(config: LLMConfig, messages: list[dict[str, Any]]) -> Iterator[str]:
    base = config.base_url.rstrip("/") or "https://generativelanguage.googleapis.com/v1beta"
    url = f"{base}/models/{config.model}:streamGenerateContent?alt=sse"
    headers = {"Content-Type": "application/json", "x-goog-api-key": config.api_key}
    payload = _to_gemini_payload(config, messages, tools=None)

    with httpx.Client(timeout=90.0) as client:
        with client.stream("POST", url, headers=headers, json=payload) as resp:
            if resp.status_code >= 400:
                resp.read()
                raise RuntimeError(_extract_http_error(resp))
            for line in resp.iter_lines():
                if not line or not line.startswith("data:"):
                    continue
                chunk_str = line[5:].strip()
                try:
                    chunk = json.loads(chunk_str)
                except json.JSONDecodeError:
                    continue
                for cand in chunk.get("candidates") or []:
                    for part in (cand.get("content") or {}).get("parts") or []:
                        text = part.get("text")
                        if text:
                            yield text


# ---------- 统一对外接口 ----------


def chat_completion(
    config: LLMConfig,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> LLMResponse:
    if config.provider_type == "gemini":
        return _gemini_chat_completion(config, messages, tools)
    return _openai_chat_completion(config, messages, tools)


def stream_chat_completion(
    config: LLMConfig,
    messages: list[dict[str, Any]],
) -> Iterator[str]:
    if config.provider_type == "gemini":
        yield from _gemini_stream_chat(config, messages)
    else:
        yield from _openai_stream_chat(config, messages)


def test_connection(config: LLMConfig) -> str:
    """发送一条最小请求测试 API 连通性。"""
    resp = chat_completion(
        config,
        [{"role": "user", "content": "请只回复：连接成功"}],
        tools=None,
    )
    return resp.content.strip() or "连接成功（模型返回为空）"


def run_agent_turn(
    config: LLMConfig,
    messages: list[dict[str, Any]],
    tool_registry: ToolRegistry,
    max_steps: int = 6,
    on_tool_step: Callable[[dict[str, Any]], None] | None = None,
) -> AgentTurnResult:
    """执行包含多轮工具调用的智能体对话回合。"""
    working_messages = list(messages)
    tools = tool_registry.get_openai_tools()
    traces: list[dict[str, Any]] = []

    for _ in range(max_steps):
        response = chat_completion(config, working_messages, tools=tools if tools else None)
        if not response.tool_calls:
            return AgentTurnResult(
                answer=response.content.strip() or "（模型未返回文本内容）",
                tool_traces=traces,
                citations=tool_registry.collected_citations,
            )

        assistant_tool_calls = []
        for tc in response.tool_calls:
            tc_dict: dict[str, Any] = {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                },
            }
            if tc.thought_signature:
                tc_dict["thought_signature"] = tc.thought_signature
            assistant_tool_calls.append(tc_dict)

        working_messages.append(
            {
                "role": "assistant",
                "content": response.content,
                "tool_calls": assistant_tool_calls,
            }
        )

        for tc in response.tool_calls:
            result_str = tool_registry.execute(tc.name, tc.arguments)
            trace = {
                "tool": tc.name,
                "arguments": tc.arguments,
                "result": result_str[:1200],
            }
            traces.append(trace)
            if on_tool_step:
                on_tool_step(trace)

            working_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tc.name,
                    "content": result_str,
                }
            )

    # 若达到最大工具轮次，做一次不带工具的最终总结
    final_resp = chat_completion(config, working_messages, tools=None)
    return AgentTurnResult(
        answer=final_resp.content.strip() or "已达到最大工具调用步数，请查看工具执行记录。",
        tool_traces=traces,
        citations=tool_registry.collected_citations,
    )
