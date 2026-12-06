"""智能体（Agent）工具定义与安全执行器。"""

from __future__ import annotations

import ast
import json
import math
import operator
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from config import WORKSPACE_DIR, ensure_directories
from knowledge_base import KnowledgeBase
from memory_store import MemoryStore

_BINARY_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "pow": pow,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "ceil": math.ceil,
    "floor": math.floor,
}

_SAFE_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


def safe_calculate(expression: str) -> float | int:
    """使用 AST 白名单安全求值数学表达式，禁止任意代码执行。"""
    tree = ast.parse(expression.strip(), mode="eval")

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name) and node.id in _SAFE_CONSTS:
            return _SAFE_CONSTS[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and isinstance(right, (int, float)) and abs(right) > 1000:
                raise ValueError("指数过大")
            return _BINARY_OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            func = _SAFE_FUNCS.get(node.func.id)
            if func is None:
                raise ValueError(f"不支持的函数: {node.func.id}")
            if node.keywords:
                raise ValueError("暂不支持关键字参数")
            args = [_eval(arg) for arg in node.args]
            return func(*args)
        raise ValueError("表达式包含不允许的语法")

    return _eval(tree)


def resolve_workspace_path(filename: str, workspace_dir: Path | None = None) -> Path:
    """将相对文件名解析到专属工作区目录内，防止路径穿越。"""
    ensure_directories()
    root = (workspace_dir or WORKSPACE_DIR).resolve()
    cleaned = filename.strip().lstrip("/\\")
    if not cleaned:
        raise ValueError("文件名不能为空")
    target = (root / cleaned).resolve()
    if target != root and root not in target.parents:
        raise ValueError("禁止访问工作区之外的路径")
    return target


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any]], str]

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """管理当前对话启用的工具及其执行追踪。"""

    def __init__(
        self,
        memory_store: MemoryStore,
        knowledge_base: KnowledgeBase,
        workspace_dir: Path | None = None,
        enable_kb: bool = True,
        enable_memory: bool = True,
        enable_workspace: bool = True,
        enable_python: bool = False,
    ) -> None:
        self.memory_store = memory_store
        self.knowledge_base = knowledge_base
        self.workspace_dir = (workspace_dir or WORKSPACE_DIR).resolve()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.collected_citations: list[dict[str, Any]] = []
        self._tools: dict[str, ToolSpec] = {}
        self._register_defaults(
            enable_kb=enable_kb,
            enable_memory=enable_memory,
            enable_workspace=enable_workspace,
            enable_python=enable_python,
        )

    def _register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def _register_defaults(
        self,
        *,
        enable_kb: bool,
        enable_memory: bool,
        enable_workspace: bool,
        enable_python: bool,
    ) -> None:
        self._register(
            ToolSpec(
                name="get_current_time",
                description="获取当前本地日期、时间和星期。",
                parameters={"type": "object", "properties": {}, "required": []},
                handler=self._tool_get_current_time,
            )
        )
        self._register(
            ToolSpec(
                name="calculate",
                description="计算精确的数学表达式（支持四则运算、幂运算及常用数学函数如 sqrt, sin, cos, log, round）。",
                parameters={
                    "type": "object",
                    "properties": {
                        "expression": {
                            "type": "string",
                            "description": "数学表达式，例如 'sqrt(144) + 3.5 * 2'",
                        }
                    },
                    "required": ["expression"],
                },
                handler=self._tool_calculate,
            )
        )

        if enable_kb:
            self._register(
                ToolSpec(
                    name="search_knowledge_base",
                    description="检索用户上传的个人知识库文档和笔记，查找与问题相关的段落。",
                    parameters={
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "检索关键词或自然语言问题"},
                            "top_k": {
                                "type": "integer",
                                "description": "返回的最相关片段数量，默认为 4",
                            },
                        },
                        "required": ["query"],
                    },
                    handler=self._tool_search_kb,
                )
            )

        if enable_memory:
            self._register(
                ToolSpec(
                    name="save_memory",
                    description="将用户的个人偏好、身份信息、重要事实或长期目标保存到长期记忆中。",
                    parameters={
                        "type": "object",
                        "properties": {
                            "content": {"type": "string", "description": "要记住的简洁事实描述"},
                            "category": {
                                "type": "string",
                                "enum": ["preference", "fact", "goal", "general"],
                                "description": "记忆分类",
                            },
                            "importance": {
                                "type": "integer",
                                "description": "重要程度 1 到 5，默认为 3",
                            },
                        },
                        "required": ["content"],
                    },
                    handler=self._tool_save_memory,
                )
            )
            self._register(
                ToolSpec(
                    name="search_memories",
                    description="根据关键词检索用户的长期记忆记录。",
                    parameters={
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "要查找的记忆关键词，留空则返回重要记忆列表"}
                        },
                        "required": ["query"],
                    },
                    handler=self._tool_search_memories,
                )
            )

        if enable_workspace:
            self._register(
                ToolSpec(
                    name="list_workspace_files",
                    description="列出专属工作区文件夹中的所有文件。",
                    parameters={"type": "object", "properties": {}, "required": []},
                    handler=self._tool_list_workspace,
                )
            )
            self._register(
                ToolSpec(
                    name="read_workspace_file",
                    description="读取专属工作区中指定文件的内容。",
                    parameters={
                        "type": "object",
                        "properties": {
                            "filename": {"type": "string", "description": "工作区内的相对路径或文件名"}
                        },
                        "required": ["filename"],
                    },
                    handler=self._tool_read_workspace,
                )
            )
            self._register(
                ToolSpec(
                    name="write_workspace_file",
                    description="在专属工作区中创建或覆盖写入文件（如笔记、报告、代码脚本等）。",
                    parameters={
                        "type": "object",
                        "properties": {
                            "filename": {"type": "string", "description": "目标文件名，如 notes/todo.md"},
                            "content": {"type": "string", "description": "要写入的完整文本内容"},
                        },
                        "required": ["filename", "content"],
                    },
                    handler=self._tool_write_workspace,
                )
            )

        if enable_python:
            self._register(
                ToolSpec(
                    name="run_python_snippet",
                    description="在工作区目录中运行一段 Python 代码并返回标准输出和错误信息（超时 10 秒）。",
                    parameters={
                        "type": "object",
                        "properties": {
                            "code": {"type": "string", "description": "要执行的 Python 代码"}
                        },
                        "required": ["code"],
                    },
                    handler=self._tool_run_python,
                )
            )

    def get_openai_tools(self) -> list[dict[str, Any]]:
        return [spec.to_openai_schema() for spec in self._tools.values()]

    def execute(self, name: str, arguments: dict[str, Any]) -> str:
        spec = self._tools.get(name)
        if spec is None:
            return json.dumps({"error": f"未知或未启用的工具: {name}"}, ensure_ascii=False)
        try:
            return spec.handler(arguments)
        except Exception as exc:
            return json.dumps({"error": f"工具执行失败: {exc}"}, ensure_ascii=False)

    # ---------- 工具具体实现 ----------

    def _tool_get_current_time(self, _: dict[str, Any]) -> str:
        now = datetime.now()
        weekdays = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
        return json.dumps(
            {
                "datetime": now.strftime("%Y-%m-%d %H:%M:%S"),
                "weekday": weekdays[now.weekday()],
            },
            ensure_ascii=False,
        )

    def _tool_calculate(self, args: dict[str, Any]) -> str:
        expr = str(args.get("expression", ""))
        result = safe_calculate(expr)
        return json.dumps({"expression": expr, "result": result}, ensure_ascii=False)

    def _tool_search_kb(self, args: dict[str, Any]) -> str:
        query = str(args.get("query", ""))
        top_k = max(1, min(8, int(args.get("top_k", 4) or 4)))
        hits = self.knowledge_base.search(query, top_k=top_k)
        if not hits:
            return json.dumps({"matches": [], "message": "知识库中未找到相关内容"}, ensure_ascii=False)

        payload = []
        for item in hits:
            entry = {
                "filename": item.filename,
                "chunk_index": item.chunk_index,
                "score": item.score,
                "content": item.content,
            }
            payload.append(entry)
            if not any(
                c["filename"] == entry["filename"] and c["chunk_index"] == entry["chunk_index"]
                for c in self.collected_citations
            ):
                self.collected_citations.append(entry)
        return json.dumps({"matches": payload}, ensure_ascii=False)

    def _tool_save_memory(self, args: dict[str, Any]) -> str:
        content = str(args.get("content", ""))
        category = str(args.get("category", "general") or "general")
        importance = int(args.get("importance", 3) or 3)
        saved = self.memory_store.add_memory(content=content, category=category, importance=importance)
        return json.dumps(
            {"status": "saved", "id": saved.id, "content": saved.content, "category": saved.category},
            ensure_ascii=False,
        )

    def _tool_search_memories(self, args: dict[str, Any]) -> str:
        query = str(args.get("query", ""))
        items = self.memory_store.search_memories(query, limit=10)
        return json.dumps(
            {
                "memories": [
                    {
                        "id": m.id,
                        "category": m.category,
                        "importance": m.importance,
                        "content": m.content,
                    }
                    for m in items
                ]
            },
            ensure_ascii=False,
        )

    def _tool_list_workspace(self, _: dict[str, Any]) -> str:
        files = [
            str(p.relative_to(self.workspace_dir)).replace("\\", "/")
            for p in sorted(self.workspace_dir.rglob("*"))
            if p.is_file()
        ]
        return json.dumps({"files": files}, ensure_ascii=False)

    def _tool_read_workspace(self, args: dict[str, Any]) -> str:
        target = resolve_workspace_path(str(args.get("filename", "")), self.workspace_dir)
        if not target.exists() or not target.is_file():
            return json.dumps({"error": "文件不存在"}, ensure_ascii=False)
        content = target.read_text(encoding="utf-8", errors="replace")
        if len(content) > 12000:
            content = content[:12000] + "\n...[内容过长已截断]"
        return json.dumps({"filename": target.name, "content": content}, ensure_ascii=False)

    def _tool_write_workspace(self, args: dict[str, Any]) -> str:
        target = resolve_workspace_path(str(args.get("filename", "")), self.workspace_dir)
        content = str(args.get("content", ""))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        rel = str(target.relative_to(self.workspace_dir)).replace("\\", "/")
        return json.dumps({"status": "written", "filename": rel, "bytes": len(content.encode("utf-8"))}, ensure_ascii=False)

    def _tool_run_python(self, args: dict[str, Any]) -> str:
        code = str(args.get("code", ""))
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(self.workspace_dir),
            capture_output=True,
            text=True,
            timeout=10,
            encoding="utf-8",
            errors="replace",
        )
        return json.dumps(
            {
                "returncode": proc.returncode,
                "stdout": proc.stdout[:4000],
                "stderr": proc.stderr[:2000],
            },
            ensure_ascii=False,
        )
