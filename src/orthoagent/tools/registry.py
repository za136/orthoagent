"""Tool registry: typed tools with JSON schemas that any tool-calling LLM understands.

A Tool = name + description + pydantic params model + pure-ish function returning a JSON dict.
schemas() emits the OpenAI "function" format, accepted by Ollama, llama.cpp server, vLLM,
LiteRT-LM and the Gemma/MedGemma chat templates. call() validates arguments, never raises,
and gives every call an id so a report can cite exactly which tool output a number came from.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError


class ToolResult(BaseModel):
    call_id: str
    tool: str
    args: dict[str, Any]
    ok: bool
    output: dict[str, Any] | None = None
    error: str | None = None

    def for_llm(self) -> dict[str, Any]:
        """What the model sees as the tool message content."""
        return self.output if self.ok and self.output is not None else {"error": self.error}


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    params: type[BaseModel]
    fn: Callable[[Any], dict[str, Any]]

    def schema(self) -> dict[str, Any]:
        params = self.params.model_json_schema()
        params.pop("title", None)
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": params},
        }


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}
        self._counter = 0

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"tool {tool.name!r} already registered")
        self._tools[tool.name] = tool

    def names(self) -> list[str]:
        return sorted(self._tools)

    def schemas(self) -> list[dict[str, Any]]:
        return [self._tools[n].schema() for n in self.names()]

    def call(self, name: str, args: dict[str, Any], call_id: str | None = None) -> ToolResult:
        self._counter += 1
        cid = call_id or f"call_{self._counter}"
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(
                call_id=cid,
                tool=name,
                args=args,
                ok=False,
                error=f"unknown tool {name!r}; available: {self.names()}",
            )
        try:
            params = tool.params.model_validate(args)
        except ValidationError as e:
            return ToolResult(
                call_id=cid,
                tool=name,
                args=args,
                ok=False,
                error=f"invalid arguments: {e.errors(include_url=False)}",
            )
        try:
            out = tool.fn(params)
        except Exception as e:  # tools must not crash the agent loop
            return ToolResult(
                call_id=cid, tool=name, args=args, ok=False, error=f"{type(e).__name__}: {e}"
            )
        return ToolResult(call_id=cid, tool=name, args=args, ok=True, output=out)


def merge_registries(*regs: ToolRegistry) -> ToolRegistry:
    """One registry offering every tool of `regs` (T-046: one agent for several modules).
    Duplicate tool names are an error, never a silent override."""
    out = ToolRegistry()
    for reg in regs:
        for name in reg.names():
            out.register(reg._tools[name])
    return out
