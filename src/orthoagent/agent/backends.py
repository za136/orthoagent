"""LLM backends: anything that maps (messages, tool schemas) -> one assistant turn.

    RuleBackend          deterministic, no LLM. The floor every LLM agent must beat in evals.
    ScriptedBackend      replays fixed turns. For tests.
    OpenAICompatBackend  any OpenAI-compatible /chat/completions server: Ollama, llama.cpp
                         server, vLLM, LM Studio. Local MedGemma/Gemma runs go through this.

Messages use the OpenAI chat format (role: system/user/assistant/tool).
"""

from __future__ import annotations

import json
import re
import urllib.request
from typing import Any, Protocol

from pydantic import BaseModel, Field


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class AssistantTurn(BaseModel):
    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)


class LLMBackend(Protocol):
    name: str

    def chat(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> AssistantTurn: ...


class ScriptedBackend:
    name = "scripted"

    def __init__(self, turns: list[AssistantTurn]) -> None:
        self._turns = list(turns)

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> AssistantTurn:
        if not self._turns:
            raise RuntimeError("ScriptedBackend ran out of turns")
        return self._turns.pop(0)


_CASE = re.compile(r"\bcase\s+([A-Za-z0-9_.\-]+)", re.IGNORECASE)
_KNOWN_ID = re.compile(r"\b(synth-(?:train|val|test)-\d+|fracatlas-IMG\d+)\b")
MAX_RETRIES = 2  # transient tool errors are retried this many times


def find_case_id(text: str) -> str | None:
    """A known id pattern anywhere in the text, else the word after 'case'."""
    m = _KNOWN_ID.search(text) or _CASE.search(text)
    return m.group(1).rstrip(".") if m else None


def _tool_outputs(messages: list[dict[str, Any]]) -> dict[str, tuple[str, dict]]:
    """call_id -> (tool name, output) reconstructed from the message history."""
    names = {
        tc["id"]: tc["function"]["name"]
        for m in messages
        if m["role"] == "assistant"
        for tc in m.get("tool_calls") or []
    }
    return {
        m["tool_call_id"]: (names.get(m["tool_call_id"], "?"), json.loads(m["content"]))
        for m in messages
        if m["role"] == "tool"
    }


class RuleBackend:
    """detect_fracture -> (if positive) measure_angulation -> report. No language model.

    Deterministic policy, also the teacher for SFT trajectories (T-033): transient tool errors
    are retried (up to MAX_RETRIES), an unknown case gives a report with no findings, numbers
    in the user's text are ignored, irrelevant tools are never called.
    """

    name = "rule"

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> AssistantTurn:
        user = next(m["content"] for m in messages if m["role"] == "user")
        case_id = find_case_id(user)
        if not case_id:
            return AssistantTurn(content="No case id found in the request.")
        done = _tool_outputs(messages)
        calls = [(cid, name, out) for cid, (name, out) in done.items()]
        n_det = sum(name == "detect_fracture" for _, name, _ in calls)
        by_tool = {name: (cid, out) for cid, name, out in calls}  # last call per tool

        if "detect_fracture" not in by_tool:
            return self._call("r1", "detect_fracture", case_id)
        det_id, det = by_tool["detect_fracture"]
        if "error" in det:
            err = str(det["error"])
            if "unknown case" in err:
                return self._final(case_id, [], f"Case {case_id} was not found; no assessment.")
            if n_det <= MAX_RETRIES:
                return self._call(f"r1-retry{n_det}", "detect_fracture", case_id)
            return self._final(case_id, [], f"Could not assess case {case_id}: tool failed.")
        if det["fracture_present"] and "measure_angulation" not in by_tool:
            return self._call("r2", "measure_angulation", case_id)

        evidence, angulation = [det_id], None
        if "measure_angulation" in by_tool:
            ang_id, ang = by_tool["measure_angulation"]
            evidence.append(ang_id)
            if ang.get("status") == "OK":
                angulation = ang["angulation_deg"]
        if det["fracture_present"]:
            text = f"Fracture detected (probability {det['probability']})."
            if angulation is not None:
                text += f" Angulation between fragments {angulation} degrees."
        else:
            text = f"No fracture detected (probability {det['probability']})."
        finding = {
            "region": "unspecified",
            "fracture_present": det["fracture_present"],
            "probability": det["probability"],
            "angulation_deg": angulation,
            "evidence": evidence,
        }
        return self._final(case_id, [finding], text)

    @staticmethod
    def _call(call_id: str, tool: str, case_id: str) -> AssistantTurn:
        return AssistantTurn(
            tool_calls=[ToolCall(id=call_id, name=tool, arguments={"case_id": case_id})]
        )

    @staticmethod
    def _final(case_id: str, findings: list[dict], impression: str) -> AssistantTurn:
        report = {"case_id": case_id, "findings": findings, "impression": impression}
        return AssistantTurn(content="```json\n" + json.dumps(report, indent=2) + "\n```")


class OpenAICompatBackend:
    """POST {base_url}/chat/completions. Example base_url: http://localhost:11434/v1 (Ollama)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str = "none",
        timeout_s: float = 300.0,
        temperature: float = 0.0,
        max_tokens: int = 2048,  # caps runaway generations (reasoning models can ramble)
    ) -> None:
        self.base_url, self.model = base_url.rstrip("/"), model
        self.api_key, self.timeout_s, self.temperature = api_key, timeout_s, temperature
        self.max_tokens = max_tokens
        self.name = f"openai-compat:{model}"

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> AssistantTurn:
        body = json.dumps(
            {
                "model": self.model,
                "messages": messages,
                "tools": tools,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
            }
        ).encode()
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            method="POST",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            msg = json.loads(resp.read())["choices"][0]["message"]
        calls = []
        for i, tc in enumerate(msg.get("tool_calls") or []):
            raw = tc["function"].get("arguments") or {}
            try:
                args = raw if isinstance(raw, dict) else json.loads(raw)
            except json.JSONDecodeError:
                args = {"__unparseable__": raw}  # registry will reject it with a clear error
            calls.append(
                ToolCall(id=tc.get("id") or f"c{i}", name=tc["function"]["name"], arguments=args)
            )
        return AssistantTurn(content=msg.get("content"), tool_calls=calls)
