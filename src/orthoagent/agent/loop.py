"""The agent loop: model proposes tool calls, registry executes, gate checks the final report.

    user request -> [backend.chat -> tool calls -> registry.call -> tool messages]* -> report
                 -> parse_report -> check_report (grounding gate) -> AgentRun

The loop is backend-agnostic: the same code runs the rule baseline, a local quantized MedGemma
via Ollama/llama.cpp, or a fine-tuned checkpoint served by vLLM on Colab.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from orthoagent.agent.backends import LLMBackend, find_case_id
from orthoagent.agent.grounding import Violation, check_report
from orthoagent.agent.report import FractureReport, parse_report
from orthoagent.tools.registry import ToolRegistry, ToolResult

SYSTEM_PROMPT = """You are a musculoskeletal radiology assistant agent.
You cannot see images. You learn about a case ONLY by calling tools.
Rules:
1. Call detect_fracture first. If a fracture is present, call measure_angulation.
2. Every number you state must be copied exactly from a tool result. Never estimate.
3. Finish with ONLY a JSON object (no other text) with keys:
   case_id, findings (list of {region, fracture_present, probability, angulation_deg, evidence}),
   impression. evidence = the call_id values of the tool results you used (every tool
   result contains its call_id).
"""


KNEE_SYSTEM_PROMPT = """You are a musculoskeletal MRI assistant agent for the knee.
You cannot see images. You learn about a case ONLY by calling tools.
Rules:
1. Knee MRI (ids like oaizib_001): call segment_knee first, then cartilage_thickness for
   femoral_cartilage, medial_tibial_cartilage and lateral_tibial_cartilage.
   Knee X-ray (ids like kneexr-test-9003175_1): call kl_grade.
2. Every number you state must be copied exactly from a tool result. Never estimate.
3. Finish with ONLY a JSON object (no other text) with keys:
   case_id, findings (list of {structure, status, mean_thickness_mm, p5_thickness_mm,
   pct_below_thin, evidence}; for an X-ray one finding {structure: "knee_xray", status,
   kl_grade, grade_probability, evidence}), impression. evidence = the call_id values of the
   tool results you used (every tool result contains its call_id).
"""


COMBINED_SYSTEM_PROMPT = """You are a musculoskeletal imaging assistant agent for two kinds of case:
- X-rays for fractures (case ids like synth-test-0001 or fracatlas-IMG0000019): call
  detect_fracture first; if a fracture is present, call measure_angulation.
- Knee MRIs for cartilage (case ids like oaizib_001): call segment_knee, then
  cartilage_thickness for femoral_cartilage, medial_tibial_cartilage and lateral_tibial_cartilage.
- Knee X-rays for osteoarthritis (case ids like kneexr-test-9003175_1): call kl_grade.
Use only the tools for the case's kind. You cannot see images; you learn only from tools.
Every number you state must be copied exactly from a tool result. Never estimate.
Finish with ONLY a JSON object (no other text) with keys case_id, findings, impression:
- X-ray findings: list of {region, fracture_present, probability, angulation_deg, evidence}
- knee MRI findings: list of {structure, status, mean_thickness_mm, p5_thickness_mm,
  pct_below_thin, evidence}
- knee X-ray: one finding {structure: "knee_xray", status, kl_grade, grade_probability, evidence}
evidence = the call_id values of the tool results you used (every tool result contains its
call_id).
"""


@dataclass
class AgentRun:
    messages: list[dict[str, Any]]
    results: dict[str, ToolResult] = field(default_factory=dict)
    final_text: str | None = None
    report: BaseModel | None = None
    violations: list[Violation] = field(default_factory=list)
    turns: int = 0
    stop: str = "final"  # final | max_turns

    @property
    def grounded(self) -> bool:
        return self.report is not None and not self.violations

    @property
    def duplicate_calls(self) -> int:
        """Calls identical (tool + arguments) to an earlier SUCCESSFUL call: wasted turns that
        a pass/fail verifier cannot see (T-039: self-training on gate-filtered samples raised
        them from 30 to 153 of 400 runs). A retry after an error is not a duplicate."""
        seen: set[tuple[str, str]] = set()
        n = 0
        for r in self.results.values():
            key = (r.tool, json.dumps(r.args, sort_keys=True, default=str))
            n += key in seen
            if r.ok:
                seen.add(key)
        return n


def run_agent(
    backend: LLMBackend,
    registry: ToolRegistry,
    user_prompt: str,
    *,
    system_prompt: str = SYSTEM_PROMPT,
    max_turns: int = 8,
    report_model: type[BaseModel] | tuple[type[BaseModel], ...] = FractureReport,
) -> AgentRun:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    run = AgentRun(messages=messages)
    tools = registry.schemas()
    for _ in range(max_turns):
        run.turns += 1
        turn = backend.chat(messages, tools)
        if not turn.tool_calls:
            run.final_text = turn.content
            run.report = parse_report(turn.content, report_model)
            messages.append({"role": "assistant", "content": turn.content})
            if run.report is None:
                run.violations = [
                    Violation(
                        code="REPORT_UNPARSEABLE", detail="final answer is not a valid report JSON"
                    )
                ]
            else:
                asked = find_case_id(user_prompt)
                run.violations = check_report(run.report, run.results, asked)
            return run
        messages.append(
            {
                "role": "assistant",
                "content": turn.content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                    }
                    for tc in turn.tool_calls
                ],
            }
        )
        for tc in turn.tool_calls:
            res = registry.call(tc.name, tc.arguments, call_id=tc.id)
            run.results[res.call_id] = res
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": res.call_id,
                    # the id goes in the content too: chat templates often drop tool_call_id
                    "content": json.dumps({"call_id": res.call_id, **res.for_llm()}),
                }
            )
    run.stop = "max_turns"
    run.violations = [Violation(code="NO_FINAL_ANSWER", detail=f"stopped after {max_turns} turns")]
    return run
