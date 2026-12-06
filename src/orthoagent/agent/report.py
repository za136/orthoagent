"""The agent's output contract: a structured report whose every number cites a tool call."""

from __future__ import annotations

import json
import re

from pydantic import BaseModel, Field, ValidationError


class Finding(BaseModel):
    region: str = Field(description="Anatomical region or 'unspecified'.")
    fracture_present: bool
    probability: float | None = Field(None, description="Copied from detect_fracture.")
    angulation_deg: float | None = Field(None, description="Copied from measure_angulation.")
    evidence: list[str] = Field(description="call_ids of the tool results this finding uses.")


class FractureReport(BaseModel):
    case_id: str
    findings: list[Finding]
    impression: str = Field(description="One or two plain sentences. Numbers only from tools.")


_JSON_BLOCK = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def parse_report(text: str | None) -> FractureReport | None:
    """Extract a FractureReport from model text: a ```json block, or the outermost {...}."""
    if not text:
        return None
    candidates = [m.group(1) for m in _JSON_BLOCK.finditer(text)]
    if "{" in text and "}" in text:
        candidates.append(text[text.index("{") : text.rindex("}") + 1])
    for c in candidates:
        try:
            return FractureReport.model_validate(json.loads(c))
        except (json.JSONDecodeError, ValidationError):
            continue
    return None
