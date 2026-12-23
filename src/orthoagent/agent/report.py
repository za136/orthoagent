"""The agents' output contracts: structured reports whose every number cites a tool call.

FractureReport (Module A, X-ray), KneeReport (Module B, MRI) and FaceReport (Module F, photos)
share the shape the grounding gate relies on: case_id, findings (each with `evidence` =
call_ids), impression.

json_schema_extra tells the gate (grounding.py) where a field's value has to come from:

    "from"    the tool output keys it copies
    "about"   this field says what the finding is about, so the other fields come from the output
              about that. It maps a word to the key its tool returns ("knee_xray" -> grade); any
              other word must stand in the output itself, under the "from" keys
    "place"   free text that names a body part: a cited output must name or measure it too
"""

from __future__ import annotations

import json
import re
from typing import TypeVar

from pydantic import BaseModel, Field, ValidationError, field_validator


def _one_or_many(v):
    """D-017: a lone call_id string means a one-item list. Format slack, never content slack."""
    return [v] if isinstance(v, str) else v


class Finding(BaseModel):
    region: str = Field(
        description="Anatomical region or 'unspecified'.", json_schema_extra={"place": True}
    )
    fracture_present: bool
    probability: float | None = Field(
        None,
        description="Copied from detect_fracture.",
        json_schema_extra={"from": ["probability"]},
    )
    angulation_deg: float | None = Field(
        None,
        description="Copied from measure_angulation.",
        json_schema_extra={"from": ["angulation_deg"]},
    )
    evidence: list[str] = Field(description="call_ids of the tool results this finding uses.")

    _evidence_list = field_validator("evidence", mode="before")(_one_or_many)


class FractureReport(BaseModel):
    case_id: str
    findings: list[Finding]
    impression: str = Field(description="One or two plain sentences. Numbers only from tools.")


class KneeFinding(BaseModel):
    structure: str = Field(
        description="femoral_cartilage | medial_tibial_cartilage | lateral_tibial_cartilage | "
        "knee_xray (for a KL grade).",
        json_schema_extra={"from": ["structure"], "about": {"knee_xray": "grade"}},
    )
    status: str = Field(
        description="The tool's status: OK, NOT_FOUND, NO_BONE, ...",
        json_schema_extra={"from": ["status"]},
    )
    mean_thickness_mm: float | None = Field(
        None,
        description="Copied from cartilage_thickness.",
        json_schema_extra={"from": ["mean_mm"]},
    )
    p5_thickness_mm: float | None = Field(
        None, description="5th percentile, copied.", json_schema_extra={"from": ["p5_mm"]}
    )
    pct_below_thin: float | None = Field(
        None,
        description="% of points below the thin cut-off.",
        json_schema_extra={"from": ["pct_below_thin"]},
    )
    kl_grade: int | None = Field(
        None,
        description="Copied from kl_grade (knee X-ray).",
        json_schema_extra={"from": ["grade"]},
    )
    grade_probability: float | None = Field(
        None, description="Copied from kl_grade.", json_schema_extra={"from": ["probability"]}
    )
    evidence: list[str] = Field(description="call_ids of the tool results this finding uses.")

    _evidence_list = field_validator("evidence", mode="before")(_one_or_many)


class KneeReport(BaseModel):
    case_id: str
    findings: list[KneeFinding]
    impression: str = Field(description="One or two plain sentences. Numbers only from tools.")


def _copied(tool: str, key: str) -> dict:
    return {"description": f"Copied from {tool}.", "json_schema_extra": {"from": [key]}}


class FaceFinding(BaseModel):
    """One finding per tool: the jaw profile of a photo, or the sleep-apnea score."""

    kind: str = Field(
        description="jaw_profile | sleep_apnea",
        json_schema_extra={"about": {"jaw_profile": "jaw_pattern", "sleep_apnea": "nosas_score"}},
    )
    status: str = Field(
        description="The tool's status: OK, UNSUPPORTED_VIEW, MISSING_INPUT, ...",
        json_schema_extra={"from": ["status"]},
    )
    jaw_pattern: str | None = Field(
        None,
        description="CHIN_FORWARD | CHIN_BACK | WITHIN_USUAL_RANGE | UNKNOWN.",
        json_schema_extra={"from": ["jaw_pattern"]},
    )
    convexity_deg: float | None = Field(None, **_copied("measure_face_profile", "convexity_deg"))
    convexity_percentile: int | None = Field(
        None, **_copied("measure_face_profile", "convexity_percentile")
    )
    upper_lip_to_e_line_mm: float | None = Field(
        None, **_copied("measure_face_profile", "upper_lip_to_e_line_mm")
    )
    lower_lip_to_e_line_mm: float | None = Field(
        None, **_copied("measure_face_profile", "lower_lip_to_e_line_mm")
    )
    nasolabial_deg: float | None = Field(None, **_copied("measure_face_profile", "nasolabial_deg"))
    neck_deg: float | None = Field(None, **_copied("measure_face_profile", "neck_deg"))
    chin_offset_mm: float | None = Field(None, **_copied("measure_face_profile", "chin_offset_mm"))
    nosas_score: int | None = Field(None, **_copied("sleep_apnea_score", "nosas_score"))
    evidence: list[str] = Field(description="call_ids of the tool results this finding uses.")

    _evidence_list = field_validator("evidence", mode="before")(_one_or_many)


class FaceReport(BaseModel):
    case_id: str
    findings: list[FaceFinding]
    impression: str = Field(description="A few plain sentences. Numbers only from tools.")


R = TypeVar("R", bound=BaseModel)

_JSON_BLOCK = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
# Reasoning some servers leave in `content` (llama-server/Ollama usually split it off).
_THINK = re.compile(r"<(think|thinking|reasoning)>.*?</\1>", re.DOTALL | re.IGNORECASE)


# Every report contract. Parsers that accept "any module's report" (MCP check_report, the
# combined agent) use this tuple, so a new module's report is registered in one place.
REPORT_MODELS: tuple[type[BaseModel], ...] = (FractureReport, KneeReport, FaceReport)


def _validate(data: object, models: tuple) -> BaseModel | None:
    for m in models:
        try:
            return m.model_validate(data)
        except ValidationError:
            continue
    return None


def parse_report(text: str | None, model: type[R] | tuple = FractureReport) -> R | None:  # type: ignore[assignment]
    """Extract a report (default FractureReport) from model text: reasoning blocks are dropped,
    then a ```json block (the last one first), the outermost {...}, and finally every {...} from
    the end, so a draft report written before the final one never wins. `model` may be a tuple
    of contracts (T-046): the first that validates wins."""
    models = model if isinstance(model, tuple) else (model,)
    if not text:
        return None
    text = _THINK.sub(" ", text)
    candidates = [m.group(1) for m in _JSON_BLOCK.finditer(text)][::-1]
    if "{" in text and "}" in text:
        candidates.append(text[text.index("{") : text.rindex("}") + 1])
    for c in candidates:
        try:
            data = json.loads(c)
        except json.JSONDecodeError:
            continue
        if (rep := _validate(data, models)) is not None:
            return rep  # type: ignore[return-value]
    dec = json.JSONDecoder()
    for start in reversed([i for i, ch in enumerate(text) if ch == "{"]):
        try:
            data, _ = dec.raw_decode(text, start)
        except json.JSONDecodeError:
            continue
        if (rep := _validate(data, models)) is not None:
            return rep  # type: ignore[return-value]
    return None
