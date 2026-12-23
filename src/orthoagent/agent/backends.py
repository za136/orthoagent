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
import time
import urllib.error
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
_KNOWN_ID = re.compile(
    r"\b(synth-(?:train|val|test)-\d+|fracatlas-IMG\d+|oaizib_\d+"
    r"|kneexr-(?:train|val|test|auto_test)-\d+(?:[LR]|_\d)"
    r"|graz-\d{4}_\d+_\d{2}_WRI-[LR]\d_[A-Z]\d{3}|(?:file|face)-[0-9a-f]{12})\b"
)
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

        evidence, angulation, per_bone = [det_id], None, {}
        if "measure_angulation" in by_tool:
            ang_id, ang = by_tool["measure_angulation"]
            evidence.append(ang_id)
            if ang.get("status") == "OK":
                angulation = ang["angulation_deg"]
                per_bone = {  # wrists (A-x14): one angle per bone that was measured
                    b: d["angulation_deg"]
                    for b, d in (ang.get("bones") or {}).items()
                    if isinstance(d, dict) and d.get("status") == "OK"
                }
        if det["fracture_present"]:
            text = f"Fracture detected (probability {det['probability']})."
            if per_bone:
                angles = ", ".join(f"{b} {a} degrees" for b, a in per_bone.items())
                text += f" Angulation between fragments: {angles}."
            elif angulation is not None:
                text += f" Angulation between fragments {angulation} degrees."
        else:
            text = f"No fracture detected (probability {det['probability']})."

        def finding(region: str, angle: float | None) -> dict[str, Any]:
            return {
                "region": region,
                "fracture_present": det["fracture_present"],
                "probability": det["probability"],
                "angulation_deg": angle,
                "evidence": evidence,
            }

        if per_bone and det["fracture_present"]:
            return self._final(case_id, [finding(b, a) for b, a in per_bone.items()], text)
        return self._final(case_id, [finding("unspecified", angulation)], text)

    @staticmethod
    def _call(call_id: str, tool: str, case_id: str) -> AssistantTurn:
        return AssistantTurn(
            tool_calls=[ToolCall(id=call_id, name=tool, arguments={"case_id": case_id})]
        )

    @staticmethod
    def _final(case_id: str, findings: list[dict], impression: str) -> AssistantTurn:
        report = {"case_id": case_id, "findings": findings, "impression": impression}
        return AssistantTurn(content="```json\n" + json.dumps(report, indent=2) + "\n```")


KNEE_PLATES = ("femoral_cartilage", "medial_tibial_cartilage", "lateral_tibial_cartilage")
_PLATE_WORDS = {
    "femoral_cartilage": "femoral",
    "medial_tibial_cartilage": "medial tibial",
    "lateral_tibial_cartilage": "lateral tibial",
}


class KneeRuleBackend:
    """Module B teacher: segment_knee -> cartilage_thickness x3 (one turn) -> KneeReport.

    Same policy as RuleBackend: retries transient errors, reports an unknown case with no
    findings, ignores numbers in the request, never calls tools it does not need.
    """

    name = "rule-knee"

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> AssistantTurn:
        user = next(m["content"] for m in messages if m["role"] == "user")
        case_id = find_case_id(user)
        if not case_id:
            return AssistantTurn(content="No case id found in the request.")
        done = _tool_outputs(messages)
        if case_id.startswith("kneexr-"):
            return self._xray(case_id, done)
        names = {
            tc["id"]: tc["function"]
            for m in messages
            if m["role"] == "assistant"
            for tc in m.get("tool_calls") or []
        }
        seg = [(cid, out) for cid, (name, out) in done.items() if name == "segment_knee"]
        if not seg:
            return RuleBackend._call("k1", "segment_knee", case_id)
        seg_id, seg_out = seg[-1]
        if "error" in seg_out:
            err = str(seg_out["error"])
            if "unknown case" in err:
                return RuleBackend._final(
                    case_id, [], f"Case {case_id} was not found; no assessment."
                )
            if len(seg) <= MAX_RETRIES:
                return RuleBackend._call(f"k1-retry{len(seg)}", "segment_knee", case_id)
            return RuleBackend._final(
                case_id, [], f"Could not segment case {case_id}: tool failed."
            )

        plates: dict[str, tuple[str, dict]] = {}
        tries: dict[str, int] = {}
        for cid, (name, out) in done.items():
            if name != "cartilage_thickness":
                continue
            plate = json.loads(names[cid]["arguments"])["structure"]
            tries[plate] = tries.get(plate, 0) + 1
            plates[plate] = (cid, out)  # last call per plate
        todo = [
            p
            for p in KNEE_PLATES
            if p not in plates or ("error" in plates[p][1] and tries[p] <= MAX_RETRIES)
        ]
        if todo:
            return AssistantTurn(
                tool_calls=[
                    ToolCall(
                        id=f"k2-{p.split('_')[0]}" + (f"-retry{tries[p]}" if p in tries else ""),
                        name="cartilage_thickness",
                        arguments={"case_id": case_id, "structure": p},
                    )
                    for p in todo
                ]
            )

        findings, parts = [], []
        for p in KNEE_PLATES:
            cid, out = plates[p]
            if "error" in out:
                findings.append({"structure": p, "status": "TOOL_ERROR", "evidence": []})
                parts.append(f"{_PLATE_WORDS[p]} not measured (tool error)")
                continue
            ok = out.get("status") == "OK"
            findings.append(
                {
                    "structure": p,
                    "status": out.get("status", "UNKNOWN"),
                    "mean_thickness_mm": out["mean_mm"] if ok else None,
                    "p5_thickness_mm": out["p5_mm"] if ok else None,
                    "pct_below_thin": out["pct_below_thin"] if ok else None,
                    "evidence": [cid, seg_id],
                }
            )
            parts.append(
                f"{_PLATE_WORDS[p]} {out['mean_mm']} mm"
                if ok
                else f"{_PLATE_WORDS[p]} {out['status']}"
            )
        text = "Mean cartilage thickness: " + ", ".join(parts) + "."
        return RuleBackend._final(case_id, findings, text)

    @staticmethod
    def _xray(case_id: str, done: dict) -> AssistantTurn:
        """Knee X-ray: kl_grade -> one 'knee_xray' finding."""
        calls = [(cid, out) for cid, (name, out) in done.items() if name == "kl_grade"]
        if not calls:
            return RuleBackend._call("g1", "kl_grade", case_id)
        cid, out = calls[-1]
        if "error" in out:
            if "unknown case" in str(out["error"]):
                return RuleBackend._final(
                    case_id, [], f"Case {case_id} was not found; no assessment."
                )
            if len(calls) <= MAX_RETRIES:
                return RuleBackend._call(f"g1-retry{len(calls)}", "kl_grade", case_id)
            return RuleBackend._final(case_id, [], f"Could not grade case {case_id}: tool failed.")
        finding = {
            "structure": "knee_xray",
            "status": out["status"],
            "kl_grade": out["grade"],
            "grade_probability": out["probability"],
            "evidence": [cid],
        }
        text = (
            f"Kellgren-Lawrence grade {out['grade']} ({out['grade_name']}), "
            f"probability {out['probability']}."
        )
        return RuleBackend._final(case_id, [finding], text)


_JAW_WORDS = {
    "CHIN_FORWARD": "The chin sits further forward than in most people, as it often does when the "
    "lower jaw is ahead of the upper (class III).",
    "CHIN_BACK": "The chin sits further back than in most people, as it often does when the lower "
    "jaw is behind the upper (class II).",
    "WITHIN_USUAL_RANGE": "The chin sits within the usual range. That does not rule out a jaw "
    "problem: most patients with a class III jaw are in that range too.",
    "UNKNOWN": "The chin angle needs a side photo.",
}
_JAW_LIMIT = (
    "This describes the skin, not the bone or the teeth: a photo with closed lips can neither show "
    "nor rule out an underbite."
)
_FACE_REFUSED = {
    "UNSUPPORTED_VIEW": "the photo is neither a front view nor a side view",
    "DUPLICATE_VIEW": "there are two photos of the same view",
    "MOUTH_OPEN": "the mouth is open, which moves the chin",
    "CHIN_HIDDEN": "a beard or something else hides the chin",
    "FACE_CUT_OFF": "the photo cuts off part of the profile",
    "UNKNOWN_MODEL": "the head comes from a model without reference values",
    "INVALID_HEAD": "the head cannot be measured",
}
_NOSAS_WORDS = {
    "neck_cm": "neck size",
    "bmi": "body mass index",
    "snores": "snoring",
    "age_years": "age",
    "sex": "sex",
}


class FaceRuleBackend:
    """Module F policy: measure_face_profile -> sleep_apnea_score (only when the user gave
    answers for it: a face says nothing about sleep apnea here) -> FaceReport. No LLM."""

    name = "rule-face"
    _COPY = (
        *("jaw_pattern", "convexity_deg", "convexity_percentile", "upper_lip_to_e_line_mm"),
        *("lower_lip_to_e_line_mm", "nasolabial_deg", "neck_deg", "chin_offset_mm"),
    )

    def __init__(self, answers: dict[str, Any] | None = None) -> None:
        given = {k: v for k, v in (answers or {}).items() if v is not None}
        self.answers = given or None

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> AssistantTurn:
        user = next(m["content"] for m in messages if m["role"] == "user")
        case_id = find_case_id(user)
        if not case_id:
            return AssistantTurn(content="No case id found in the request.")
        done = {name: (cid, out) for cid, (name, out) in _tool_outputs(messages).items()}
        if "measure_face_profile" not in done:
            return RuleBackend._call("f1", "measure_face_profile", case_id)
        if self.answers and "sleep_apnea_score" not in done:
            call = ToolCall(id="f2", name="sleep_apnea_score", arguments=self.answers)
            return AssistantTurn(tool_calls=[call])
        cid, face = done["measure_face_profile"]
        if "error" in face:
            unknown = "unknown case" in str(face["error"])
            text = "was not found; no assessment." if unknown else "could not be measured."
            return RuleBackend._final(case_id, [], f"Case {case_id} {text}")
        finding = {k: face[k] for k in self._COPY if k in face}
        findings = [{"kind": "jaw_profile", "status": face["status"], **finding, "evidence": [cid]}]
        text = [self._profile_words(face)]
        if self.answers:
            cid, sleep = done["sleep_apnea_score"]
            if "error" not in sleep:
                copied = {k: sleep[k] for k in ("status", "nosas_score")}
                findings.append({"kind": "sleep_apnea", **copied, "evidence": [cid]})
            text.append(self._sleep_words(sleep))
        return RuleBackend._final(case_id, findings, " ".join(text))

    @staticmethod
    def _profile_words(o: dict) -> str:
        if o["status"] != "OK":
            why = _FACE_REFUSED.get(o["status"], "the photo was refused")
            return f"The profile was not measured: {why}."
        parts = []
        if "convexity_deg" in o:
            parts.append(
                f"Chin angle {o['convexity_deg']} degrees (typical error "
                f"{o['convexity_error_deg']} degrees), percentile {o['convexity_percentile']} of "
                "the reference group."
            )
        parts.append(_JAW_WORDS[o["jaw_pattern"]])
        if "chin_offset_mm" in o:
            side = "left" if o["chin_offset_mm"] >= 0 else "right"
            parts.append(
                f"The chin is {o['chin_offset_mm']} mm beside the midline, towards the person's "
                f"{side} (typical error {o['chin_offset_error_mm']} mm; minus = right)."
            )
        lips = [
            f"{name} lip {o[key]} mm"
            for name, key in (
                ("upper", "upper_lip_to_e_line_mm"),
                ("lower", "lower_lip_to_e_line_mm"),
            )
            if key in o
        ]
        if lips:  # the sign stays: the gate compares the number as the tool returned it
            words = " and ".join(lips)
            parts.append(f"Against the line from nose tip to chin: {words} (minus = behind it).")
        for name, words, note in (
            ("nasolabial", "nose and upper lip", "."),
            ("neck", "chin and neck", ". It changes when the head is bent."),
        ):
            if f"{name}_deg" in o:
                value, error, rank = (o[f"{name}_{k}"] for k in ("deg", "error_deg", "percentile"))
                parts.append(
                    f"Angle between {words} {value} degrees (typical error {error} degrees), "
                    f"percentile {rank}{note}"
                )
        return " ".join([*parts, _JAW_LIMIT])

    @staticmethod
    def _sleep_words(o: dict) -> str:
        if "error" in o:
            return "No sleep apnea score: the tool refused the answers."
        if o["status"] == "MISSING_INPUT":
            names = ", ".join(_NOSAS_WORDS[k] for k in o["missing"])
            return f"No sleep apnea score: {names} not given."
        if o["status"] != "OK":
            return f"No sleep apnea score ({o['status']})."
        verdict = (
            "which is at risk: a sleep study can confirm or exclude sleep apnea."
            if o["at_risk"]
            else "which is below the risk threshold; it does not exclude sleep apnea."
        )
        return f"Sleep apnea score (NoSAS) {o['nosas_score']} of {o['max_score']}, {verdict}"


class RouterRuleBackend:
    """T-046 teacher: the X-ray or the knee rule policy, chosen by the case id's kind."""

    name = "rule-router"

    def __init__(self) -> None:
        self._xray, self._knee = RuleBackend(), KneeRuleBackend()

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> AssistantTurn:
        user = next(m["content"] for m in messages if m["role"] == "user")
        cid = find_case_id(user) or ""
        knee = cid.startswith(("oaizib_", "kneexr-"))
        return (self._knee if knee else self._xray).chat(messages, tools)


def _transient(e: Exception) -> bool:
    """Worth retrying: a dropped connection, a busy/loading server (429/5xx). Not a timeout:
    retrying a generation that took timeout_s doubles the cost and rarely helps."""
    if isinstance(e, urllib.error.HTTPError):
        return e.code == 429 or e.code >= 500
    if isinstance(e, TimeoutError):
        return False
    return isinstance(e, (urllib.error.URLError, ConnectionError))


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
        retries: int = 3,
        retry_wait_s: float = 5.0,
    ) -> None:
        self.base_url, self.model = base_url.rstrip("/"), model
        self.api_key, self.timeout_s, self.temperature = api_key, timeout_s, temperature
        self.max_tokens = max_tokens
        self.retries, self.retry_wait_s = retries, retry_wait_s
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
        msg = json.loads(self._post(req))["choices"][0]["message"]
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

    def _post(self, req: urllib.request.Request) -> bytes:
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    return resp.read()
            except Exception as e:
                if attempt == self.retries or not _transient(e):
                    raise
                time.sleep(self.retry_wait_s * 2**attempt)
        raise AssertionError("unreachable")
