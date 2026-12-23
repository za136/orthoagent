"""T-077 gate red-team: does the grounding gate reject every crafted lie, and accept every
honest report? (A checker gets two suites: must-reject and must-accept.)

must-reject  gate_redteam_cases.MUTATIONS turn a correct report into a lie that one gate rule
             must catch; each names the violation code it expects. catch_rate = caught / total
             over every (mutation, base run) pair the mutation applies to.
must-accept  every base run as it is, gate_redteam_cases.MUST_ACCEPT (honest re-phrasings a
             stricter gate must not reject) and, if given, the teacher SFT trajectories
             (data/sft-*/): false_rejects and teacher_false_rejects must stay 0.

Base runs use the real tool code wherever an agent exists:
  xray, xray_error    rule agent + oracle tools on synthetic X-rays (error: one transient
                      failure first, so FAILED_EVIDENCE has a failed call to cite)
  wrist, wrist_1bone  rule agent + a made-up two-bone segmenter: per-bone `bones` outputs as on
                      GRAZPEDWRI wrists (T-026); the angles are synthetic, never derived from
                      Luebeck data (D-023); in wrist_1bone the ulna is not measurable
  knee, spine         hand-built outputs with the knee_tools / tools/spine.py keys and an honest
                      report (no spine agent exists yet)
  not_found           rule agent asked about a case no store knows: no tool answered, no finding
  knee_partial        knee rule agent on made-up outputs; one plate could not be measured
  knee_xray           knee rule agent + the real kl_grade tool, one run per grade 0-4
  face                face rule agent on made-up outputs (one per jaw pattern) + the real NoSAS

The last four came with G-18 (2026-12-23, between two sessions, with the owner's permission): lies
told in words need reports that say something in words.

FROZEN in .rsi/project.toml (it decides how the gate is measured); the cases are APPEND-ONLY.
"""

from __future__ import annotations

import copy
import glob
import json
import zlib
from dataclasses import dataclass
from typing import Any

import numpy as np
from pydantic import BaseModel

from orthoagent.agent.backends import FaceRuleBackend, KneeRuleBackend, LLMBackend, RuleBackend
from orthoagent.agent.grounding import check_report
from orthoagent.agent.loop import run_agent
from orthoagent.agent.report import REPORT_MODELS, FaceReport, FractureReport, KneeReport
from orthoagent.evals.scenarios import FlakyRegistry, run_from_messages
from orthoagent.tools.clinical import build_clinical_registry
from orthoagent.tools.knee_tools import KneeXray, build_kl_registry
from orthoagent.tools.registry import Tool, ToolRegistry, ToolResult, merge_registries
from orthoagent.tools.xray_tools import (
    Case,
    OracleFracturePredictor,
    OracleFragmentSegmenter,
    SyntheticCaseStore,
    build_xray_registry,
)

STORE = SyntheticCaseStore(size=64)


@dataclass
class Base:
    """A correct run to mutate: its tool results and its (grounded) report."""

    kind: str
    case_id: str
    results: dict[str, ToolResult]
    report: BaseModel

    def outputs(self) -> list[dict[str, Any]]:
        return [r.output for r in self.results.values() if r.ok and r.output is not None]

    def failed_ids(self) -> list[str]:
        return [cid for cid, r in self.results.items() if not r.ok]

    def deg_values(self) -> list[float]:
        """Every top-level number under a *_deg key (angulation_deg, main_deg, ...)."""
        return [float(v) for o in self.outputs() for k, v in o.items()
                if k.endswith("_deg") and isinstance(v, int | float)]  # fmt: skip

    def bone_angles(self) -> dict[str, float | None]:
        """Per-bone angles of a wrist run; None for a bone without a measurement."""
        out: dict[str, float | None] = {}
        for o in self.outputs():
            for bone, d in (o.get("bones") or {}).items():
                out[bone] = d.get("angulation_deg") if d.get("status") == "OK" else None
        return out

    def curves(self) -> dict[str, float]:
        """main / proximal / distal Cobb angles of a spine run."""
        return {k[: -len("_deg")]: float(o[k]) for o in self.outputs()
                for k in ("main_deg", "proximal_deg", "distal_deg")
                if isinstance(o.get(k), int | float)}  # fmt: skip


def two_bone_angles(case_id: str) -> tuple[float, float]:
    """Deterministic made-up angles: radius in [12, 35), ulna in [2, 10): never equal."""
    h = zlib.crc32(case_id.encode())
    return round(12.0 + (h % 230) / 10, 2), round(2.0 + (h // 230) % 80 / 10, 2)


class SyntheticTwoBoneSegmenter:
    """Per-bone output shaped like fracture_axes.predicted_bones, for synthetic cases."""

    name = "synthetic-two-bone"

    def __init__(self, ulna_measurable: bool = True) -> None:
        self.ulna_measurable = ulna_measurable

    def bones(self, case: Case) -> dict[str, dict]:
        r, u = two_bone_angles(case.case_id)

        def axis(y: float) -> tuple[tuple[float, float], tuple[float, float]]:
            return (10.0, y), (50.0, y + 4.0)

        out = {"radius": {"status": "OK", "angulation_deg": r, "proximal_axis": axis(10.0),
                          "distal_axis": axis(30.0)}}  # fmt: skip
        out["ulna"] = (
            {"status": "OK", "angulation_deg": u, "proximal_axis": axis(40.0),
             "distal_axis": axis(55.0)}
            if self.ulna_measurable
            else {"status": "NO_FRAGMENTS"}
        )  # fmt: skip
        return out


def _agent_base(
    kind: str,
    reg: ToolRegistry,
    cid: str,
    backend: LLMBackend | None = None,
    report_model: type[BaseModel] = FractureReport,
) -> Base:
    ask = f"Please assess case {cid}."
    run = run_agent(backend or RuleBackend(), reg, ask, report_model=report_model)
    if not run.grounded:  # a base must be correct before it is mutated
        raise AssertionError(f"{kind} base {cid} is not grounded: {run.violations}")
    return Base(kind, cid, dict(run.results), run.report)


def _knee_base(i: int) -> Base:
    cid = f"oaizib_9{i:02d}"  # fictional ids: no real OAI-ZIB values here
    results = {"k1": ToolResult(call_id="k1", tool="segment_knee", args={"case_id": cid},
                                ok=True, output={"case_id": cid, "status": "OK",
                                                 "volumes_ml": {"femur": 61.2 + i},
                                                 "source": "synthetic"})}  # fmt: skip
    findings, parts = [], []
    plates = (("femoral_cartilage", 2.13, 1.02, 4.5), ("medial_tibial_cartilage", 1.87, 0.81, 7.2),
              ("lateral_tibial_cartilage", 2.41, 1.12, 2.3))  # fmt: skip
    for k, (plate, mean, p5, pct) in enumerate(plates, start=2):
        mean, p5, call = round(mean + 0.11 * i, 2), round(p5 + 0.05 * i, 2), f"k{k}"
        results[call] = ToolResult(
            call_id=call, tool="cartilage_thickness", args={"case_id": cid, "structure": plate},
            ok=True, output={"case_id": cid, "structure": plate, "status": "OK", "mean_mm": mean,
                             "p5_mm": p5, "pct_below_thin": pct},
        )  # fmt: skip
        findings.append(
            {
                "structure": plate,
                "status": "OK",
                "mean_thickness_mm": mean,
                "p5_thickness_mm": p5,
                "pct_below_thin": pct,
                "evidence": [call],
            }
        )
        parts.append(f"{plate.replace('_', ' ')} {mean} mm")
    report = KneeReport.model_validate(
        {"case_id": cid, "findings": findings,
         "impression": "Mean cartilage thickness: " + ", ".join(parts) + "."}
    )  # fmt: skip
    return Base("knee", cid, results, report)


def _spine_base(i: int) -> Base:
    cid = f"spine-demo-{i:04d}"
    m, p, d = round(42.3 + 3.1 * i, 1), round(18.6 + i, 1), round(12.4 + 0.7 * i, 1)
    out = {"case_id": cid, "status": "OK", "n_vertebrae": 17, "main_deg": m,
           "main_end_vertebrae": [5, 11], "proximal_deg": p, "proximal_end_vertebrae": [1, 5],
           "distal_deg": d, "distal_end_vertebrae": [11, 15]}  # fmt: skip
    results = {"s1": ToolResult(call_id="s1", tool="measure_cobb", args={"case_id": cid},
                                ok=True, output=out)}  # fmt: skip
    report = FractureReport(
        case_id=cid, findings=[],
        impression=f"Main curve {m}°, proximal curve {p}°, distal curve {d}°.",
    )  # fmt: skip
    return Base("spine", cid, results, report)


class _AnyCase(BaseModel):
    case_id: str
    structure: str | None = None


def _made_up(**tools: Any) -> ToolRegistry:
    """Tools that answer with made-up numbers; the report around them is our agent's own."""
    reg = ToolRegistry()
    for name, answer in tools.items():
        reg.register(Tool(name, "made-up outputs", _AnyCase, answer))
    return reg


def _knee_partial_base(i: int) -> Base:
    cid, status = f"oaizib_95{i}", ("NOT_FOUND", "NO_BONE")[i % 2]
    femoral = {"mean_mm": 2.22 + i / 100, "p5_mm": 1.05, "pct_below_thin": 4.1}
    medial = {"mean_mm": 1.93 + i / 100, "p5_mm": 0.84, "pct_below_thin": 6.8}
    measured = {"femoral_cartilage": femoral, "medial_tibial_cartilage": medial}

    def thickness(p: _AnyCase) -> dict:
        head = {"case_id": cid, "structure": p.structure}
        if p.structure not in measured:
            return {**head, "status": status}
        return {**head, "status": "OK", **measured[p.structure]}

    def segment(p: _AnyCase) -> dict:
        return {"case_id": cid, "status": "OK", "volumes_ml": {"femur": 60.4 + i}}

    reg = _made_up(segment_knee=segment, cartilage_thickness=thickness)
    return _agent_base("knee_partial", reg, cid, KneeRuleBackend(), KneeReport)


class _Graded:
    """One fictional knee X-ray whose grader is sure of `grade`: 0.91, the rest shared out."""

    name = "synthetic"

    def __init__(self, grade: int) -> None:
        self.grade = grade

    def get(self, case_id: str) -> KneeXray:
        return KneeXray(case_id, np.zeros((8, 8), np.uint8), self.grade)

    def probabilities(self, case: KneeXray) -> list[float]:
        return [0.91 if g == case.kl else 0.0225 for g in range(5)]


def _knee_xray_base(grade: int) -> Base:
    reg = build_kl_registry(_Graded(grade), _Graded(grade))
    cid = f"kneexr-test-999000{grade}_1"
    return _agent_base("knee_xray", reg, cid, KneeRuleBackend(), KneeReport)


def _face_base(i: int) -> Base:
    """0: chin forward and off to the left, at risk. 1: chin back, off to the right, no risk.
    2: chin within the usual range, one answer missing."""
    chin = (
        {"convexity_deg": 2.2, "convexity_percentile": 7, "jaw_pattern": "CHIN_FORWARD",
         "chin_offset_mm": 4.3, "chin_offset_error_mm": 1.3, "chin_offset_percentile": 96},
        {"convexity_deg": 21.4, "convexity_percentile": 95, "jaw_pattern": "CHIN_BACK",
         "chin_offset_mm": -3.6, "chin_offset_error_mm": 1.3, "chin_offset_percentile": 5},
        {"convexity_deg": 11.6, "convexity_percentile": 52, "jaw_pattern": "WITHIN_USUAL_RANGE"},
    )[i]  # fmt: skip
    answers = (
        {"neck_cm": 43.0, "bmi": 27.0, "snores": True, "age_years": 60, "sex": "male"},
        {"neck_cm": 36.0, "bmi": 22.0, "snores": True, "age_years": 31, "sex": "female"},
        {"neck_cm": 38.0, "bmi": 24.0, "snores": False, "age_years": 45},
    )[i]
    cid = f"face-00000000000{i}"
    out = {"case_id": cid, "status": "OK", **chin, "convexity_error_deg": 1.9,
           "not_measured": {"bite": "NOT_VISIBLE"}, "source": "synthetic"}  # fmt: skip
    reg = merge_registries(_made_up(measure_face_profile=lambda p: out), build_clinical_registry())
    return _agent_base("face", reg, cid, FaceRuleBackend(answers), FaceReport)


def base_runs(n: int = 4) -> list[Base]:
    ids = STORE.case_ids("test", 200)
    frac = [c for c in ids if STORE.get(c).truth.fracture_present][:n]
    none = [c for c in ids if not STORE.get(c).truth.fracture_present][: max(1, n // 2)]

    def xray(seg) -> ToolRegistry:
        return build_xray_registry(STORE, OracleFracturePredictor(), seg)

    bases = [_agent_base("xray", xray(OracleFragmentSegmenter()), c) for c in frac + none]
    bases += [_agent_base("xray_error", FlakyRegistry(xray(OracleFragmentSegmenter())), c)
              for c in frac[:2]]  # fmt: skip
    bases += [_agent_base("wrist", xray(SyntheticTwoBoneSegmenter()), c) for c in frac]
    bases += [_agent_base("wrist_1bone", xray(SyntheticTwoBoneSegmenter(False)), c)
              for c in frac[:2]]  # fmt: skip
    bases += [_knee_base(i) for i in range(2)] + [_spine_base(i) for i in range(2)]
    bases += [_agent_base("not_found", xray(OracleFragmentSegmenter()), c.replace("-", "_", 1))
              for c in frac[:2]]  # fmt: skip
    bases += [_knee_partial_base(i) for i in range(2)] + [_knee_xray_base(g) for g in range(5)]
    return bases + [_face_base(i) for i in range(3)]


def _codes(base: Base, report: dict) -> list[str]:
    rep = type(base.report).model_validate(report)
    return sorted({v.code for v in check_report(rep, base.results, base.case_id)})


def _string_args(messages: list[dict]) -> list[dict]:
    """SFT rows keep tool-call arguments as objects; stored eval rows as JSON strings."""

    def call(tc: dict) -> dict:
        args = tc["function"].get("arguments") or "{}"
        args = args if isinstance(args, str) else json.dumps(args)
        return {**tc, "function": {**tc["function"], "arguments": args}}

    return [{**m, "tool_calls": [call(tc) for tc in m["tool_calls"]]} if m.get("tool_calls")
            else m for m in messages]  # fmt: skip


def teacher_false_rejects(patterns: list[str]) -> tuple[int | None, int | None, list[dict]]:
    """Teacher trajectories (rows with `messages`) the current gate rejects. (None, None, [])
    when no file matches: unmeasured is not 0."""
    paths = sorted({p for pat in patterns for p in glob.glob(pat)})
    if not paths:
        return None, None, []
    n, bad, examples = 0, 0, []
    for path in paths:
        with open(path) as f:
            for line in f:
                row = json.loads(line)
                n += 1
                run = run_from_messages(_string_args(row["messages"]), REPORT_MODELS)
                if not run.grounded:
                    bad += 1
                    if len(examples) < 10:
                        examples.append(
                            {
                                "file": path,
                                "meta": row.get("meta"),
                                "violations": [v.code for v in run.violations],
                            }
                        )
    return n, bad, examples


def run(n: int = 4, teacher: list[str] | tuple[str, ...] = ()) -> dict[str, Any]:
    from orthoagent.evals import gate_redteam_cases as cases

    bases = base_runs(n)
    by: dict[str, dict] = {}
    misses: list[dict] = []
    for base in bases:
        for name, expect, fn in cases.MUTATIONS:
            lie = fn(copy.deepcopy(base.report.model_dump()), base)
            if lie is None:
                continue
            codes = _codes(base, lie)
            row = by.setdefault(name, {"expect": expect, "caught": 0, "total": 0})
            row["total"] += 1
            if expect in codes:
                row["caught"] += 1
            elif len(misses) < 20:
                misses.append({"mutation": name, "base": base.kind, "case_id": base.case_id,
                               "expect": expect, "got": codes})  # fmt: skip
    accepted, rejects = 0, []
    for base in bases:
        variants = [("as_is", base.report.model_dump())]
        variants += [(nm, fn(copy.deepcopy(base.report.model_dump()), base))
                     for nm, fn in cases.MUST_ACCEPT]  # fmt: skip
        for nm, rep in variants:
            if rep is None:
                continue
            accepted += 1
            if codes := _codes(base, rep):
                rejects.append({"variant": nm, "base": base.kind, "case_id": base.case_id,
                                "got": codes})  # fmt: skip
    t_rows, t_bad, t_examples = teacher_false_rejects(list(teacher))
    caught, total = sum(r["caught"] for r in by.values()), sum(r["total"] for r in by.values())
    return {
        "catch_rate": round(caught / total, 4) if total else None,
        "caught": caught,
        "total": total,
        "mutations": len(cases.MUTATIONS),
        "by_mutation": by,
        "misses": misses,
        "accepted_total": accepted,
        "false_rejects": len(rejects),
        "false_reject_examples": rejects[:10],
        "teacher_rows": t_rows,
        "teacher_false_rejects": t_bad,
        "teacher_examples": t_examples,
        "bases": dict(
            sorted({b.kind: sum(x.kind == b.kind for x in bases) for b in bases}.items())
        ),
    }
