"""Grounding gate: deterministic check that a report states only what tools returned.

This is the anti-hallucination core of every orthoagent agent. The LLM may choose which tools
to call and how to phrase things; it may not invent a number. Rules:

    NO_EVIDENCE           a finding cites no tool call at all ("no fracture" from nowhere);
                          a report with no findings is allowed (it says it cannot assess)
    UNKNOWN_EVIDENCE      a finding cites a call_id that does not exist
    FAILED_EVIDENCE       a finding cites a tool call that returned an error
    UNGROUNDED_FIELD      a numeric finding field (any of them) is not a rounding of a number
                          in the cited outputs; a field that declares source keys
                          (json_schema_extra "from", report.py) must match a value under one of
                          THOSE keys (angulation_deg cannot be "grounded" by probability 0.0)
    CONTRADICTS_TOOL      fracture_present disagrees with a cited detect_fracture output
    REGION_MISMATCH       a finding's region names a bone that a cited output measures per bone
                          (`bones`, e.g. radius/ulna on wrists), but its angulation_deg is not
                          THAT bone's angle (A-x14: the ulna cannot borrow the radius's angle)
    UNGROUNDED_NUMBER     a number in the impression text is not a rounding of any tool number
    UNIT_MISMATCH         a number in the text carries a unit (mm, cm, deg/°, px) but no tool
                          returned it under a key with that unit's suffix (_mm, _deg, ...): an
                          uncalibrated pixel distance or an angle cannot become "mm"
    CASE_MISMATCH         the report is about another case than the one the user asked for
                          (e.g. a misspelt id silently "corrected" to an existing other study)
    WRONG_CASE            the report is about a different case than any tool looked at
    ENTITY_MISMATCH       an impression clause names ONE measured entity (a bone of a `bones`
                          output, a Cobb curve under main/proximal/distal_deg) and states a
                          number that is not that entity's value, yet carries an angle unit or
                          is another entity's value ("ulna 14.2°" when 14.2° is the radius,
                          T-074). Clauses end at . ; , and a clause naming several entities is
                          judged only if and/but/while/whereas split it into parts with exactly
                          one entity and a number each; otherwise it is ambiguous and skipped

'Rounding of' means: equal to the tool value rounded to 0-4 decimals (23.47 -> 23.5 or 23 ok;
24 not ok). Small integers equal to the number of findings are allowed in the text (counts).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

from pydantic import BaseModel

from orthoagent.tools.registry import ToolResult

# A number not glued to letters/digits; a trailing sentence period is fine ("23.5 degrees.").
# Digits joined to a word by a hyphen are part of an identifier ('synth-val-0003', 'kneexr-test-
# 9003175_1'), not claims; a hyphen between numbers is a range ('1.5-2.0') and both ends count.
# The report's own case ids are also blanked out of the text before scanning.
_NUMBER = re.compile(r"(?<![\w.])(?<![A-Za-z_]-)-?\d+(?:\.\d+)?(?!\w|\.\d|-[A-Za-z_])")
# A unit right after a number -> the tool-key suffix that number must come from.
_UNIT = re.compile(r"\s?(°|deg(?:rees?)?\b|mm\b|millimet(?:er|re)s?\b|cm\b|px\b|pixels?\b)", re.I)
_UNIT_SUFFIX = {"°": "_deg", "deg": "_deg", "mm": "_mm", "mil": "_mm", "cm": "_cm", "px": "_px",
                "pix": "_px"}  # fmt: skip


# Words a finding's region may use for a bone (A-x14); other bone keys match by their own name.
_BONE_WORDS = {"radius": ("radius", "radial"), "ulna": ("ulna", "ulnar")}


class Violation(BaseModel):
    code: str
    detail: str


def _numbers(obj: Any) -> Iterable[float]:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        yield float(obj)
    elif isinstance(obj, Mapping):
        for v in obj.values():
            yield from _numbers(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _numbers(v)


def is_rounding_of(stated: float, source: float) -> bool:
    return (
        any(abs(stated - round(source, d)) < 1e-9 for d in range(5)) or abs(stated - source) < 1e-9
    )


def _values_under(obj: Any, keys: set[str]) -> Iterable[float]:
    """Numbers stored under any of `keys`, at any depth (femoral regions are nested)."""
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if k in keys:
                yield from _numbers(v)
            else:
                yield from _values_under(v, keys)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _values_under(v, keys)


def _values_with_suffix(obj: Any, suffix: str) -> Iterable[float]:
    """Numbers stored under any key ending in `suffix` (unit naming convention of our tools)."""
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if isinstance(k, str) and k.endswith(suffix):
                yield from _numbers(v)
            else:
                yield from _values_with_suffix(v, suffix)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _values_with_suffix(v, suffix)


def _bone_angles(outputs: Iterable[Mapping]) -> dict[str, list[float]]:
    """Angles per bone in outputs that measure bones separately (`bones`). A bone without a
    measurement (NO_FRAGMENTS) maps to an empty list."""
    per: dict[str, list[float]] = {}
    for out in outputs:
        bones = out.get("bones")
        if not isinstance(bones, Mapping):
            continue
        for bone, d in bones.items():
            vals = per.setdefault(str(bone), [])
            a = d.get("angulation_deg") if isinstance(d, Mapping) else None
            if isinstance(a, (int, float)) and not isinstance(a, bool):
                vals.append(float(a))
    return per


def _named_bones(region: str, bones: Iterable[str]) -> set[str]:
    words = set(re.findall(r"[a-z]+", region.lower()))
    return {b for b in bones if words & set(_BONE_WORDS.get(b, (b.lower(),)))}


# T-074: curve words; a bone or curve is an entity only where a tool measured it.
_CURVE_WORDS = {"main": ("main", "major"), "proximal": ("proximal",), "distal": ("distal",)}
_CLAUSE_END = re.compile(r"[.!?](?=\s|$)|[;,\n]")
_JOINER = re.compile(r"\s(?:and|but|while|whereas)\s", re.I)


def _entity_values(outputs: list[Mapping]) -> dict[str, list[float]]:
    """Measured entities -> their angles: bones of `bones` outputs (an unmeasured bone maps to
    []) and curves whose <name>_deg key a tool returned."""
    ents = {f"bone:{b}": vals for b, vals in _bone_angles(outputs).items()}
    for name in _CURVE_WORDS:
        key = f"{name}_deg"
        if any(key in o for o in outputs):
            ents[f"curve:{name}"] = [
                float(o[key]) for o in outputs
                if isinstance(o.get(key), (int, float)) and not isinstance(o.get(key), bool)
            ]  # fmt: skip
    return ents


def _entities_named(text: str, ents: Mapping[str, list[float]]) -> set[str]:
    words = set(re.findall(r"[a-z]+", text.lower()))
    out = set()
    for e in ents:
        kind, name = e.split(":", 1)
        names = _BONE_WORDS.get(name, (name.lower(),)) if kind == "bone" else _CURVE_WORDS[name]
        if words & set(names):
            out.add(e)
    return out


def _entity_spans(text: str, ents: Mapping[str, list[float]]) -> list[tuple[int, int, str]]:
    """(start, end, entity) of every clause part that names exactly one entity."""
    spans: list[tuple[int, int, str]] = []
    bounds = [0, *(m.end() for m in _CLAUSE_END.finditer(text)), len(text)]
    for a, b in zip(bounds, bounds[1:], strict=False):
        clause = text[a:b]
        named = _entities_named(clause, ents)
        if len(named) == 1:
            spans.append((a, b, next(iter(named))))
        elif len(named) > 1:
            cuts = [0, *(x for m in _JOINER.finditer(clause) for x in (m.start(), m.end())),
                    len(clause)]  # fmt: skip
            parts = [(a + cuts[i], a + cuts[i + 1]) for i in range(0, len(cuts), 2)]
            owners = [_entities_named(text[x:y], ents) for x, y in parts]
            if all(
                len(o) == 1 and _NUMBER.search(text[x:y])
                for o, (x, y) in zip(owners, parts, strict=True)
            ):
                spans += [(x, y, next(iter(o))) for o, (x, y) in zip(owners, parts, strict=True)]
    return spans


def _unit_suffix(text: str, end: int) -> str | None:
    m = _UNIT.match(text, end)
    if not m:
        return None
    u = m.group(1).lower()
    return next(s for k, s in _UNIT_SUFFIX.items() if u.startswith(k))


def _source_keys(finding: BaseModel, field: str) -> set[str] | None:
    extra = type(finding).model_fields[field].json_schema_extra
    keys = extra.get("from") if isinstance(extra, dict) else None
    return set(keys) if keys else None


def _numeric_fields(finding: BaseModel) -> dict[str, float]:
    return {
        k: float(v)
        for k, v in finding.model_dump().items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    }


def check_report(
    report: BaseModel, results: Mapping[str, ToolResult], requested_case: str | None = None
) -> list[Violation]:
    """report: any contract with case_id, findings[].evidence and impression (report.py).
    requested_case: the case id in the user's request, if one was found there."""
    v: list[Violation] = []
    if requested_case and report.case_id.strip() != requested_case:
        v.append(
            Violation(
                code="CASE_MISMATCH",
                detail=f"asked about {requested_case!r}, report is about {report.case_id!r}",
            )
        )
    ok_outputs = [r.output for r in results.values() if r.ok and r.output is not None]

    seen_cases = {o.get("case_id") for o in ok_outputs}
    if ok_outputs and report.case_id not in seen_cases:
        v.append(
            Violation(
                code="WRONG_CASE",
                detail=f"report case {report.case_id!r} not in "
                f"tool outputs {sorted(map(str, seen_cases))}",
            )
        )

    for i, f in enumerate(report.findings):
        cited: list[dict] = []
        if not f.evidence:
            v.append(Violation(code="NO_EVIDENCE", detail=f"finding {i} cites no tool call"))
        for cid in f.evidence:
            r = results.get(cid)
            if r is None:
                v.append(Violation(code="UNKNOWN_EVIDENCE", detail=f"finding {i}: {cid}"))
            elif not r.ok or r.output is None:
                v.append(Violation(code="FAILED_EVIDENCE", detail=f"finding {i}: {cid}"))
            else:
                cited.append(r.output)
        pool = list(_numbers(cited))
        for field, val in _numeric_fields(f).items():
            keys = _source_keys(f, field)
            src = pool if keys is None else list(_values_under(cited, keys))
            if not any(is_rounding_of(val, s) for s in src):
                v.append(
                    Violation(
                        code="UNGROUNDED_FIELD",
                        detail=f"finding {i}: {field}={val} not in cited outputs",
                    )
                )
        angle, region = getattr(f, "angulation_deg", None), getattr(f, "region", None)
        if angle is not None and isinstance(region, str):
            per_bone = _bone_angles(cited)
            named = _named_bones(region, per_bone)
            if named and not any(
                is_rounding_of(float(angle), a) for b in named for a in per_bone[b]
            ):
                v.append(
                    Violation(
                        code="REGION_MISMATCH",
                        detail=f"finding {i}: region {region!r} names {', '.join(sorted(named))} "
                        f"but angulation_deg={angle} is not its angle in the cited outputs",
                    )
                )
        for out in cited:
            stated = getattr(f, "fracture_present", None)
            if (
                stated is not None
                and "fracture_present" in out
                and out["fracture_present"] != stated
            ):
                v.append(
                    Violation(
                        code="CONTRADICTS_TOOL",
                        detail=f"finding {i}: fracture_present={stated} "
                        f"but tool said {out['fracture_present']}",
                    )
                )

    all_numbers = list(_numbers(ok_outputs))
    allowed_counts = {float(len(report.findings))}
    text = report.impression
    for cid in sorted({report.case_id, *map(str, seen_cases)}, key=len, reverse=True):
        text = text.replace(cid, " ")
    ents = _entity_values(ok_outputs)
    spans = _entity_spans(text, ents) if ents else []
    for m in _NUMBER.finditer(text):
        val = float(m.group())
        if val in allowed_counts:
            continue
        if not any(is_rounding_of(val, s) for s in all_numbers):
            v.append(
                Violation(
                    code="UNGROUNDED_NUMBER",
                    detail=f"impression states {m.group()} which no tool returned",
                )
            )
            continue
        suffix = _unit_suffix(text, m.end())
        if suffix and not any(
            is_rounding_of(val, s) for s in _values_with_suffix(ok_outputs, suffix)
        ):
            v.append(
                Violation(
                    code="UNIT_MISMATCH",
                    detail=f"impression states {text[m.start() : m.end() + 12].strip()!r}; "
                    f"no tool returned {m.group()} under a *{suffix} key",
                )
            )
            continue
        owner = next((e for x, y, e in spans if x <= m.start() < y), None)
        if owner is None or any(is_rounding_of(val, s) for s in ents[owner]):
            continue
        others = [s for e, vals in ents.items() if e != owner for s in vals]
        if suffix == "_deg" or any(is_rounding_of(val, s) for s in others):
            name = owner.split(":", 1)[1]
            v.append(
                Violation(
                    code="ENTITY_MISMATCH",
                    detail=f"impression gives the {name} {m.group()}, but its measured "
                    f"value is {ents[owner] or 'none'} (T-074)",
                )
            )
    return v
