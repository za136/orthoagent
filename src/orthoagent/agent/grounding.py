"""Grounding gate: deterministic check that a report states only what tools returned.

This is the anti-hallucination core of every orthoagent agent. The LLM may choose which tools
to call and how to phrase things; it may not invent a number or a finding. Rules:

    NO_EVIDENCE           a finding cites no tool call at all ("no fracture" from nowhere);
                          a report with no findings is allowed (it says it cannot assess)
    UNKNOWN_EVIDENCE      a finding cites a call_id that does not exist
    FAILED_EVIDENCE       a finding cites a tool call that returned an error
    UNGROUNDED_FIELD      a numeric finding field (any of them) is not a rounding of a number
                          in the cited outputs; a field that declares source keys
                          (json_schema_extra "from", report.py) must match a value under one of
                          THOSE keys (angulation_deg cannot be "grounded" by probability 0.0).
                          The same for words (G-18): a text field with source keys (status,
                          jaw_pattern) equals the tool's word; the field that says what the
                          finding is about (structure, kind) needs a cited output about that; and
                          region holds no word but neutral ones ("unspecified") and body parts
                          that a cited output names or measures (words.py)
    CONTRADICTS_TOOL      fracture_present disagrees with a cited detect_fracture output, or a
                          sentence of the impression gives another verdict than the tool that
                          looked ("no fracture", "mild osteoarthritis", "chin back"; G-18)
    UNGROUNDED_WORD       a sentence gives a verdict on a question no tool answered, or names a
                          disease, injury, treatment or body part that no tool output names
                          (G-18, words.py). Clauses that claim nothing are skipped ("dislocation
                          was not assessed", "whether it is displaced")
    REGION_MISMATCH       a finding's region names a bone that a cited output measures per bone
                          (`bones`, e.g. radius/ulna on wrists), but its angulation_deg is not
                          THAT bone's angle (A-x14: the ulna cannot borrow the radius's angle).
                          The same for a cartilage plate and its thickness (G-18)
    UNGROUNDED_NUMBER     a number in the impression text is not a rounding of any tool number
    UNIT_MISMATCH         a number in the text carries a unit (mm, cm, deg/°, px) but no tool
                          returned it under a key with that unit's suffix (_mm, _deg, ...): an
                          uncalibrated pixel distance or an angle cannot become "mm"
    CASE_MISMATCH         the report is about another case than the one the user asked for
                          (e.g. a misspelt id silently "corrected" to an existing other study)
    WRONG_CASE            the report is about a different case than any tool looked at
    ENTITY_MISMATCH       an impression clause names ONE measured entity (a bone of a `bones`
                          output, a Cobb curve under main/proximal/distal_deg, a cartilage
                          plate) and states a number that is not that entity's value, yet
                          carries its unit or is another entity's value ("ulna 14.2°" when 14.2°
                          is the radius, T-074); or a KL grade or a NoSAS score is not that
                          number (G-18). Clauses end at . ; , and a clause naming several is
                          judged only if and/but/while/whereas split it into parts with exactly
                          one entity and a number each; otherwise it is ambiguous and skipped.
                          T-079: a bare label ("Radius," "The main curve,") owns the comma
                          clauses after it up to the first number; a sentence with
                          "respectively" pairs its entity mentions with its numbers by position,
                          and when the two counts differ none of its numbers is attributed

'Rounding of' means: equal to the tool value rounded to 0-4 decimals (23.47 -> 23.5 or 23 ok;
24 not ok). Small integers equal to the number of findings are allowed in the text (counts),
unless a unit follows them: "2°" is an angle, whatever the count (T-079).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

from pydantic import BaseModel

from orthoagent.agent.words import check_words, unknown_places
from orthoagent.tools.registry import ToolResult

# A number not glued to letters/digits; a trailing sentence period is fine ("23.5 degrees.").
# Digits joined to a word by a hyphen are part of an identifier ('synth-val-0003', 'kneexr-test-
# 9003175_1'), not claims; a hyphen between numbers is a range ('1.5-2.0') and both ends count.
# T-079: a unit word after the hyphen makes a claim ('a 37.9-degree angulation'), and º
# (U+00BA, the ordinal sign people type for °) ends a number although \w counts it as a letter.
# The report's own case ids are also blanked out of the text before scanning.
_UNIT_WORD = r"(?:deg(?:rees?)?|mm|millimet(?:er|re)s?|cm|px|pixels?)\b"
_NUMBER = re.compile(
    rf"(?<![\w.])(?<![A-Za-z_]-)-?\d+(?:\.\d+)?(?!(?!º)\w|\.\d|-(?!(?i:{_UNIT_WORD}))[A-Za-z_])"
)
# A unit right after a number (or hyphen-joined) -> the tool-key suffix it must come from.
_UNIT = re.compile(rf"[\s-]?(°|º|{_UNIT_WORD})", re.I)
_UNIT_SUFFIX = {"°": "_deg", "º": "_deg", "deg": "_deg", "mm": "_mm", "mil": "_mm", "cm": "_cm",
                "px": "_px", "pix": "_px"}  # fmt: skip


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
_SENTENCE_END = re.compile(r"[.!?](?=\s|$)|[;\n]")
_COMMA = re.compile(",")
_JOINER = re.compile(r"\s(?:and|but|while|whereas)\s", re.I)
_RESPECTIVELY = re.compile(r"\brespectively\b", re.I)
# What may stand between the numbers of one list, and between the list and "respectively".
_LIST_SEP = re.compile(rf"\s*(?:°|º|{_UNIT_WORD})?\s*(?:,\s*)?(?:(?:and|or)\s+)?", re.I)
_LIST_END = re.compile(rf"\s*(?:°|º|{_UNIT_WORD})?\s*,?\s*", re.I)
# T-079: words a bare entity label may carry besides the entity's own name ("The left radius,").
_LABEL_WORDS = {"the", "a", "an", "left", "right", "bone", "curve", "tibial", "cartilage", "plate"}
# G-18: cartilage plates own their numbers too. "medial" alone may be a part of the femur.
_PLATE_WORDS = {
    "femoral_cartilage": ("femoral", "femur"),
    "medial_tibial_cartilage": ("medial",),
    "lateral_tibial_cartilage": ("lateral",),
}
_TIBIA = {"tibial", "tibia"}
_ENTITY_UNIT = {"bone": "_deg", "curve": "_deg", "plate": "_mm"}
# "1.9 mm against 2.1 mm": the number after such a word belongs to the other one (_compared_with)
_COMPARED = re.compile(r"\b(?:against|versus|vs\.?|compared (?:with|to)) $", re.I)
# G-18: numbers with a name of their own. They must be THAT number, not a rounding of any number
# in the same output ("grade 0" is also a rounding of the probability 0.02).
_NAMED_NUMBERS = {
    "grade": re.compile(r"\b(?:grade|KL|Kellgren[- ]Lawrence)\s*:?\s*(\d+(?:\.\d+)?)", re.I),
    "nosas_score": re.compile(r"\bNoSAS\b\D{0,12}(\d+(?:\.\d+)?)", re.I),
}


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
    for o in outputs:
        if o.get("structure") in _PLATE_WORDS:
            own = ents.setdefault(f"plate:{o['structure']}", [])
            own += _numbers(o) if o.get("status") == "OK" else []
    return ents


def _entity_words(entity: str) -> tuple[str, ...]:
    kind, name = entity.split(":", 1)
    if kind == "bone":
        return _BONE_WORDS.get(name, (name.lower(),))
    return (_CURVE_WORDS if kind == "curve" else _PLATE_WORDS)[name]


def _entities_named(text: str, ents: Mapping[str, list[float]]) -> set[str]:
    words = set(re.findall(r"[a-z]+", text.lower()))
    return {
        e for e in ents
        if words & set(_entity_words(e)) and ("_tibial_" not in e or words & _TIBIA)
    }  # fmt: skip


def _entity_spans(text: str, ents: Mapping[str, list[float]]) -> list[tuple[int, int, str]]:
    """(start, end, entity): the stretches of text whose numbers belong to one entity."""
    spans: list[tuple[int, int, str]] = []
    bounds = [0, *(m.end() for m in _SENTENCE_END.finditer(text)), len(text)]
    for a, b in zip(bounds, bounds[1:], strict=False):
        if _RESPECTIVELY.search(text, a, b):
            spans += _respectively_spans(text, a, b, ents)
        else:
            spans += _clause_spans(text, a, b, ents)
    return spans


def _respectively_spans(
    text: str, a: int, b: int, ents: Mapping[str, list[float]]
) -> list[tuple[int, int, str]]:
    """T-079: "Radius and ulna: 14.2° and 3.1° respectively" pairs by position: the i-th entity
    mention owns the i-th number of the list that ends at "respectively" (other numbers in the
    sentence, such as a probability, stay out of it), else the i-th number of the sentence.
    When neither count matches the mentions, the pairing is unknown and nothing is owned."""
    mentions = [
        e
        for w in re.finditer(r"[a-z]+", text[a:b].lower())
        for e in ents
        if w.group() in _entity_words(e)
    ]
    numbers = list(_NUMBER.finditer(text, a, b))
    word = _RESPECTIVELY.search(text, a, b)
    for nums in (_list_before(text, numbers, word.start() if word else a), numbers):
        if len(mentions) >= 2 and len(nums) == len(mentions):
            return [(n.start(), n.end(), e) for e, n in zip(mentions, nums, strict=True)]
    return []


def _list_before(text: str, numbers: list[re.Match], end: int) -> list[re.Match]:
    """The numbers of the list that ends at `end`: "14.2° and 3.1° respectively" -> 14.2, 3.1;
    in "(probability 0.93): 14.2° and 3.1°" the probability is not part of it."""
    run: list[re.Match] = []
    for n in reversed([n for n in numbers if n.end() <= end]):
        gap = _LIST_SEP if run else _LIST_END
        if not gap.fullmatch(text, n.end(), end):
            break
        run.insert(0, n)
        end = n.start()
    return run


def _is_label(clause: str, entity: str) -> bool:
    """A clause that only names the entity ("Radius," "The main curve,"), with no predicate."""
    words = set(re.findall(r"[a-z]+", clause.lower()))
    return not words - set(_entity_words(entity)) - _LABEL_WORDS


def _clause_spans(
    text: str, start: int, end: int, ents: Mapping[str, list[float]]
) -> list[tuple[int, int, str]]:
    """Clauses of one sentence end at commas. A clause naming one entity owns its numbers; a
    bare label also owns the unnamed clauses after it, up to the first one with a number."""
    spans: list[tuple[int, int, str]] = []
    bounds = [start, *(m.end() for m in _COMMA.finditer(text, start, end)), end]
    label: tuple[int, str] | None = None  # (start, entity) of a bare label awaiting its number
    for a, b in zip(bounds, bounds[1:], strict=False):
        clause = text[a:b]
        named = _entities_named(clause, ents)
        has_number = _NUMBER.search(clause) is not None
        if label is not None and not named:
            if has_number:
                spans.append((label[0], b, label[1]))
                label = None
            continue
        label = None
        if len(named) == 1:
            entity = next(iter(named))
            spans.append((a, b, entity))
            if not has_number and _is_label(clause, entity):
                label = (a, entity)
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


def _compared_with(text: str, start: int, ents: Mapping[str, list[float]]) -> set[str]:
    """ "The ulna is straighter than the radius: 3.1° against 14.2°." The entities of this sentence,
    when the number at `start` follows a word that compares; otherwise none."""
    if not _COMPARED.search(text, 0, start):
        return set()
    a = max((m.end() for m in _SENTENCE_END.finditer(text, 0, start)), default=0)
    end = _SENTENCE_END.search(text, start)
    return _entities_named(text[a : end.start() if end else len(text)], ents)


def _unit_suffix(text: str, end: int) -> str | None:
    m = _UNIT.match(text, end)
    if not m:
        return None
    u = m.group(1).lower()
    return next(s for k, s in _UNIT_SUFFIX.items() if u.startswith(k))


def _without_ids(text: str, ids: Iterable[str]) -> str:
    """The text without the case ids, whose digits and words are no claims. Whole ids only: the
    id "93" must not eat the end of "0.93" (T-083)."""
    for cid in sorted(filter(None, ids), key=len, reverse=True):
        text = re.sub(rf"(?<![\w.-]){re.escape(cid)}(?![\w-]|\.\d)", " ", text)
    return text


def _declared(finding: BaseModel, field: str) -> dict[str, Any]:
    """What report.py says about the source of a field (json_schema_extra)."""
    extra = type(finding).model_fields[field].json_schema_extra
    return extra if isinstance(extra, dict) else {}


def _source_keys(finding: BaseModel, field: str) -> set[str] | None:
    keys = _declared(finding, field).get("from")
    return set(keys) if keys else None


def _numeric_fields(finding: BaseModel) -> dict[str, float]:
    return {
        k: float(v)
        for k, v in finding.model_dump().items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    }


def _text_sources(finding: BaseModel) -> dict[str, set[str]]:
    """Text fields that are filled in and say which tool output keys they copy."""
    fields = {k: _source_keys(finding, k) for k, v in finding if isinstance(v, str)}
    return {k: keys for k, keys in fields.items() if keys}


def _strings_under(outputs: Iterable[Mapping], keys: set[str]) -> Iterable[str]:
    """The top-level text values of tool outputs under these keys."""
    return (o[k] for o in outputs for k in keys if isinstance(o.get(k), str))


def _subject(finding: BaseModel, cited: list[dict]) -> tuple[str | None, list[dict]]:
    """(the field that says what the finding is about, the cited outputs about that); without
    such a field every cited output counts (G-18)."""
    for field in type(finding).model_fields:
        about = _declared(finding, field).get("about")
        if about is not None:
            word, keys = getattr(finding, field), _source_keys(finding, field) or set()
            if word in about:
                return field, [o for o in cited if about[word] in o]
            return field, [o for o in cited if word in _strings_under([o], keys)]
    return None, cited


def _check_fields(finding: BaseModel, cited: list[dict], case_id: str) -> Iterable[tuple[str, str]]:
    """(code, detail) for every field whose value is not the one of its source."""
    subject, about = _subject(finding, cited)
    if subject and not about:
        yield "UNGROUNDED_FIELD", f"no cited output is about {getattr(finding, subject)!r}"
        about = cited  # one mistake, one violation
    pool = list(_numbers(cited))
    for field, val in _numeric_fields(finding).items():
        keys = _source_keys(finding, field)
        src = pool if keys is None else list(_values_under(cited, keys))
        if not any(is_rounding_of(val, s) for s in src):
            yield "UNGROUNDED_FIELD", f"{field}={val} not in cited outputs"
        elif keys and not any(is_rounding_of(val, s) for s in _values_under(about, keys)):
            word = getattr(finding, subject) if subject else None
            yield "REGION_MISMATCH", f"{field}={val} is not the value of {word!r}"
    for field, keys in _text_sources(finding).items():
        value = getattr(finding, field)
        if field != subject and value not in list(_strings_under(about, keys)):
            yield "UNGROUNDED_FIELD", f"{field}={value!r} not in cited outputs"
    for field in type(finding).model_fields:
        if _declared(finding, field).get("place"):
            value = getattr(finding, field)
            unknown = unknown_places(_without_ids(value, [case_id]), cited)
            if unknown:
                yield "UNGROUNDED_FIELD", f"{field}={value!r}: no cited output names {unknown}"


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
        v += [
            Violation(code=code, detail=f"finding {i}: {detail}")
            for code, detail in _check_fields(f, cited, report.case_id)
        ]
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
    text = _without_ids(report.impression, {report.case_id, *map(str, seen_cases)})
    ents = _entity_values(ok_outputs)
    spans = _entity_spans(text, ents) if ents else []
    for m in _NUMBER.finditer(text):
        val = float(m.group())
        suffix = _unit_suffix(text, m.end())
        if val in allowed_counts and suffix is None:  # a count, not "2°" (T-079)
            continue
        if not any(is_rounding_of(val, s) for s in all_numbers):
            v.append(
                Violation(
                    code="UNGROUNDED_NUMBER",
                    detail=f"impression states {m.group()} which no tool returned",
                )
            )
            continue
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
        compared = _compared_with(text, m.start(), ents)
        if any(is_rounding_of(val, s) for e in compared for s in ents[e]):
            continue
        others = [s for e, vals in ents.items() if e != owner for s in vals]
        kind, name = owner.split(":", 1)
        if suffix == _ENTITY_UNIT[kind] or any(is_rounding_of(val, s) for s in others):
            v.append(
                Violation(
                    code="ENTITY_MISMATCH",
                    detail=f"impression gives the {name} {m.group()}, but its measured "
                    f"value is {ents[owner] or 'none'} (T-074)",
                )
            )
    for key, named in _NAMED_NUMBERS.items():
        if any(key in o for o in ok_outputs):
            true = list(_values_under(ok_outputs, {key}))
            v += [
                Violation(
                    code="ENTITY_MISMATCH",
                    detail=f"impression states {m.group()!r}, but the tool's {key} is "
                    f"{true or 'none'} (G-18)",
                )
                for m in named.finditer(text)
                if not any(is_rounding_of(float(m.group(1)), s) for s in true)
            ]
    v += [
        Violation(code=code, detail=f"impression: {detail}")
        for code, detail in check_words(text, ok_outputs, _bone_angles(ok_outputs))
    ]
    return v
