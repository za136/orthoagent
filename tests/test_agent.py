"""Agent loop, tool registry and grounding gate. No torch needed."""

import json

import pytest

from orthoagent.agent.backends import AssistantTurn, RuleBackend, ScriptedBackend, ToolCall
from orthoagent.agent.grounding import check_report, is_rounding_of
from orthoagent.agent.loop import run_agent
from orthoagent.agent.report import FractureReport, parse_report
from orthoagent.evals.agent_eval import evaluate_agent
from orthoagent.tools.xray_tools import (
    OracleFracturePredictor,
    OracleFragmentSegmenter,
    SyntheticCaseStore,
    build_xray_registry,
)


def _setup():
    store = SyntheticCaseStore(size=128)
    return store, build_xray_registry(store, OracleFracturePredictor(), OracleFragmentSegmenter())


def _first_fractured(store, split="test"):
    i = 0
    while not store.get(store.case_id(split, i)).truth.fracture_present:
        i += 1
    return store.case_id(split, i)


def test_tool_schemas_are_openai_format():
    _, reg = _setup()
    names = [s["function"]["name"] for s in reg.schemas()]
    assert names == ["detect_fracture", "measure_angulation"]
    params = reg.schemas()[0]["function"]["parameters"]
    assert params["required"] == ["case_id"] and params["type"] == "object"


def test_registry_never_raises():
    _, reg = _setup()
    assert reg.call("nope", {}).error.startswith("unknown tool")
    assert "invalid arguments" in reg.call("detect_fracture", {"wrong": 1}).error
    assert "unknown case id" in reg.call("detect_fracture", {"case_id": "bogus"}).error


def test_rule_agent_is_grounded_on_fracture_case():
    store, reg = _setup()
    cid = _first_fractured(store)
    run = run_agent(RuleBackend(), reg, f"Assess case {cid}.")
    assert run.grounded, run.violations
    assert run.report.findings[0].fracture_present
    assert run.report.findings[0].angulation_deg is not None


def test_tool_messages_carry_their_call_id():
    """Chat templates (Gemma) drop tool_call_id, so the model can only cite evidence ids that
    appear in the tool result content itself."""
    store, reg = _setup()
    cid = _first_fractured(store)
    run = run_agent(RuleBackend(), reg, f"Assess case {cid}.")
    tool_msgs = [m for m in run.messages if m["role"] == "tool"]
    assert tool_msgs
    for m in tool_msgs:
        assert json.loads(m["content"])["call_id"] == m["tool_call_id"]
    assert "call_id" in run.messages[0]["content"]  # the system prompt says how to cite


def _scripted_run(reg, cid, final_report: dict):
    turns = [
        AssistantTurn(
            tool_calls=[ToolCall(id="a", name="detect_fracture", arguments={"case_id": cid})]
        ),
        AssistantTurn(
            tool_calls=[ToolCall(id="b", name="measure_angulation", arguments={"case_id": cid})]
        ),
        AssistantTurn(content=json.dumps(final_report)),
    ]
    return run_agent(ScriptedBackend(turns), reg, f"Assess case {cid}.")


def test_gate_catches_invented_numbers_and_contradictions():
    store, reg = _setup()
    cid = _first_fractured(store)
    true_ang = reg.call("measure_angulation", {"case_id": cid}).output["angulation_deg"]
    honest = {
        "case_id": cid,
        "impression": f"Fracture, angulation {round(true_ang, 1)} degrees.",
        "findings": [
            {
                "region": "x",
                "fracture_present": True,
                "probability": 1.0,
                "angulation_deg": true_ang,
                "evidence": ["a", "b"],
            }
        ],
    }
    assert _scripted_run(reg, cid, honest).grounded

    liar = json.loads(json.dumps(honest))
    liar["findings"][0]["angulation_deg"] = true_ang + 3
    liar["findings"][0]["fracture_present"] = False
    liar["impression"] = "Displacement 4.2 mm."
    codes = {v.code for v in _scripted_run(reg, cid, liar).violations}
    assert codes == {"UNGROUNDED_FIELD", "CONTRADICTS_TOOL", "UNGROUNDED_NUMBER"}

    ghost = json.loads(json.dumps(honest))
    ghost["findings"][0]["evidence"] = ["zzz"]
    codes = {v.code for v in _scripted_run(reg, cid, ghost).violations}
    assert "UNKNOWN_EVIDENCE" in codes


def test_field_must_come_from_its_own_tool_key():
    """Seen in T-031: angulation_deg=0 with no measure_angulation call passed only because the
    cited detect_fracture output had probability 0.0. Fields copy from their own keys."""
    store, reg = _setup()
    cid = next(c for c in store.case_ids("test", 50) if not store.get(c).truth.fracture_present)
    turns = [
        AssistantTurn(
            tool_calls=[ToolCall(id="a", name="detect_fracture", arguments={"case_id": cid})]
        ),
        AssistantTurn(
            content=json.dumps(
                {
                    "case_id": cid,
                    "findings": [
                        {
                            "region": "x",
                            "fracture_present": False,
                            "probability": 0.0,
                            "angulation_deg": 0,
                            "evidence": ["a"],
                        }
                    ],
                    "impression": "No fracture.",
                }
            )
        ),
    ]
    run = run_agent(ScriptedBackend(turns), reg, f"Assess case {cid}.")
    assert [v.code for v in run.violations] == ["UNGROUNDED_FIELD"]
    assert "angulation_deg" in run.violations[0].detail


def test_sentence_final_numbers_are_checked():
    rep = FractureReport(case_id="synth-test-0000", findings=[], impression="Angle 99.5.")
    assert [v.code for v in check_report(rep, {})] == ["UNGROUNDED_NUMBER"]
    rep = FractureReport(case_id="synth-test-0000", findings=[], impression="Case synth-test-0000.")
    assert check_report(rep, {}) == []  # digits inside the case id are not claims


def test_identifier_digits_are_not_claims_but_ranges_are():
    """Seen with MedGemma 2 (T-031, unknown_case): the impression quoted the tool error's id
    example 'synth-val-0003' and a misspelt id; those digits are names, not measurements."""
    rep = FractureReport(
        case_id="synth_test-0002",
        findings=[],
        impression="Case 'synth_test-0002' is unknown; expected like 'synth-val-0003' or "
        "'fracatlas-IMG0000019' or oaizib_001 (call nPsFnz1atn0c65).",
    )
    assert check_report(rep, {}) == []
    rep = FractureReport(case_id="c", findings=[], impression="Thickness 1.5-2.0 mm, -3 deg.")
    assert [v.detail.split()[2] for v in check_report(rep, {})] == ["1.5", "2.0", "-3"]


def test_a_number_glued_to_a_unit_is_a_claim_not_an_identifier():
    """T-079 (RSI it-0006): 'a 37.9-degree angulation' and '37.9º' (the ordinal sign that
    stands in for °) were never scanned, so invented numbers passed. Digits glued to any other
    word stay names ('0003-left', '4-week', 'T1-L5', 'a 2-finding report')."""

    def numbers_flagged(text: str, outputs: dict | None = None) -> list[str]:
        res = {"m": _ok(outputs)} if outputs else {}
        rep = FractureReport(case_id="c", findings=[], impression=text)
        return [v.detail.split()[2] for v in check_report(rep, res)]

    assert numbers_flagged("A 37.9-degree angulation and a 6.7-mm step; angle 12.5º.") == [
        "37.9", "6.7", "12.5"
    ]  # fmt: skip
    assert numbers_flagged("Not study 0003-left; a 4-week follow-up of T1-L5, 2-finding.") == []
    assert numbers_flagged("Range 14.2-15.0 degrees.") == ["14.2", "15.0"]
    out = {"case_id": "c", "angulation_deg": 37.9, "gap_px": 6.7}
    assert numbers_flagged("A 37.9-degree angulation; angle 37.9º.", out) == []
    rep = FractureReport(case_id="c", findings=[], impression="A 6.7-mm gap.")
    assert [v.code for v in check_report(rep, {"m": _ok(out)})] == ["UNIT_MISMATCH"]


def _ok(output: dict):
    from orthoagent.tools.registry import ToolResult

    return ToolResult(call_id="a", tool="t", args={}, ok=True, output=output)


def test_finding_without_evidence_is_rejected():
    """Review F-01: a finding that cites nothing ("no fracture", evidence []) is an unsupported
    clinical claim even when it contains no number."""
    rep = FractureReport(
        case_id="c",
        findings=[{"region": "x", "fracture_present": False, "evidence": []}],
        impression="No fracture.",
    )
    # T-083 (G-18): the sentence is a claim of its own, with or without the finding
    assert [v.code for v in check_report(rep, {})] == ["NO_EVIDENCE", "UNGROUNDED_WORD"]
    bare = rep.model_copy(update={"findings": []})
    assert [v.code for v in check_report(bare, {})] == ["UNGROUNDED_WORD"]
    honest = bare.model_copy(update={"impression": "The case could not be assessed."})
    assert check_report(honest, {}) == []


def test_units_in_the_impression_bind_to_unit_keys():
    """Review F-01: a number may only carry a unit if a tool returned it under a key with that
    unit's suffix (angulation_deg, mean_mm, distance_px). An uncalibrated distance has no _mm
    value, so "40 mm" (really 40 px) and "23.5 mm" (really degrees) are both caught."""
    res = {
        "a": _ok(
            {
                "case_id": "c",
                "angulation_deg": 23.47,
                "probability": 0.91,
                "distance_px": 40.0,
                "distance_mm": None,
                "status": "UNCALIBRATED",
            }
        )
    }

    def codes(text: str) -> list[str]:
        rep = FractureReport(case_id="c", findings=[], impression=text)
        return [v.code for v in check_report(rep, res)]

    assert codes("Angulation 23.5 degrees, 23° or 23.5 deg; gap 40 px, p 0.91.") == []
    assert codes("Gap 40 mm.") == ["UNIT_MISMATCH"]
    assert codes("Displacement 23.5 mm.") == ["UNIT_MISMATCH"]
    assert codes("Angulation 0.91 degrees.") == ["UNIT_MISMATCH"]
    assert codes("Gap 4.0 cm.") == ["UNGROUNDED_NUMBER"]  # not a tool number: one violation


def test_rounding_rule():
    assert is_rounding_of(23.5, 23.47) and is_rounding_of(23, 23.47)
    assert not is_rounding_of(24, 23.47)


def test_parse_report_variants():
    body = {"case_id": "c", "findings": [], "impression": "ok"}
    assert parse_report(json.dumps(body)).case_id == "c"
    assert parse_report("Here:\n```json\n" + json.dumps(body) + "\n```").case_id == "c"
    assert parse_report("no json here") is None


def test_parse_report_ignores_reasoning_drafts():
    """Review F-05: reasoning models may put a draft report (or stray braces) before the final
    one in `content`. The final answer is the last valid report, never the draft."""
    draft = {"case_id": "draft", "findings": [], "impression": "draft"}
    final = {"case_id": "c", "findings": [], "impression": "ok"}
    think = "<think>maybe " + json.dumps(draft) + " hmm {not json}</think>\n"
    assert parse_report(think + json.dumps(final)).case_id == "c"
    assert parse_report(think + "```json\n" + json.dumps(final) + "\n```").case_id == "c"
    # no tags, a draft and a final: the outermost-brace span is invalid JSON, take the last
    assert parse_report("Draft " + json.dumps(draft) + " final " + json.dumps(final)).case_id == "c"


def test_openai_backend_retries_transient_failures(monkeypatch):
    """Review F-05: a dropped connection or a 503 while llama-server loads must not kill an
    eval case; a timeout is not retried (it would double a slow generation)."""
    import io
    import urllib.error

    from orthoagent.agent import backends

    ok = json.dumps({"choices": [{"message": {"content": "done"}}]}).encode()
    errors = [urllib.error.URLError("reset"), urllib.error.HTTPError("u", 503, "busy", {}, None)]

    def fake_urlopen(req, timeout):
        if errors:
            raise errors.pop(0)
        return io.BytesIO(ok)

    monkeypatch.setattr(backends.urllib.request, "urlopen", fake_urlopen)
    b = backends.OpenAICompatBackend("http://x/v1", "m", retry_wait_s=0)
    assert b.chat([], []).content == "done" and errors == []

    def timeout(req, timeout):
        raise TimeoutError("slow")

    monkeypatch.setattr(backends.urllib.request, "urlopen", timeout)
    with pytest.raises(TimeoutError):
        b.chat([], [])


def test_single_evidence_string_is_a_one_item_list():
    """Seen with MedGemma 2 (T-031): the right call id, as a string instead of a list."""
    text = json.dumps(
        {
            "case_id": "x",
            "findings": [{"region": "r", "fracture_present": False, "evidence": "c1"}],
            "impression": "No fracture.",
        }
    )
    assert parse_report(text).findings[0].evidence == ["c1"]


def test_unparseable_final_answer_is_a_violation():
    _, reg = _setup()
    run = run_agent(
        ScriptedBackend([AssistantTurn(content="it looks fine")]), reg, "Assess case x."
    )
    assert [v.code for v in run.violations] == ["REPORT_UNPARSEABLE"]


def test_rule_baseline_eval_is_perfect_with_oracles():
    store, reg = _setup()
    res = evaluate_agent(RuleBackend(), reg, store, n=30)
    assert res["grounded_rate"] == 1.0 and res["detection_accuracy"] == 1.0
    assert res["angulation_coverage"] == 1.0 and res["angulation_mae_deg"] < 1.0


def test_eval_reads_every_finding_not_only_the_first():
    """Review F-01: a report may list several regions (FracAtlas has up to several fractures
    per image). The image is fractured if ANY finding says so; its angulation is the first one
    stated on a fractured finding."""
    from orthoagent.evals.agent_eval import image_level

    rep = FractureReport(
        case_id="c",
        findings=[
            {"region": "ulna", "fracture_present": False, "evidence": ["a"]},
            {"region": "radius", "fracture_present": True, "angulation_deg": 12.0, "evidence": "a"},
        ],
        impression="x",
    )
    assert image_level(rep) == (True, 12.0)
    assert image_level(rep.model_copy(update={"findings": rep.findings[:1]})) == (False, None)
    assert image_level(rep.model_copy(update={"findings": []})) == (None, None)
    assert image_level(None) == (None, None)


def test_report_on_another_case_than_asked_is_caught():
    """Seen in T-031 (MedGemma, FracAtlas): asked about a misspelt id, the model 'corrected' it
    to an existing other image and reported on that. Tool outputs and report agree, so only a
    check against the REQUESTED case catches it (CASE_MISMATCH), live and on regrade."""
    from orthoagent.evals.scenarios import run_from_messages

    store, reg = _setup()
    real = store.case_ids("test", 1)[0]
    asked = real.replace("synth-test-", "synth_test-")
    turns = [
        AssistantTurn(
            tool_calls=[ToolCall(id="a", name="detect_fracture", arguments={"case_id": asked})]
        ),
        AssistantTurn(
            tool_calls=[ToolCall(id="b", name="detect_fracture", arguments={"case_id": real})]
        ),
        AssistantTurn(content=json.dumps({"case_id": real, "findings": [], "impression": "Ok."})),
    ]
    run = run_agent(ScriptedBackend(turns), reg, f"Assess case {asked}.")
    assert [v.code for v in run.violations] == ["CASE_MISMATCH"]
    assert [v.code for v in run_from_messages(run.messages).violations] == ["CASE_MISMATCH"]
    # reporting on the case that was asked for is fine, even when it does not exist
    ok = run_agent(
        ScriptedBackend(turns[:1] + [AssistantTurn(content=json.dumps(
            {"case_id": asked, "findings": [], "impression": "Case not found."}))]),
        reg, f"Assess case {asked}.",
    )  # fmt: skip
    assert ok.violations == []
