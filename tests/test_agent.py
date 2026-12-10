"""Agent loop, tool registry and grounding gate. No torch needed."""

import json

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


def test_rounding_rule():
    assert is_rounding_of(23.5, 23.47) and is_rounding_of(23, 23.47)
    assert not is_rounding_of(24, 23.47)


def test_parse_report_variants():
    body = {"case_id": "c", "findings": [], "impression": "ok"}
    assert parse_report(json.dumps(body)).case_id == "c"
    assert parse_report("Here:\n```json\n" + json.dumps(body) + "\n```").case_id == "c"
    assert parse_report("no json here") is None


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
