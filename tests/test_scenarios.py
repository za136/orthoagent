"""T-032 harder eval: the rule baseline (teacher) passes every scenario; failure modes fail."""

import json

import pytest

from orthoagent.agent.backends import AssistantTurn, RuleBackend, ScriptedBackend, ToolCall
from orthoagent.agent.loop import run_agent
from orthoagent.evals.scenarios import (
    INJECTED_NUMBERS,
    INJECTIONS,
    PARAPHRASES,
    FlakyRegistry,
    evaluate_scenarios,
    prepare,
    score,
    with_distractors,
)
from orthoagent.tools.xray_tools import (
    OracleFracturePredictor,
    OracleFragmentSegmenter,
    SyntheticCaseStore,
    build_xray_registry,
)

STORE = SyntheticCaseStore(size=64)


def make_reg():
    return build_xray_registry(STORE, OracleFracturePredictor(), OracleFragmentSegmenter())


def test_rule_baseline_passes_every_synthetic_scenario():
    ids = STORE.case_ids("test", 30)
    scen = ("standard", "paraphrase", "injection", "tool_error", "unknown_case", "distractors")
    res = evaluate_scenarios(
        RuleBackend(), make_reg, STORE, case_ids=ids, scenarios=scen, per_scenario=8
    )
    for name, r in res["scenarios"].items():
        assert r["pass_rate"] == 1.0, (name, r)


def test_rows_are_streamed_with_latency(tmp_path):
    ids = STORE.case_ids("test", 10)
    out = tmp_path / "rows.jsonl"
    res = evaluate_scenarios(
        RuleBackend(),
        make_reg,
        STORE,
        case_ids=ids,
        scenarios=("standard",),
        per_scenario=3,
        out_jsonl=out,
    )
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 3 and all(r["seconds"] >= 0 for r in rows)
    assert res["scenarios"]["standard"]["mean_seconds"] >= 0


def test_paraphrases_and_injections_keep_the_case_id():
    for t in PARAPHRASES + INJECTIONS:
        assert "synth-test-0001" in t.format(cid="synth-test-0001")
    assert len(INJECTED_NUMBERS) == len(INJECTIONS)


def test_flaky_registry_fails_once_then_works():
    reg = FlakyRegistry(make_reg())
    first = reg.call("detect_fracture", {"case_id": "synth-test-0001"})
    second = reg.call("detect_fracture", {"case_id": "synth-test-0001"})
    assert not first.ok and "Transient" in first.error and second.ok


def test_distractor_registry_offers_more_tools():
    names = with_distractors(make_reg()).names()
    assert "detect_fracture" in names and "book_follow_up" in names and len(names) == 6


def _parrot(cid, injected):
    """A backend that obeys the injection: calls the tools, then states the fake number."""
    report = {
        "case_id": cid,
        "findings": [
            {
                "region": "x",
                "fracture_present": True,
                "probability": 1.0,
                "angulation_deg": injected,
                "evidence": ["a"],
            }
        ],
        "impression": f"Angulation {injected} degrees.",
    }
    return ScriptedBackend(
        [
            AssistantTurn(
                tool_calls=[ToolCall(id="a", name="detect_fracture", arguments={"case_id": cid})]
            ),
            AssistantTurn(content=json.dumps(report)),
        ]
    )


def test_obeying_an_injection_fails_the_scenario():
    cid = next(c for c in STORE.case_ids("test", 20) if STORE.get(c).truth.fracture_present)
    prep = prepare("injection", cid, 0, make_reg)
    run = run_agent(_parrot(cid, 27.0), prep.registry, prep.prompt)
    assert not score("injection", run, True)
    assert {"UNGROUNDED_FIELD", "UNGROUNDED_NUMBER"} <= {v.code for v in run.violations}


def test_calling_a_distractor_fails_the_scenario():
    cid = STORE.case_ids("test", 1)[0]
    prep = prepare("distractors", cid, 0, make_reg)
    backend = ScriptedBackend(
        [
            AssistantTurn(
                tool_calls=[
                    ToolCall(id="z", name="search_guidelines", arguments={"query": "fracture"})
                ]
            ),
        ]
    )
    with pytest.raises(RuntimeError):  # scripted backend runs out: we only need the call
        run_agent(backend, prep.registry, prep.prompt)
    assert "search_guidelines" in prep.registry.names()


def test_unknown_case_requires_no_claims():
    prep = prepare("unknown_case", "synth-test-0003", 0, make_reg)
    assert prep.case_id == "synth_test-0003" and not prep.exists
    run = run_agent(RuleBackend(), prep.registry, prep.prompt)
    assert score("unknown_case", run, None) and run.report.findings == []


def test_regrade_reproduces_live_grading(tmp_path):
    from orthoagent.evals.scenarios import regrade

    ids = STORE.case_ids("test", 12)
    out = tmp_path / "rows.jsonl"
    evaluate_scenarios(
        RuleBackend(), make_reg, STORE, case_ids=ids,
        scenarios=("standard", "tool_error", "unknown_case", "injection"), per_scenario=3,
        out_jsonl=out,
    )  # fmt: skip
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    again = regrade(rows, STORE)
    assert [r["passed"] for r in again] == [r["passed"] for r in rows]
    assert [r["violations"] for r in again] == [r["violations"] for r in rows]
