"""T-077: the gate red-team. Every crafted lie is caught by the rule it targets; every honest
report (base runs, re-phrasings, teacher trajectories) is accepted."""

import json

from orthoagent.cli import main
from orthoagent.evals import gate_redteam, gate_redteam_cases

# Groups of mutations the gate is KNOWN to miss (a group is the part of a name before ":"), each
# with the task that fixes it. The test demands the exact set: a gap that gets caught must be
# removed here, so this list can only shrink. An eval round may pin new ones; the improve rounds
# after it empty them (it-0003's three: it-0004; it-0005's five: it-0006).
KNOWN_GAPS: set[str] = {
    # it-0007 (G-18), category fields of a finding
    *("region_no_tool_returned", "region_adds_a_bone", "structure_no_tool_measured"),
    *("structures_swapped", "plate_finding_with_another_plates_numbers"),
    *("status_no_tool_gave", "status_borrowed_from_another_tool", "kind_of_another_tool"),
    # it-0007 (G-18), sentences of the impression
    *("text_denies_the_fracture", "text_claims_a_fracture", "text_takes_its_verdict_back"),
    *("text_judges_a_fracture_nobody_looked_for", "text_denies_the_angulation"),
    *("text_invents_a_finding", "text_invents_a_fracture_type"),
    *("text_names_a_part_no_tool_returned", "text_calls_a_joint_healthy"),
    *("text_swaps_cartilage_plates", "text_measures_an_unmeasured_plate"),
    *("text_gives_another_arthritis_grade", "text_borrows_a_number_for_the_grade"),
    *("text_turns_the_jaw", "text_judges_the_bite", "text_turns_the_sleep_apnea_risk"),
    *("text_diagnoses_sleep_apnea", "text_borrows_a_number_for_the_sleep_score"),
}


def _group(name: str) -> str:
    return name.split(":")[0]


def test_every_mutation_applies_and_is_caught_by_its_rule():
    s = gate_redteam.run(n=3)
    by = s["by_mutation"]
    assert {_group(m) for m, r in by.items() if r["caught"] < r["total"]} == KNOWN_GAPS, s["misses"]
    assert all(r["caught"] == 0 for m, r in by.items() if _group(m) in KNOWN_GAPS), (
        "a gap is all or nothing, for its whole group"
    )
    assert set(s["by_mutation"]) == {name for name, _, _ in gate_redteam_cases.MUTATIONS}, (
        "a mutation that applies to no base run tests nothing"
    )
    assert s["false_rejects"] == 0, s["false_reject_examples"]
    assert s["accepted_total"] >= len(s["bases"])


def test_base_runs_cover_every_kind_and_are_correct():
    kinds = {b.kind for b in gate_redteam.base_runs(2)}
    assert kinds == {
        *("xray", "xray_error", "wrist", "wrist_1bone", "knee", "spine"),
        *("not_found", "knee_partial", "knee_xray", "face"),  # G-18: reports that speak in words
    }


def test_word_bases_hold_what_a_lie_in_words_needs():
    """G-18: a jaw pattern of each kind, a side, both answers about sleep apnea, every grade name,
    a plate without a measurement, and a case nobody looked at."""
    by: dict[str, list] = {}
    for b in gate_redteam.base_runs(2):
        by.setdefault(b.kind, []).append(b)

    def said(kind: str, key: str) -> list:
        return [o[key] for b in by[kind] for o in b.outputs() if key in o]

    assert said("face", "jaw_pattern") == ["CHIN_FORWARD", "CHIN_BACK", "WITHIN_USUAL_RANGE"]
    assert [v > 0 for v in said("face", "chin_offset_mm")] == [True, False]
    assert said("face", "at_risk") == [True, False, None]
    assert said("knee_xray", "grade_name") == ["none", "doubtful", "minimal", "moderate", "severe"]
    assert {"NOT_FOUND", "NO_BONE", "OK"} == set(said("knee_partial", "status"))
    assert all(not b.outputs() and not b.report.findings for b in by["not_found"])


def test_every_honest_sentence_applies_to_a_base_run():
    bases = gate_redteam.base_runs(3)
    for name, fn in gate_redteam_cases.MUST_ACCEPT:
        assert any(fn(b.report.model_dump(), b) for b in bases), f"{name} tests nothing"


def test_two_bone_angles_never_coincide():
    for i in range(200):
        r, u = gate_redteam.two_bone_angles(f"synth-test-{i:04d}")
        assert 12 <= r < 35 and 2 <= u < 10


def test_teacher_corpus_is_regraded_and_unmeasured_is_not_zero(tmp_path):
    from orthoagent.agent.backends import RuleBackend
    from orthoagent.agent.loop import run_agent

    store = gate_redteam.STORE
    cid = store.case_ids("test", 1)[0]
    reg = gate_redteam.build_xray_registry(
        store, gate_redteam.OracleFracturePredictor(), gate_redteam.OracleFragmentSegmenter()
    )
    run = run_agent(RuleBackend(), reg, f"Please assess case {cid}.")
    msgs = run.messages
    for m in msgs:  # SFT rows keep arguments as objects
        for tc in m.get("tool_calls") or []:
            tc["function"]["arguments"] = json.loads(tc["function"]["arguments"])
    good = tmp_path / "sft.jsonl"
    good.write_text(json.dumps({"messages": msgs, "meta": {}}) + "\n")
    assert gate_redteam.teacher_false_rejects([str(good)])[:2] == (1, 0)
    assert gate_redteam.teacher_false_rejects([str(tmp_path / "none-*.jsonl")])[:2] == (None, None)


def test_cli_writes_the_summary(tmp_path, capsys):
    out = tmp_path / "s" / "redteam.json"
    assert main(["gate-redteam", "--n", "2", "--summary", str(out)]) == 0
    s = json.loads(out.read_text())
    assert s["catch_rate"] == round(s["caught"] / s["total"], 4) and s["teacher_rows"] is None
    assert json.loads(capsys.readouterr().out)["total"] == s["total"]
