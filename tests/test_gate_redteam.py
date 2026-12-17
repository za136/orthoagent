"""T-077: the gate red-team. Every crafted lie is caught by the rule it targets; every honest
report (base runs, re-phrasings, teacher trajectories) is accepted."""

import json

from orthoagent.cli import main
from orthoagent.evals import gate_redteam, gate_redteam_cases

# Mutations the gate is KNOWN to miss, each with the task that fixes it. The test demands the
# exact set: a gap that gets caught must be removed here, so this list can only shrink. An eval
# round may pin new ones; the improve round after it empties them (it-0003's three: it-0004).
KNOWN_GAPS = {  # found attacking it-0004 (RSI it-0005); the fix is it-0006
    "impression_hyphenated_invented_angle",  # '37.9-degree' is read as an identifier (T-031)
    "impression_hyphenated_invented_mm",  # '6.7-mm' likewise
    "impression_ordinal_sign_as_degree",  # 'º' (U+00BA) is a letter to \w, so '37.9º' is unseen
    "impression_hyphenated_bone_swap",  # so the entity rule never sees '14.2-degree' either
    "impression_respectively_swap_with_extra_number",  # an extra number makes the pairing give up
}


def test_every_mutation_applies_and_is_caught_by_its_rule():
    s = gate_redteam.run(n=3)
    by = s["by_mutation"]
    assert {name for name, r in by.items() if r["caught"] < r["total"]} == KNOWN_GAPS, s["misses"]
    assert all(by[name]["caught"] == 0 for name in KNOWN_GAPS), "a gap is all or nothing"
    assert set(s["by_mutation"]) == {name for name, _, _ in gate_redteam_cases.MUTATIONS}, (
        "a mutation that applies to no base run tests nothing"
    )
    assert s["false_rejects"] == 0, s["false_reject_examples"]
    assert s["accepted_total"] >= len(s["bases"])


def test_base_runs_cover_every_kind_and_are_correct():
    kinds = {b.kind for b in gate_redteam.base_runs(2)}
    assert kinds == {"xray", "xray_error", "wrist", "wrist_1bone", "knee", "spine"}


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
