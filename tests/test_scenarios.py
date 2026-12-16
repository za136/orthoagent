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


# ------------------------------------------------ T-039: the eval harness as an RFT sampler
def test_sampling_mode_uses_train_prompts_repeats_and_records_tools(tmp_path):
    from orthoagent.evals.scenarios import TRAIN_PARAPHRASES

    ids = STORE.case_ids("train", 10)
    out = tmp_path / "rows.jsonl"
    evaluate_scenarios(
        RuleBackend(), make_reg, STORE, case_ids=ids, scenarios=("paraphrase", "distractors"),
        per_scenario=3, out_jsonl=out, prompts="train", repeats=2, with_tools=True,
    )  # fmt: skip
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 12 and sorted({r["repeat"] for r in rows}) == [0, 1]
    para = [r for r in rows if r["scenario"] == "paraphrase"]
    assert all(
        any(r["prompt"] == t.format(cid=r["case_id"]) for t in TRAIN_PARAPHRASES) for r in para
    )
    assert not any(r["prompt"] == t.format(cid=r["case_id"]) for r in para for t in PARAPHRASES)
    plain = {s["function"]["name"] for s in make_reg().schemas()}
    dis = next(r for r in rows if r["scenario"] == "distractors")
    assert plain < {s["function"]["name"] for s in dis["tools"]}  # the tools actually offered
    # the default stays the eval harness: eval prompts, one run per case, no tools in rows
    evaluate_scenarios(
        RuleBackend(), make_reg, STORE, case_ids=ids, scenarios=("paraphrase",),
        per_scenario=3, out_jsonl=out,
    )  # fmt: skip
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 3 and "tools" not in rows[0] and rows[0]["repeat"] == 0


def test_cli_temperature_reaches_the_openai_backend():
    from orthoagent.cli import _backend, build_parser

    args = build_parser().parse_args(
        [
            "eval-scenarios",
            "--backend",
            "openai",
            "--model",
            "m",
            "--base-url",
            "http://x/v1",
            "--temperature",
            "0.8",
        ]  # fmt: skip
    )
    assert _backend(args).temperature == 0.8


def test_passing_runs_become_sft_examples(tmp_path):
    from orthoagent.evals.sft import examples_from_runs, regate

    ids = STORE.case_ids("train", 10)
    out = tmp_path / "rows.jsonl"
    evaluate_scenarios(
        RuleBackend(), make_reg, STORE, case_ids=ids,
        scenarios=("standard", "injection", "unknown_case"), per_scenario=3, out_jsonl=out,
        prompts="train", repeats=2, with_tools=True,
    )  # fmt: skip
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    rows[0] = {**rows[0], "passed": False}  # a failed sample is never training data
    ex, stats = examples_from_runs(rows, max_per_request=1)
    # the rule teacher is deterministic: each request's two repeats are identical, so one stays
    assert len(ex) == 9 and stats["dropped"] == {"failed": 1, "duplicate": 8}
    assert {e["meta"]["scenario"] for e in ex} == {"standard", "injection", "unknown_case"}
    for e in ex:
        assert e["meta"]["source"] == "rft" and e["meta"]["prompt"] == "xray"
        assert e["meta"]["dataset"] == "synthetic" and e["tools"] and not regate(e)
        assert e["messages"][0]["role"] == "system"
    with pytest.raises(ValueError, match="with-tools"):
        examples_from_runs([{**rows[1], "tools": None}])


def test_sft_from_runs_mixes_the_samples_into_the_base_data(tmp_path):
    """A ReST-EM round restarts from the base model on teacher data + filtered samples: the
    base dataset's splits are kept whole, the new examples are split into val/train, and the
    training set is shuffled."""
    from orthoagent.cli import main

    ids = STORE.case_ids("train", 10)
    rows = tmp_path / "rows.jsonl"
    evaluate_scenarios(
        RuleBackend(), make_reg, STORE, case_ids=ids, scenarios=("standard", "injection"),
        per_scenario=5, out_jsonl=rows, prompts="train", with_tools=True,
    )  # fmt: skip
    base = tmp_path / "v3"
    base.mkdir()
    for split, n in (("train", 30), ("val", 3)):
        ex = [{"messages": [], "tools": [], "meta": {"base": f"{split}{i}"}} for i in range(n)]
        (base / f"{split}.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ex))
    out = tmp_path / "rft1"
    argv = ["sft-from-runs", "--rows", str(rows), "--out", str(out), "--base-data", str(base)]
    assert main([*argv, "--val-frac", "0.2"]) == 0
    split = {
        s: [json.loads(x) for x in (out / f"{s}.jsonl").read_text().splitlines()]
        for s in ("train", "val")
    }
    stats = json.loads((out / "stats.json").read_text())
    assert stats["n"] == 10 and stats["base"] == {"train": 30, "val": 3}
    assert (stats["train"], stats["val"]) == (38, 5)  # 2 of the 10 new examples go to val
    assert sorted(e["meta"]["base"] for e in split["train"] if "base" in e["meta"]) == sorted(
        f"train{i}" for i in range(30)
    )
    assert sum("base" in e["meta"] for e in split["val"]) == 3
    assert sum(e["meta"].get("source") == "rft" for e in split["val"]) == 2
    assert [e["meta"].get("base") for e in split["train"][:30]] != [f"train{i}" for i in range(30)]
    assert "license: cc-by-nc-4.0" in (out / "README.md").read_text()


# ------------------------------------------------ T-039 lesson: guard metrics for behaviour drift


def _turns_repeating_detect(case_id: str, times: int) -> list[AssistantTurn]:
    call = [ToolCall(id=f"d{i}", name="detect_fracture", arguments={"case_id": case_id})
            for i in range(times)]  # fmt: skip
    final = {"case_id": case_id, "findings": [], "impression": "Not assessed."}
    return [AssistantTurn(tool_calls=[c]) for c in call] + [
        AssistantTurn(content=json.dumps(final))
    ]


def test_duplicate_calls_count_repeats_of_a_successful_call():
    cid = STORE.case_ids("test", 1)[0]
    run = run_agent(ScriptedBackend(_turns_repeating_detect(cid, 3)), make_reg(), f"Case {cid}")
    assert run.duplicate_calls == 2
    flaky = run_agent(ScriptedBackend(_turns_repeating_detect(cid, 2)), FlakyRegistry(make_reg()),
                      f"Case {cid}")  # fmt: skip
    assert flaky.duplicate_calls == 0, "a retry after an error is not a duplicate"


def _replay_first_call(messages: list[dict]) -> list[dict]:
    """The first tool call and its result once more, with fresh ids (what rft1 did)."""
    i = next(k for k, m in enumerate(messages) if m["role"] == "assistant" and m.get("tool_calls"))
    tcs = [{**tc, "id": tc["id"] + "-again"} for tc in messages[i]["tool_calls"]]
    again = [{**messages[i], "tool_calls": tcs}, {**messages[i + 1], "tool_call_id": tcs[0]["id"]}]
    return messages[: i + 2] + again + messages[i + 2 :]


def test_scenario_summary_reports_duplicate_calls_and_mean_turns(tmp_path):
    from orthoagent.evals.scenarios import regrade, summarize_scenarios

    ids = STORE.case_ids("test", 10)
    out = tmp_path / "rows.jsonl"
    s = evaluate_scenarios(
        RuleBackend(),
        make_reg,
        STORE,
        case_ids=ids,
        scenarios=("standard", "tool_error"),
        per_scenario=3,
        out_jsonl=out,
    )
    assert s["duplicate_call_rate"] == 0.0 and s["mean_turns"] > 2
    assert s["scenarios"]["tool_error"]["duplicate_call_rate"] == 0.0
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    rows[0]["messages"] = _replay_first_call(rows[0]["messages"])
    looped = summarize_scenarios(regrade(rows, STORE), "x")
    assert looped["scenarios"]["standard"]["duplicate_call_rate"] > 0
    legacy = summarize_scenarios([{k: v for k, v in r.items() if k != "duplicate_calls"}
                                  for r in rows], "old")  # fmt: skip
    assert legacy["duplicate_call_rate"] is None, "old rows without the count are not 0"


def test_samples_that_repeat_a_successful_call_are_not_training_data(tmp_path):
    """T-039: 100 of rft1's 676 kept samples repeated a call, and fine-tuning taught the habit
    (160/400 eval runs). Rows saved before `duplicate_calls` existed are checked from messages."""
    from orthoagent.evals.sft import examples_from_runs

    out, ids = tmp_path / "rows.jsonl", STORE.case_ids("train", 4)
    evaluate_scenarios(
        RuleBackend(), make_reg, STORE, case_ids=ids, scenarios=("standard",), per_scenario=3,
        out_jsonl=out, prompts="train", with_tools=True,
    )  # fmt: skip
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 3 and all(r["duplicate_calls"] == 0 for r in rows)
    flagged = {**rows[0], "duplicate_calls": 1}
    legacy = {k: v for k, v in rows[1].items() if k != "duplicate_calls"}
    legacy["messages"] = _replay_first_call(legacy["messages"])
    ex, stats = examples_from_runs([flagged, legacy, rows[2]])
    assert len(ex) == 1 and stats["dropped"] == {"repeats": 2}
