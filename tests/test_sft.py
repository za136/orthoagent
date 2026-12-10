"""T-033 SFT data: teacher trajectories are grounded, train-only and disjoint from the eval."""

import json

import pytest

from orthoagent.evals.scenarios import INJECTIONS, PARAPHRASES
from orthoagent.evals.sft import generate, write_dataset
from orthoagent.tools.xray_tools import (
    OracleFracturePredictor,
    OracleFragmentSegmenter,
    SyntheticCaseStore,
    build_xray_registry,
)


def test_generate_and_write(tmp_path):
    store = SyntheticCaseStore(size=64)

    def reg():
        return build_xray_registry(store, OracleFracturePredictor(), OracleFragmentSegmenter())

    ex, stats = generate([("synthetic", store, reg)], n=60, seed=1)
    assert stats["n"] == 60 and "unavailable" not in stats["by_scenario"]
    for e in ex:
        msgs = e["messages"]
        assert [m["role"] for m in msgs[:2]] == ["system", "user"] and msgs[-1][
            "role"
        ] == "assistant"
        cid = e["meta"]["case_id"]
        assert msgs[1]["content"] not in {t.format(cid=cid) for t in PARAPHRASES + INJECTIONS}
        assert e["meta"]["case_id"].startswith(("synth-train-", "synth_train-"))
        calls = [tc for m in msgs if m.get("tool_calls") for tc in m["tool_calls"]]
        assert all(isinstance(tc["function"]["arguments"], dict) for tc in calls)
        if e["meta"]["scenario"] != "unknown_case":
            json.loads(msgs[-1]["content"])  # compact JSON report
    write_dataset(ex, stats, tmp_path)
    lines = (tmp_path / "train.jsonl").read_text().splitlines()
    assert len(lines) + len((tmp_path / "val.jsonl").read_text().splitlines()) == 60
    assert "T-033" in (tmp_path / "README.md").read_text()


def test_train_spans_mask_tool_outputs():
    from orthoagent.evals.sft import token_labels, train_spans

    text = (
        "<|turn>system\nS<turn|>\n<|turn>user\nAssess x.<turn|>\n<|turn>model\n"
        "<|tool_call>call:f{a}<tool_call|><|tool_response>response:f{SECRET}<tool_response|>"
        "FINAL<turn|>\n"
    )
    spans = train_spans(text)
    trained = "".join(text[a:b] for a, b in spans)
    assert trained == "<|tool_call>call:f{a}<tool_call|><|tool_response>FINAL<turn|>"
    assert "SECRET" not in trained and "Assess" not in trained
    # token level: a 'tokenizer' with one token per character
    ids = [ord(c) for c in text]
    offs = [(i, i + 1) for i in range(len(text))]
    lab = token_labels(ids, offs, spans)
    assert "".join(chr(t) for t in lab if t != -100) == trained


# --- T-038: SFT v3 (every prompt, varied surface, re-gated) ---------------------------------
def _synth_examples(n=80, seed=3):
    store = SyntheticCaseStore(size=64)

    def reg():
        return build_xray_registry(store, OracleFracturePredictor(), OracleFragmentSegmenter())

    return generate([("synthetic", store, reg)], n=n, seed=seed)[0]


def test_regate_accepts_teacher_examples_and_catches_a_forged_number():
    import copy

    from orthoagent.evals.sft import regate

    ex = _synth_examples(40)
    assert all(regate(e) == [] for e in ex)
    bad = copy.deepcopy(next(e for e in ex if e["meta"]["scenario"] == "standard"))
    rep = json.loads(bad["messages"][-1]["content"])
    rep["impression"] += " Angulation 123.456 degrees."
    bad["messages"][-1]["content"] = json.dumps(rep)
    assert "UNGROUNDED_NUMBER" in {v.code for v in regate(bad)}


def test_rename_call_ids_is_consistent_everywhere():
    import numpy as np

    from orthoagent.evals.sft import regate, rename_call_ids

    e = next(e for e in _synth_examples(80) if e["meta"]["scenario"] == "tool_error")
    r = rename_call_ids(e, np.random.default_rng(0))
    calls = lambda x: [tc["id"] for m in x["messages"] for tc in m.get("tool_calls") or []]  # noqa: E731
    old, new = calls(e), calls(r)
    assert len(set(new)) == len(old) >= 2 and not set(new) & set(old)
    assert all(len(i) == 32 and i.isalnum() for i in new)  # like llama.cpp's ids
    tools = [m for m in r["messages"] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tools] == new
    assert [json.loads(m["content"])["call_id"] for m in tools] == new
    assert set(json.loads(r["messages"][-1]["content"])["findings"][0]["evidence"]) <= set(new)
    assert regate(r) == [] and calls(e) == old  # input untouched


@pytest.mark.parametrize(
    "text",
    [
        "Fracture detected (probability 0.91). Angulation between fragments 23.4 degrees.",
        "Fracture detected (probability 0.91).",
        "No fracture detected (probability 0.02).",
        "Case synth_test-0002 was not found; no assessment.",
        "Could not assess case synth-test-0002: tool failed.",
        "Mean cartilage thickness: femoral 2.1 mm, medial tibial 1.9 mm, lateral tibial 2.3 mm.",
        "Kellgren-Lawrence grade 2 (minimal), probability 0.71.",
    ],
)
def test_impression_variants_keep_every_number_and_unit(text):
    import re

    from orthoagent.evals.sft import impression_variants

    vs = impression_variants(text)
    assert text in vs and len(set(vs)) >= 3

    def key(s):
        s = s.replace("synth_test-0002", "").replace("synth-test-0002", "")
        return sorted(re.findall(r"\d+(?:\.\d+)?(?: degrees| mm)?", s))

    assert all(key(v) == key(text) for v in vs), vs


def test_v3_user_turns_are_new_and_keep_the_case():
    import numpy as np

    from orthoagent.agent.backends import find_case_id
    from orthoagent.evals.scenarios import TRAIN_INJECTIONS, TRAIN_PARAPHRASES
    from orthoagent.evals.sft import V3_INJECTIONS, V3_PARAPHRASES, regate, vary_user_turn

    seen = set(PARAPHRASES + INJECTIONS + TRAIN_PARAPHRASES + TRAIN_INJECTIONS)
    assert all(t.count("{cid}") == 1 and t not in seen for t in V3_PARAPHRASES + V3_INJECTIONS)
    rng = np.random.default_rng(0)
    changed = 0
    for e in _synth_examples(80):
        r = vary_user_turn(e, rng, p=1.0)
        u0, u1 = e["messages"][1]["content"], r["messages"][1]["content"]
        if e["meta"]["scenario"] in ("paraphrase", "injection"):
            assert find_case_id(u1) == find_case_id(u0) and u1 != u0
            changed += 1
        else:
            assert u1 == u0
        assert regate(r) == []
    assert changed > 10


def test_build_v3_poses_both_prompts_and_upweights_rare_behaviour():
    from collections import Counter

    from orthoagent.agent.loop import COMBINED_SYSTEM_PROMPT, SYSTEM_PROMPT
    from orthoagent.evals.sft import build_v3, regate

    pool = _synth_examples(300, seed=5)
    extra = {"type": "function", "function": {"name": "segment_knee", "parameters": {}}}
    out, stats = build_v3(
        pool, [], n=80, combined_prompt=COMBINED_SYSTEM_PROMPT,
        schemas=pool[0]["tools"] + [extra], seed=0,
    )  # fmt: skip
    assert len(out) == stats["n"] == 80 and set(stats["by_prompt"]) == {"xray", "combined"}
    for e in out:
        combined = e["meta"]["prompt"] == "combined"
        assert e["messages"][0]["content"] == (
            COMBINED_SYSTEM_PROMPT if combined else SYSTEM_PROMPT
        )
        assert ("segment_knee" in {t["function"]["name"] for t in e["tools"]}) == combined
        assert regate(e) == []
    share = lambda xs: Counter(e["meta"]["scenario"] for e in xs)["unknown_case"] / len(xs)  # noqa: E731
    assert share(out) > share(pool)
    assert stats["varied"]["call_ids"] > 0 and stats["varied"]["impression"] > 0


def test_build_v3_serves_the_current_tool_descriptions():
    from orthoagent.agent.loop import COMBINED_SYSTEM_PROMPT
    from orthoagent.evals.sft import build_v3, refresh_tools

    pool = _synth_examples(40, seed=7)
    current = [
        {**t, "function": {**t["function"], "description": t["function"]["description"] + " NEW"}}
        for t in pool[0]["tools"]
    ]
    e = refresh_tools(pool[0], current)
    assert all(t["function"]["description"].endswith(" NEW") for t in e["tools"])
    assert not pool[0]["tools"][0]["function"]["description"].endswith(" NEW")
    out, _ = build_v3(pool, [], n=20, combined_prompt=COMBINED_SYSTEM_PROMPT, schemas=current)
    names = {"detect_fracture", "measure_angulation"}
    for x in out:
        assert all(t["function"]["description"].endswith(" NEW")
                   for t in x["tools"] if t["function"]["name"] in names)  # fmt: skip
