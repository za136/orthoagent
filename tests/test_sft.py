"""T-033 SFT data: teacher trajectories are grounded, train-only and disjoint from the eval."""

import json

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
