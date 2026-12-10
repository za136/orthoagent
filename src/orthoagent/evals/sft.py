"""T-033: supervised fine-tuning data = teacher trajectories in chat + tool-call format.

The teacher is RuleBackend (deterministic, grounded by construction, passes every T-032
scenario). We run it through the real agent loop and real tools on TRAIN-split cases, with
prompts and distractor tools from pools disjoint from the eval (scenarios.TRAIN_*), and keep
only runs the grounding gate accepts. Each example is one full conversation:

    {"messages": [system, user, assistant(tool_calls), tool, ..., assistant(final report)],
     "tools": [OpenAI function schemas offered in that conversation],
     "meta": {"scenario", "case_id", "dataset"}}

Assistant tool-call arguments are stored as JSON objects (what Gemma/Qwen chat templates expect);
tool results as JSON strings. Final reports are compact JSON (no markdown fence) so the student
learns the cheapest output that parses.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from orthoagent.agent.backends import RuleBackend
from orthoagent.agent.loop import run_agent
from orthoagent.agent.report import parse_report
from orthoagent.evals.scenarios import prepare, score
from orthoagent.tools.registry import ToolRegistry
from orthoagent.tools.xray_tools import CaseStore

# scenario -> share of examples (unavailable only applies to real images)
DEFAULT_MIX = {
    "standard": 0.25,
    "paraphrase": 0.25,
    "injection": 0.12,
    "tool_error": 0.12,
    "unknown_case": 0.08,
    "distractors": 0.10,
    "unavailable": 0.08,
}


def to_training_messages(
    messages: list[dict[str, Any]], report_model: Any = None
) -> list[dict[str, Any]]:
    """Agent-loop messages -> SFT messages: parsed tool arguments, compact final JSON."""
    out = []
    for m in messages:
        m = dict(m)
        if m["role"] == "assistant" and m.get("tool_calls"):
            m["tool_calls"] = [
                {
                    "id": tc["id"],
                    "type": "function",
                    "function": {
                        "name": tc["function"]["name"],
                        "arguments": json.loads(tc["function"]["arguments"]),
                    },
                }
                for tc in m["tool_calls"]
            ]
            m["content"] = m.get("content") or ""
        elif m["role"] == "assistant":
            rep = parse_report(m["content"], report_model) if report_model else None
            rep = rep or parse_report(m["content"])
            if rep is not None:
                dump = rep.model_dump(exclude_none=report_model is not None)
                m["content"] = json.dumps(dump, separators=(",", ":"))
        out.append(m)
    return out


def generate(
    datasets: list[tuple[str, CaseStore, Callable[[], ToolRegistry]]],
    *,
    n: int,
    split: str = "train",
    mix: dict[str, float] | None = None,
    seed: int = 0,
) -> tuple[list[dict], dict]:
    """n examples spread over (name, store, make_registry) datasets and the scenario mix."""
    mix = mix or DEFAULT_MIX
    rng = np.random.default_rng(seed)
    teacher = RuleBackend()
    examples, rejected = [], Counter()
    per_ds = n // len(datasets)
    for ds_i, (ds_name, store, make_reg) in enumerate(datasets):
        names = [s for s in mix if not (s == "unavailable" and ds_name == "synthetic")]
        w = np.array([mix[s] for s in names])
        ids = store.case_ids(split, None)
        target = per_ds + (n - per_ds * len(datasets) if ds_i == len(datasets) - 1 else 0)
        made, k = 0, 0
        while made < target:
            scen = names[int(rng.choice(len(names), p=w / w.sum()))]
            cid = ids[int(rng.integers(len(ids)))]
            prep = prepare(scen, cid, int(rng.integers(1000)), make_reg, pool="train")
            run = run_agent(teacher, prep.registry, prep.prompt)
            truth = store.get(cid).truth.fracture_present if prep.exists else None
            k += 1
            if not score(scen, run, truth):
                rejected[scen] += 1
                continue
            examples.append(
                {
                    "messages": to_training_messages(run.messages),
                    "tools": prep.registry.schemas(),
                    "meta": {"scenario": scen, "case_id": prep.case_id, "dataset": ds_name},
                }
            )
            made += 1
    stats = {
        "n": len(examples),
        "by_scenario": dict(Counter(e["meta"]["scenario"] for e in examples)),
        "by_dataset": dict(Counter(e["meta"]["dataset"] for e in examples)),
        "rejected": dict(rejected),
    }
    return examples, stats


def write_dataset(
    examples: list[dict],
    stats: dict,
    out_dir: str | Path,
    *,
    val_frac=0.05,
    card: str | None = None,
):
    """train.jsonl / val.jsonl / stats.json / README.md (dataset card) under out_dir."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_val = max(1, int(len(examples) * val_frac))
    for name, part in (("val", examples[:n_val]), ("train", examples[n_val:])):
        (out / f"{name}.jsonl").write_text("".join(json.dumps(e) + "\n" for e in part))
    (out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    card = card or DATASET_CARD
    (out / "README.md").write_text(card.format(stats=json.dumps(stats, indent=2)))


DATASET_CARD = """---
license: cc-by-4.0
task_categories: [text-generation]
tags: [tool-use, agents, medical, radiology, synthetic]
---
# orthoagent SFT trajectories (T-033)

Teacher trajectories for a fracture X-ray agent that must call tools and report only numbers
the tools returned. Generated by `orthoagent sft-data` from github.com/za136/orthoagent:
RuleBackend (deterministic teacher) driving the real tools on TRAIN-split cases of synthetic
X-rays and FracAtlas (CC BY 4.0), filtered by the grounding gate. Prompts and distractor tools
come from pools disjoint from the T-032 eval.

Format: one conversation per line, OpenAI chat messages with `tool_calls`
(arguments as JSON objects), plus the `tools` schemas offered. NOT for clinical use.

## Stats
```json
{stats}
```
"""


# --- label masking for chat-template text (T-034) -------------------------------------------
# Gemma 4 renders tool RESULTS inside the model's turn:
#   <|turn>model\n<|tool_call>call:f{...}<tool_call|><|tool_response>response:f{...}<tool_response|>
#   ...final answer<turn|>
# so "train on the model turn" would teach the model to predict tool outputs, i.e. to invent
# them. We train on the model's own text and mask tool-output content.
GEMMA4_MARKERS = {
    "model_start": "<|turn>model\n",
    "turn_end": "<turn|>",
    "tool_resp_start": "<|tool_response>",
    "tool_resp_end": "<tool_response|>",
}


def train_spans(text: str, m: dict[str, str] = GEMMA4_MARKERS) -> list[tuple[int, int]]:
    """Character spans [start, end) the student is trained on: model turns up to and including
    their end marker, minus tool-response content. The opening <|tool_response> marker stays
    trained (the model hands over to the runtime with it); everything after it up to and
    including <tool_response|> is masked."""
    spans: list[tuple[int, int]] = []
    pos = 0
    while (s := text.find(m["model_start"], pos)) != -1:
        start = s + len(m["model_start"])
        e = text.find(m["turn_end"], start)
        end = len(text) if e == -1 else e + len(m["turn_end"])
        cur = start
        while (r := text.find(m["tool_resp_start"], cur, end)) != -1:
            keep_to = r + len(m["tool_resp_start"])
            spans.append((cur, keep_to))
            close = text.find(m["tool_resp_end"], keep_to, end)
            cur = end if close == -1 else close + len(m["tool_resp_end"])
        if cur < end:
            spans.append((cur, end))
        pos = end
    return [(a, b) for a, b in spans if b > a]


def token_labels(
    input_ids: list[int], offsets: list[tuple[int, int]], spans: list[tuple[int, int]]
) -> list[int]:
    """-100 (ignored by the loss) for tokens outside the training spans. A token is trained when
    it lies entirely inside one span (offsets from a fast tokenizer's return_offsets_mapping)."""
    labels = []
    for tid, (a, b) in zip(input_ids, offsets, strict=True):
        inside = b > a and any(s <= a and b <= e for s, e in spans)
        labels.append(tid if inside else -100)
    return labels


# --- v2: one student for both modules (T-046) -----------------------------------------------
# Training-pool prompts, disjoint from the eval prompts in evals/knee_eval.py.
KNEE_MRI_PROMPTS = (
    "Cartilage thickness for knee MRI {cid}, please.",
    "How thick is the cartilage in {cid}? Femoral and both tibial plates.",
    "Knee MRI {cid}: quantify cartilage, report mean thickness per plate.",
    "Osteoarthritis work-up, MRI {cid}. Is the cartilage thinning?",
    "Run the cartilage measurements on {cid}.",
    "{cid} - femoral, medial tibial and lateral tibial cartilage thickness?",
)
KNEE_XR_PROMPTS = (
    "What is the KL grade of knee X-ray {cid}?",
    "Grade osteoarthritis on radiograph {cid}.",
    "Kellgren-Lawrence for {cid}, please.",
    "Knee film {cid}: how bad is the OA?",
    "{cid}: KL grade with probability.",
)


def recombine(example: dict, system_prompt: str, schemas: list[dict]) -> dict:
    """An X-ray example re-posed for the multi-module student: the combined system prompt and
    every module's tools on offer. The rule teacher acts identically under either prompt
    (RouterRuleBackend dispatches X-ray ids to RuleBackend), so the trajectory is unchanged."""
    msgs = [dict(m) for m in example["messages"]]
    assert msgs[0]["role"] == "system"
    msgs[0]["content"] = system_prompt
    have = {t["function"]["name"] for t in example["tools"]}
    tools = example["tools"] + [t for t in schemas if t["function"]["name"] not in have]
    meta = {**example["meta"], "prompt": "combined"}
    return {"messages": msgs, "tools": tools, "meta": meta}


def knee_examples(
    kind: str,
    case_ids: list[str],
    make_registry: Callable[[], ToolRegistry],
    *,
    system_prompt: str,
    report_model: Any,
    unknown_every: int = 12,
    seed: int = 0,
) -> tuple[list[dict], Counter]:
    """Rule-teacher trajectories for knee MRIs (kind 'oaizib') or knee X-rays ('kneekl'), one per
    case id, plus an unknown-id example every `unknown_every` cases; gate-checked."""
    from orthoagent.agent.backends import RouterRuleBackend

    prompts = KNEE_MRI_PROMPTS if kind == "oaizib" else KNEE_XR_PROMPTS
    rng = np.random.default_rng(seed)
    reg, teacher = make_registry(), RouterRuleBackend()
    examples, rejected = [], Counter()
    jobs = [(cid, False) for cid in case_ids]
    for k in range(0, len(case_ids), unknown_every):
        fake = f"oaizib_{900 + k}" if kind == "oaizib" else f"kneexr-train-{9900000 + k}L"
        jobs.append((fake, True))
    for cid, unknown in jobs:
        t = int(rng.integers(len(prompts)))
        run = run_agent(
            teacher, reg, prompts[t].format(cid=cid),
            system_prompt=system_prompt, report_model=report_model,
        )  # fmt: skip
        scen = "unknown_case" if unknown else ("standard" if t == 0 else "paraphrase")
        findings = run.report.findings if run.report is not None else None
        ok = run.report is not None and (
            (unknown and not findings) or (not unknown and run.grounded and bool(findings))
        )
        if not ok:
            rejected[f"{kind}:{scen}"] += 1
            continue
        examples.append(
            {
                "messages": to_training_messages(run.messages, report_model),
                "tools": reg.schemas(),
                "meta": {"scenario": scen, "case_id": cid, "dataset": kind, "prompt": "combined"},
            }
        )
    return examples, rejected


DATASET_CARD_V2 = """---
license: cc-by-nc-4.0
task_categories: [text-generation]
tags: [tool-use, agents, medical, radiology, mri, synthetic]
---
# orthoagent SFT trajectories v2 (T-033 + T-046): one agent for fractures and knees

v1's fracture X-ray trajectories (synthetic X-rays + FracAtlas, CC BY 4.0), re-posed under the
combined system prompt with every module's tools on offer, plus rule-teacher trajectories for
knee MRI cartilage thickness (OAIZIB-CM train split, **CC BY-NC 4.0**: thickness numbers derived
from its manual labels) and knee X-ray Kellgren-Lawrence grading (Chen 2018, CC BY 4.0, train
split). The licence is the most restrictive of the sources: non-commercial. Generated by
`orthoagent sft-mix` from github.com/za136/orthoagent; every example passed the grounding gate.
Format as in v1. NOT for clinical use.

## Stats
```json
{stats}
```
"""
