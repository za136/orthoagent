"""T-031/T-034: one markdown table from LLM eval results stored on the Hub (llm_eval.sh output).

Downloads <results repo>/llm_eval/<TAG>/ for each tag, re-grades every scenario JSONL with the
CURRENT gate (orthoagent.evals.scenarios.regrade, so gate fixes apply without a GPU rerun),
and prints pass rates per scenario, the grounded rate, mean seconds per case, and how many
unknown_case answers were silent (no report at all, which passes but explains nothing).
Knee rows (eval-knee-agent) have no trajectories; their summaries are read as stored.

    uv run python scripts/analysis/llm_table.py medgemma2-e4b-q4 gemma4-e4b-base gemma4-e4b-sft \
        [--out docs/experiments/T-031/] [--repo Zainul123/orthoagent-runs]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from orthoagent.evals.scenarios import SCENARIOS, regrade

SHORT = {"standard": "std", "paraphrase": "para", "injection": "inj", "tool_error": "err",
         "unknown_case": "unk", "distractors": "dist", "unavailable": "unav"}  # fmt: skip


def store_for(name: str):
    from orthoagent.tools.xray_tools import SyntheticCaseStore

    if "fracatlas" in name:
        from orthoagent.data.fracatlas import ensure_cache
        from orthoagent.tools.xray_tools import FracAtlasCaseStore

        return FracAtlasCaseStore(str(ensure_cache("data/fracatlas-448", None)))
    return SyntheticCaseStore(size=64)


def scenario_row(label: str, rows: list[dict]) -> str:
    cells = []
    for s in SCENARIOS:
        rs = [r for r in rows if r["scenario"] == s]
        cells.append(f"{sum(r['passed'] for r in rs)}/{len(rs)}" if rs else "–")
    n = len(rows)
    grounded = sum(r["grounded"] for r in rows) / n if n else 0
    secs = [r["seconds"] for r in rows if r.get("seconds") is not None]
    silent = sum(r["scenario"] == "unknown_case" and not r.get("final_text") for r in rows)
    mean_s = f"{sum(secs) / len(secs):.0f}" if secs else "–"
    return f"| {label} | " + " | ".join(cells) + f" | {grounded:.2f} | {mean_s} | {silent} |"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--repo", default="Zainul123/orthoagent-runs")
    ap.add_argument("--out", default=None, help="also copy the regraded rows + table here")
    ap.add_argument(
        "--compare", nargs=2, metavar=("COMPARATOR", "CANDIDATE"), default=None,
        help="D-031 verdict: CANDIDATE tag vs COMPARATOR tag, cell by cell (both in TAGS)",
    )  # fmt: skip
    ap.add_argument("--only", default="", help="--compare only conditions containing this")
    args = ap.parse_args()
    from huggingface_hub import snapshot_download

    head = (
        "| run | " + " | ".join(SHORT[s] for s in SCENARIOS) + " | grounded | s/case | silent unk |"
    )
    lines = [head, "|" + "---|" * (len(SCENARIOS) + 4)]
    knee = [
        "| run | grounded | coverage | MAE femoral / medial / lateral (mm) |",
        "|---|---|---|---|",
    ]
    by_tag: dict[str, dict[str, list[dict]]] = {}
    for tag in args.tags:
        d = Path(snapshot_download(args.repo, allow_patterns=[f"llm_eval/{tag}/*"]))
        d = d / "llm_eval" / tag
        for f in sorted(d.glob("*.jsonl")):
            if f.stem.endswith("knee"):
                continue
            rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
            new = regrade(rows, store_for(f.stem))
            lines.append(scenario_row(f.stem, new))
            by_tag.setdefault(tag, {})[f.stem.removeprefix(f"{tag}-")] = new
            if args.out:
                out = Path(args.out)
                out.mkdir(parents=True, exist_ok=True)
                (out / f"{f.stem}.regraded.jsonl").write_text(
                    "".join(
                        json.dumps({k: v for k, v in r.items() if k != "messages"}) + "\n"
                        for r in new
                    )  # fmt: skip
                )
        for f in sorted(d.glob("*knee.json")):
            s = json.loads(f.read_text())
            mae = s.get("thickness_mae_mm", {})
            plates = ("femoral_cartilage", "medial_tibial_cartilage", "lateral_tibial_cartilage")
            m = " / ".join(f"{mae.get(k, float('nan')):.2f}" for k in plates)
            cov = s.get("coverage")
            cov = f"{cov:.2f}" if isinstance(cov, (int, float)) else json.dumps(cov)
            knee.append(f"| {f.stem} | {s.get('grounded_rate', 0):.2f} | {cov} | {m} |")
    text = "\n".join(lines) + ("\n\n" + "\n".join(knee) if len(knee) > 2 else "")
    if args.compare:
        keep = {t: {c: r for c, r in d.items() if args.only in c} for t, d in by_tag.items()}
        text += "\n\n" + verdict(keep, *args.compare)
    print(text)
    if args.out:
        (Path(args.out) / "table.md").write_text(text + "\n")


def verdict(by_tag: dict, comparator: str, candidate: str) -> str:
    """D-031: no cell more than 10 points worse, and pooled pass rate not lower."""
    from orthoagent.evals.acceptance import cells_from_rows, compare_cells

    res = compare_cells(cells_from_rows(by_tag[candidate]), cells_from_rows(by_tag[comparator]))
    word = "ACCEPT" if res["accept"] else "REJECT"
    out = [
        f"**D-031 verdict: {candidate} vs {comparator}: {word}**",
        f"pooled pass rate {res['pooled_candidate']:.3f} vs {res['pooled_comparator']:.3f} "
        f"over {len(res['shared'])} shared cells",
    ]
    for r in res["regressions"]:
        out.append(
            f"- regression: {r['condition']} / {r['scenario']}: "
            f"{r['candidate'][0]}/{r['candidate'][1]} vs {r['comparator'][0]}/{r['comparator'][1]}"
        )
    if res["missing_in_comparator"]:
        out.append(f"(not compared, comparator lacks them: {res['missing_in_comparator']})")
    return "\n".join(out)


if __name__ == "__main__":
    main()
