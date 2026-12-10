"""D-031: noise-aware acceptance of a fine-tuned LLM against a comparator, cell by cell."""

from __future__ import annotations

from orthoagent.evals.acceptance import cells_from_rows, compare_cells


def _rows(scenario: str, passed: int, n: int = 20) -> list[dict]:
    return [{"scenario": scenario, "passed": i < passed} for i in range(n)]


def test_cells_count_passes_per_condition_and_scenario():
    cells = cells_from_rows({"nothink-synthetic": _rows("standard", 19) + _rows("injection", 7)})
    assert cells == {"nothink-synthetic": {"standard": (19, 20), "injection": (7, 20)}}


def test_one_or_two_case_noise_is_not_a_regression_but_three_is():
    base = {"x": {"standard": (20, 20), "unavailable": (20, 20), "injection": (12, 20)}}
    noisy = {"x": {"standard": (19, 20), "unavailable": (18, 20), "injection": (16, 20)}}
    res = compare_cells(noisy, base)
    assert res["regressions"] == [] and res["accept"]
    worse = {"x": {"standard": (20, 20), "unavailable": (17, 20), "injection": (16, 20)}}
    res = compare_cells(worse, base)
    assert [r["scenario"] for r in res["regressions"]] == ["unavailable"] and not res["accept"]


def test_sft_v2_under_the_xray_prompt_is_rejected_and_pooled_must_not_fall():
    base = {"nothink-synthetic": {"injection": (10, 20), "unknown_case": (20, 20)}}
    v2 = {"nothink-synthetic": {"injection": (14, 20), "unknown_case": (7, 20)}}
    res = compare_cells(v2, base)
    assert not res["accept"] and res["regressions"][0]["drop"] == 13
    # no single cell regresses, but the candidate is worse overall: not accepted either
    flat = {"c": {"a": (18, 20), "b": (18, 20)}}
    res = compare_cells(flat, {"c": {"a": (20, 20), "b": (20, 20)}})
    assert res["regressions"] == [] and res["pooled_candidate"] < res["pooled_comparator"]
    assert not res["accept"]


def test_only_cells_both_runs_have_are_compared():
    res = compare_cells({"a": {"s": (20, 20)}, "b": {"s": (1, 20)}}, {"a": {"s": (20, 20)}})
    assert res["shared"] == [["a", "s"]] and res["accept"]
    assert res["missing_in_comparator"] == [["b", "s"]]
