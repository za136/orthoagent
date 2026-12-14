"""DeLong's paired AUROC test (evals/compare.py): two models scored on the same images."""

from __future__ import annotations

import json

import numpy as np
import pytest

from orthoagent.evals.compare import compare_rows, delong_paired, mann_whitney_auc


def test_auc_is_the_share_of_positive_negative_pairs_ranked_right_ties_half():
    y = np.array([1, 1, 0, 0, 0, 1])
    s = np.array([0.9, 0.4, 0.4, 0.1, 0.3, 0.8])
    assert mann_whitney_auc(s, y) == pytest.approx(8.5 / 9)


def test_identical_models_differ_by_nothing():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 80)
    s = rng.random(80)
    r = delong_paired(y, s, s.copy())
    assert r["delta"] == 0.0 and r["se"] == 0.0 and r["p"] == 1.0
    assert r["ci95"] == [0.0, 0.0]


def test_a_clearly_better_model_is_significant_and_swapping_flips_the_sign():
    rng = np.random.default_rng(1)
    y = np.repeat([0, 1], 200)
    good = y + rng.normal(0, 0.5, y.size)
    poor = y + rng.normal(0, 3.0, y.size)
    r = delong_paired(y, good, poor)
    assert r["auroc_a"] > 0.9 and r["delta"] > 0.2 and r["p"] < 1e-6 and r["ci95"][0] > 0
    s = delong_paired(y, poor, good)
    assert s["delta"] == pytest.approx(-r["delta"]) and s["p"] == pytest.approx(r["p"])
    assert s["se"] == pytest.approx(r["se"])


def test_delong_se_agrees_with_a_stratified_bootstrap():
    rng = np.random.default_rng(2)
    y = np.repeat([0, 1], [240, 60])  # FracAtlas-test-like imbalance
    a = y * 1.2 + rng.normal(0, 1, y.size)
    b = 0.6 * a + 0.8 * (y * 1.0 + rng.normal(0, 1, y.size))  # correlated with a
    r = delong_paired(y, a, b)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    deltas = []
    for _ in range(1500):
        i = np.concatenate([rng.choice(pos, pos.size), rng.choice(neg, neg.size)])
        deltas.append(mann_whitney_auc(a[i], y[i]) - mann_whitney_auc(b[i], y[i]))
    assert r["se"] == pytest.approx(float(np.std(deltas)), rel=0.15)


def test_compare_rows_joins_on_id_and_breaks_down_by_group(tmp_path):
    rng = np.random.default_rng(3)
    rows_a, rows_b = [], []
    for i in range(120):
        y = int(i % 3 == 0)
        meta = {"id": f"IMG{i}", "label": y, "region": "hand" if i < 60 else "leg",
                "views": ["frontal"] if i % 2 else ["lateral"], "hardware": False}  # fmt: skip
        rows_a.append({**meta, "score": y + rng.normal(0, 0.4)})
        rows_b.append({**meta, "score": y + rng.normal(0, 1.5)})
    res = compare_rows(rows_a, rows_b[::-1], by=("region", "view"))  # order must not matter
    assert res["n"] == 120 and res["n_positive"] == 40
    assert res["overall"]["delta"] > 0 and set(res["by_region"]) == {"hand", "leg"}
    assert set(res["by_view"]) == {"frontal", "lateral"}
    json.dumps(res)  # serialisable as is
    bad = [{**r, "label": 1 - r["label"]} if r["id"] == "IMG5" else r for r in rows_b]
    with pytest.raises(ValueError, match="label"):
        compare_rows(rows_a, bad)
    with pytest.raises(ValueError, match="ids"):
        compare_rows(rows_a, rows_b[:-1])


def test_a_group_with_one_class_reports_no_auroc():
    rows = [{"id": str(i), "label": int(i < 5), "region": "hip" if i >= 5 else "hand",
             "views": [], "hardware": False, "score": float(i % 4)} for i in range(12)]  # fmt: skip
    res = compare_rows(rows, rows, by=("region",))
    assert res["by_region"]["hip"] == {"n": 7, "n_positive": 0, "note": "one class only"}


def test_cli_compare_auroc_writes_named_results(tmp_path, capsys):
    from orthoagent.cli import main

    rng = np.random.default_rng(4)
    files = {}
    for name, noise in (("r18", 0.5), ("graz", 1.0)):
        rows = [{"id": f"IMG{i}", "label": int(i % 4 == 0), "region": "hand", "views": ["frontal"],
                 "hardware": False, "score": float(int(i % 4 == 0) + rng.normal(0, noise))}
                for i in range(80)]  # fmt: skip
        files[name] = tmp_path / f"{name}.jsonl"
        files[name].write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "cmp.json"
    argv = ["compare-auroc", "--a", str(files["r18"]), "--b", str(files["graz"]),
            "--names", "r18", "graz", "--out", str(out)]  # fmt: skip
    assert main(argv) == 0
    res = json.loads(out.read_text())
    assert res["names"] == ["r18", "graz"] and res["overall"]["n_positive"] == 20
    assert "r18" in capsys.readouterr().out


def test_a_group_with_few_of_a_class_carries_a_caution():
    rng = np.random.default_rng(5)
    y = np.array([1] * 3 + [0] * 30)
    rows = [{"id": str(i), "label": int(v), "region": "mixed", "views": [], "hardware": False,
             "score": float(v + rng.normal(0, 1))} for i, v in enumerate(y)]  # fmt: skip
    res = compare_rows(rows, [{**r, "score": -r["score"]} for r in rows], by=("region",))
    assert "caution" in res["by_region"]["mixed"] and "caution" in res["overall"]
