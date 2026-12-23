"""T-068: the golden fixtures (tests/golden/) are what the TypeScript port must reproduce, so
they must always match the code, which stays the truth (D-045)."""

from __future__ import annotations

import builtins
import io
import json
from pathlib import Path

import numpy as np
import pytest

from orthoagent.evals import golden

GOLDEN = Path(__file__).parent / "golden"


def test_the_checked_in_fixtures_match_the_code():
    """A change that moves a number must regenerate them (`orthoagent golden`) in the same
    commit; the TS port then follows."""
    assert golden.check(GOLDEN) == []


def test_check_names_the_stale_case_and_the_cli_exits_1(tmp_path, capsys):
    from orthoagent.cli import main

    assert main(["golden", "--out", str(tmp_path)]) == 0
    assert main(["golden", "--check", "--out", str(tmp_path)]) == 0
    path = tmp_path / "cobb.json"
    data = json.loads(path.read_text())
    stale = data["cases"][1]
    stale["expected"]["main_deg"] += 1e-6  # beyond its tol of 1e-9
    path.write_text(golden.dumps(data))
    problems = golden.check(tmp_path)
    assert len(problems) == 1 and problems[0].startswith(f"cobb / {stale['name']}: $.main_deg")
    assert main(["golden", "--check", "--out", str(tmp_path)]) == 1
    (tmp_path / "heads.json").unlink()
    assert any(p.startswith("heads:") and "missing" in p for p in golden.check(tmp_path))
    capsys.readouterr()


def test_a_difference_within_a_cases_tol_is_not_stale(tmp_path):
    golden.write(tmp_path)
    path = tmp_path / "cobb.json"
    data = json.loads(path.read_text())
    data["cases"][1]["expected"]["main_deg"] += 1e-10
    path.write_text(golden.dumps(data))
    assert golden.check(tmp_path) == []


def test_matches_compares_structure_exactly_and_numbers_within_tol():
    m = golden.matches
    assert m({"a": [1.0, "x", None, True]}, {"a": [1.0 + 1e-10, "x", None, True]}, 1e-9) == []
    assert m(1.0, 1.1, 0.05) and m([1, 2], [1]) and m({"a": 1}, {"b": 1})
    assert m(True, 1) and m(None, 0.0) and m("NaN", float("nan"))
    assert m(0, 0.0) == [] and m(-0.0, 0.0) == []


def test_the_encoding_keeps_the_json_strict():
    values = [float("nan"), float("inf"), -float("inf"), np.float32(0.5), np.int64(3),
              np.bool_(True), (1, 2)]  # fmt: skip
    assert golden.enc(values) == ["NaN", "Infinity", "-Infinity", 0.5, 3, True, [1, 2]]
    with pytest.raises(ValueError, match="exact in float32"):
        golden.f32([0.1])
    m = np.array([[True, False], [False, True]])
    assert golden.mask_rows(m) == ["#.", ".#"] and (golden.rows_mask(["#.", ".#"]) == m).all()
    files = sorted(GOLDEN.glob("*.json"))
    assert [f.stem for f in files] == sorted(golden.FAMILIES)
    for f in files:  # no bare NaN or Infinity tokens: every JSON parser reads them
        golden._strict(f.read_text())


def test_building_the_fixtures_reads_no_file(monkeypatch):
    """Synthetic inputs only (D-023: no dataset row may enter git): the generator cannot even
    open one."""
    golden.build()  # load the lazy imports (scipy, Pillow) first

    def refuse(*a, **k):
        raise AssertionError(f"golden.build opened {a[:1]}")

    monkeypatch.setattr(builtins, "open", refuse)
    monkeypatch.setattr(io, "open", refuse)
    assert set(golden.build()) == set(golden.FAMILIES)


def test_the_fixtures_cover_every_status_and_branch():
    fams = golden.build()

    def expected(family: str, function: str) -> list:
        return [c["expected"] for c in fams[family]["cases"] if c["function"] == function]

    cobb = {e.get("status", "error") for e in expected("cobb", "cobb_angles")}
    assert cobb == {"OK", "TOO_FEW_VERTEBRAE", "INVALID_LANDMARKS", "NOT_ORDERED", "error"}
    bones = {d["status"] for e in expected("axes", "axis_bones") for d in e.values()}
    assert bones == {"OK", "NO_FRAGMENTS"} and None in expected("axes", "fragment_mask")
    fused = expected("fracture", "fuse_fracture")
    assert {e["fracture_present"] for e in fused} == {True, False}
    assert any("calibration" in e for e in fused) and any("calibration" not in e for e in fused)
    assert {e["status"] for e in expected("geometry", "displacement")} == {"OK", "UNCALIBRATED"}
    assert {"error": "ValueError"} in expected("geometry", "fit_axis")
    ones = {c["args"]["x"]: c["expected"] for c in fams["rounding"]["cases"]
            if c["args"]["ndigits"] == 1}  # fmt: skip
    assert ones[12.25] == 12.2  # a tie to even, where JavaScript's toFixed says 12.3
