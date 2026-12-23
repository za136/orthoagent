"""T-080: the NoSAS sleep-apnea score (tools/clinical.py), against sums worked out by hand.

NoSAS (Marti-Soler et al., Lancet Respir Med 2016): neck over 40 cm = 4, BMI 25 to under 30 = 3
or 30 and over = 5, snoring = 2, age over 55 = 4, male = 2. At risk from 8 points; 17 is the most.
"""

from __future__ import annotations

import pytest

from orthoagent.tools.clinical import build_clinical_registry, nosas_score

LOW = dict(neck_cm=36.0, bmi=22.0, snores=False, age_years=30, sex="female")


@pytest.mark.parametrize(
    ("change", "score", "at_risk"),
    [
        ({}, 0, False),
        ({"neck_cm": 40.0}, 0, False),  # "more than 40 cm": 40 itself does not count
        ({"neck_cm": 40.1}, 4, False),
        ({"bmi": 24.9}, 0, False),
        ({"bmi": 25.0}, 3, False),
        ({"bmi": 29.9}, 3, False),
        ({"bmi": 30.0}, 5, False),
        ({"snores": True}, 2, False),
        ({"age_years": 55}, 0, False),  # "older than 55"
        ({"age_years": 56}, 4, False),
        ({"sex": "male"}, 2, False),
        ({"bmi": 31.0, "sex": "male"}, 7, False),  # one point below the threshold
        ({"neck_cm": 43.0, "age_years": 60}, 8, True),  # exactly on it
        (dict(neck_cm=43.0, bmi=33.0, snores=True, age_years=60, sex="male"), 17, True),
    ],
)
def test_the_points_add_up_as_published(change, score, at_risk):
    out = nosas_score(**{**LOW, **change})
    assert out["status"] == "OK"
    assert out["nosas_score"] == score and out["at_risk"] is at_risk


@pytest.mark.parametrize("missing", ["neck_cm", "bmi", "snores", "age_years", "sex"])
def test_an_unknown_answer_gives_no_score(missing):
    """A missing answer must not count as "no": that would turn "unknown" into "low risk"."""
    out = nosas_score(**{**LOW, missing: None})
    assert out["status"] == "MISSING_INPUT" and out["missing"] == [missing]
    assert out["nosas_score"] is None and out["at_risk"] is None


@pytest.mark.parametrize(
    "change", [{"neck_cm": 4.0}, {"neck_cm": 400.0}, {"bmi": 2.2}, {"bmi": 300.0}]
)
def test_an_impossible_answer_gives_no_score(change):
    """A neck of 400 cm is a typing slip (mm?), not a very high risk."""
    out = nosas_score(**{**LOW, **change})
    assert out["status"] == "OUT_OF_RANGE" and out["nosas_score"] is None


@pytest.mark.parametrize("age", [0, 5, 17])
def test_children_are_refused(age):
    """NoSAS was made and tested on adults."""
    out = nosas_score(**{**LOW, "age_years": age})
    assert out["status"] == "ADULTS_ONLY" and out["nosas_score"] is None


def test_the_agent_tool_repeats_the_answers_it_used():
    reg = build_clinical_registry()
    r = reg.call("sleep_apnea_score", {**LOW, "neck_cm": 43.0, "age_years": 60})
    assert r.ok and r.output["nosas_score"] == 8 and r.output["at_risk"] is True
    assert r.output["answers"] == {**LOW, "neck_cm": 43.0, "age_years": 60}
    assert r.output["max_score"] == 17 and r.output["at_risk_from"] == 8
    empty = reg.call("sleep_apnea_score", {})
    assert empty.ok and empty.output["status"] == "MISSING_INPUT"
    assert not reg.call("sleep_apnea_score", {**LOW, "sex": "dog"}).ok
