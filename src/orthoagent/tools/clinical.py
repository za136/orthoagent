"""Published clinical scores as deterministic tools (IDEAS M-1; the first one came with T-080).

Each score names its source and its limits, and never guesses: an answer nobody gave is
MISSING_INPUT, not "no".
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from orthoagent.tools.registry import Tool, ToolRegistry

NOSAS_AT_RISK_FROM = 8
NOSAS_MAX = 17
NOSAS_SOURCE = "NoSAS, Marti-Soler et al. 2016, doi:10.1016/S2213-2600(16)30075-3"
_NECK_CM = (20.0, 80.0)  # outside: a typing slip or another unit
_BMI = (10.0, 100.0)


def nosas_score(
    *,
    neck_cm: float | None,
    bmi: float | None,
    snores: bool | None,
    age_years: int | None,
    sex: Literal["male", "female"] | None,
) -> dict:
    """Risk of moderate or severe sleep apnea from five answers: 0 to 17 points, at risk from 8.

    Neck over 40 cm: 4. BMI 25 to under 30: 3, 30 and over: 5. Snoring: 2. Over 55 years: 4.
    Male: 2. Made on a Swiss population cohort and checked on a Brazilian one (AUC 0.74 and
    0.81). It says who should have a sleep study; it does not diagnose or exclude sleep apnea.
    """
    answers = {
        "neck_cm": neck_cm,
        "bmi": bmi,
        "snores": snores,
        "age_years": age_years,
        "sex": sex,
    }
    out = {
        "status": "OK",
        "nosas_score": None,
        "at_risk": None,
        "at_risk_from": NOSAS_AT_RISK_FROM,
        "max_score": NOSAS_MAX,
        "answers": answers,
        "source": NOSAS_SOURCE,
    }
    missing = [k for k, v in answers.items() if v is None]
    if missing:
        return {**out, "status": "MISSING_INPUT", "missing": missing}
    if age_years < 18:
        return {**out, "status": "ADULTS_ONLY"}
    if not (_NECK_CM[0] <= neck_cm <= _NECK_CM[1] and _BMI[0] <= bmi <= _BMI[1]):
        return {**out, "status": "OUT_OF_RANGE"}
    score = 4 * (neck_cm > 40) + 2 * bool(snores) + 4 * (age_years > 55) + 2 * (sex == "male")
    score += 5 if bmi >= 30 else 3 if bmi >= 25 else 0
    return {**out, "nosas_score": score, "at_risk": score >= NOSAS_AT_RISK_FROM}


class NoSASParams(BaseModel):
    neck_cm: float | None = Field(None, description="Neck circumference in cm; null if unknown.")
    bmi: float | None = Field(None, description="Body mass index, kg/m2; null if unknown.")
    snores: bool | None = Field(None, description="Does the person snore? null if unknown.")
    age_years: int | None = Field(None, description="Age in years; null if unknown.")
    sex: Literal["male", "female"] | None = Field(None, description="null if unknown.")


def build_clinical_registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(
        Tool(
            name="sleep_apnea_score",
            description=(
                "NoSAS score for the risk of sleep apnea in adults, from the user's own answers "
                "(neck, BMI, snoring, age, sex). Pass null for an answer the user did not give. "
                "It cannot be read from a photo."
            ),
            params=NoSASParams,
            fn=lambda p: nosas_score(**p.model_dump()),
        )
    )
    return reg
