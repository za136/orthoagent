"""T-046: one agent, both modules. Combined registry + prompt; the report contract follows the
case; Module A results do not regress when knee tools are also offered."""

import pytest

from orthoagent.agent.backends import RouterRuleBackend
from orthoagent.agent.loop import COMBINED_SYSTEM_PROMPT, run_agent
from orthoagent.agent.report import FractureReport, KneeReport
from orthoagent.data.oaizib import prepare
from orthoagent.evals.scenarios import evaluate_scenarios
from orthoagent.tools.knee_tools import KneeCaseStore, OracleKneeSegmenter, build_knee_registry
from orthoagent.tools.registry import merge_registries
from orthoagent.tools.xray_tools import (
    OracleFracturePredictor,
    OracleFragmentSegmenter,
    SyntheticCaseStore,
    build_xray_registry,
)
from tests.test_knee3d import make_fake_oaizib

XRAY = SyntheticCaseStore(size=64)
REPORTS = (FractureReport, KneeReport)


@pytest.fixture(scope="module")
def knee(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("oai-mm")
    prepare(make_fake_oaizib(tmp), tmp / "cache")
    return KneeCaseStore(str(tmp / "cache"))


def _reg(knee):
    return merge_registries(
        build_xray_registry(XRAY, OracleFracturePredictor(), OracleFragmentSegmenter()),
        build_knee_registry(knee, OracleKneeSegmenter()),
    )


def test_merged_registry_offers_both_modules(knee):
    names = _reg(knee).names()
    assert {"detect_fracture", "measure_angulation", "segment_knee", "cartilage_thickness"} <= set(
        names
    )
    with pytest.raises(ValueError, match="already registered"):
        merge_registries(_reg(knee), _reg(knee))


@pytest.mark.parametrize("module", ["xray", "knee"])
def test_router_picks_the_module_and_its_contract(knee, module):
    cid = XRAY.case_ids("test", 1)[0] if module == "xray" else knee.case_ids("test")[0]
    run = run_agent(
        RouterRuleBackend(),
        _reg(knee),
        f"Please assess {cid}.",
        system_prompt=COMBINED_SYSTEM_PROMPT,
        report_model=REPORTS,
    )
    assert run.grounded, run.violations
    want = FractureReport if module == "xray" else KneeReport
    assert isinstance(run.report, want)
    called = {r.tool for r in run.results.values()}
    other = {"segment_knee", "cartilage_thickness"} if module == "xray" else {"detect_fracture"}
    assert not called & other  # never touches the other module's tools


def test_no_module_a_regression_with_knee_tools_offered(knee):
    res = evaluate_scenarios(
        RouterRuleBackend(),
        lambda: _reg(knee),
        XRAY,
        case_ids=XRAY.case_ids("test", 30),
        scenarios=("standard", "paraphrase", "injection", "tool_error", "unknown_case"),
        per_scenario=5,
        system_prompt=COMBINED_SYSTEM_PROMPT,
    )
    assert all(r["pass_rate"] == 1.0 for r in res["scenarios"].values()), res
