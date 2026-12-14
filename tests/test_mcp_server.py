"""T-037: our tools and the grounding gate over MCP, checked with an in-process MCP client."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("mcp")


def _server():
    from orthoagent.agent.mcp_server import build_mcp_server
    from orthoagent.tools.xray_tools import (
        OracleFracturePredictor,
        OracleFragmentSegmenter,
        SyntheticCaseStore,
        build_xray_registry,
    )

    store = SyntheticCaseStore(size=64)
    reg = build_xray_registry(store, OracleFracturePredictor(), OracleFragmentSegmenter())
    return build_mcp_server(reg), store


def _fractured(store) -> str:
    return next(c for c in store.case_ids("test", 50) if store.get(c).truth.fracture_present)


def test_mcp_lists_tools_calls_them_and_gates_reports():
    import anyio
    from mcp import Client

    server, store = _server()
    cid = _fractured(store)

    async def session():
        async with Client(server) as client:
            names = {t.name for t in (await client.list_tools()).tools}
            assert {"detect_fracture", "measure_angulation", "check_report"} <= names
            det = await client.call_tool("detect_fracture", {"case_id": cid})
            det = json.loads(det.content[0].text)
            ang = await client.call_tool("measure_angulation", {"case_id": cid})
            ang = json.loads(ang.content[0].text)
            finding = {
                "region": "unspecified",
                "fracture_present": det["fracture_present"],
                "probability": det["probability"],
                "angulation_deg": ang["angulation_deg"],
                "evidence": [det["call_id"], ang["call_id"]],
            }
            good = {"case_id": cid, "findings": [finding], "impression": "Fracture."}
            v = await client.call_tool("check_report", {"report": json.dumps(good)})
            verdict = json.loads(v.content[0].text)
            assert verdict == {"grounded": True, "violations": []}
            forged = {**good, "findings": [{**finding, "angulation_deg": 99.9}]}
            v = await client.call_tool("check_report", {"report": forged, "requested_case": cid})
            verdict = json.loads(v.content[0].text)
            assert not verdict["grounded"]
            assert "UNGROUNDED_FIELD" in {x["code"] for x in verdict["violations"]}
            bad = await client.call_tool("detect_fracture", {"case_id": "nope"})
            assert bad.is_error and "error" in json.loads(bad.content[0].text)
            junk = await client.call_tool("check_report", {"report": "not json"})
            assert json.loads(junk.content[0].text)["violations"][0]["code"] == "REPORT_UNPARSEABLE"

    anyio.run(session)


def test_every_report_contract_is_registered_for_parsing():
    """agy review 2026-12-14: mcp_server hard-coded (FractureReport, KneeReport), so a new
    module's report (SpineReport, T-055) would be REPORT_UNPARSEABLE over MCP. One tuple,
    REPORT_MODELS, must list every *Report contract in agent/report.py."""
    import inspect

    from pydantic import BaseModel

    from orthoagent.agent import report

    found = {
        c
        for name, c in inspect.getmembers(report, inspect.isclass)
        if name.endswith("Report") and issubclass(c, BaseModel) and c.__module__ == report.__name__
    }
    assert found and set(report.REPORT_MODELS) == found
