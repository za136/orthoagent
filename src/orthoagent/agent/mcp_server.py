"""T-037 (D-024): our tools and the grounding gate over the Model Context Protocol.

Any MCP client (Claude Desktop/Code, an IDE, another agent framework) can call the same
deterministic tools our own agent loop uses, and then ask `check_report` whether its report
states only what those tools returned. The server keeps a ledger of every call it answered
(call_id -> result), so the gate judges a report against THIS session's tool results, exactly
as run_agent does for our loop:

    tools/list  -> every registry tool (its JSON schema) + check_report
    tools/call  -> {"call_id": ..., **tool output}   (an error result has isError = true)
    check_report(report, requested_case?) -> {"grounded": bool, "violations": [...]}

The ledger is per server instance: one stdio server = one client session.
`mcp` is an optional extra (uv sync --extra mcp); it is imported only when a server is built.
"""

from __future__ import annotations

import json
from typing import Any

from orthoagent.agent.grounding import Violation, check_report
from orthoagent.agent.report import REPORT_MODELS, parse_report
from orthoagent.tools.registry import ToolRegistry, ToolResult

CHECK_REPORT = "check_report"
CHECK_REPORT_DESCRIPTION = (
    "Grounding gate: checks a final report (JSON with case_id, findings[].evidence, impression) "
    "against the results of the tool calls made in this session. Every number must be copied "
    "from a cited tool result, and every verdict, finding and body part must be one that a tool "
    "returned (say 'not assessed' for the rest). Returns grounded (bool) and the violations. "
    "Call it before giving a report to anyone."
)
CHECK_REPORT_SCHEMA = {
    "type": "object",
    "properties": {
        "report": {
            "description": "The report: a JSON string or object (fracture or knee contract).",
            "anyOf": [{"type": "string"}, {"type": "object"}],
        },
        "requested_case": {
            "type": "string",
            "description": "The case id the user asked about (catches a report on another case).",
        },
    },
    "required": ["report"],
}


class GatedSession:
    """The tool ledger of one MCP session: calls go through the registry, results are kept for
    the gate. No MCP types here, so it is testable and reusable without the SDK."""

    def __init__(self, registry: ToolRegistry) -> None:
        self.registry = registry
        self.results: dict[str, ToolResult] = {}

    def call(self, name: str, args: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        """-> (what the client sees, ok)."""
        res = self.registry.call(name, args)
        self.results[res.call_id] = res
        return {"call_id": res.call_id, **res.for_llm()}, res.ok

    def check(self, report: Any, requested_case: str | None = None) -> dict[str, Any]:
        text = report if isinstance(report, str) else json.dumps(report)
        parsed = parse_report(text, REPORT_MODELS)
        if parsed is None:
            v = [Violation(code="REPORT_UNPARSEABLE", detail="not a valid report JSON")]
        else:
            v = check_report(parsed, self.results, requested_case)
        return {"grounded": not v, "violations": [x.model_dump() for x in v]}


def build_mcp_server(registry: ToolRegistry, name: str = "orthoagent"):
    """An MCP low-level Server exposing `registry` + check_report over one GatedSession."""
    import mcp_types as types
    from mcp.server.lowlevel import Server

    session = GatedSession(registry)

    def text(obj: Any, error: bool = False) -> types.CallToolResult:
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=json.dumps(obj))], is_error=error
        )

    async def list_tools(ctx, params) -> types.ListToolsResult:
        tools = [
            types.Tool(
                name=s["function"]["name"],
                description=s["function"]["description"],
                input_schema=s["function"]["parameters"],
            )
            for s in registry.schemas()
        ]
        tools.append(
            types.Tool(
                name=CHECK_REPORT,
                description=CHECK_REPORT_DESCRIPTION,
                input_schema=CHECK_REPORT_SCHEMA,
            )
        )
        return types.ListToolsResult(tools=tools)

    async def call_tool(ctx, params) -> types.CallToolResult:
        args = dict(params.arguments or {})
        if params.name == CHECK_REPORT:
            if "report" not in args:
                return text({"error": "check_report needs 'report'"}, error=True)
            return text(session.check(args["report"], args.get("requested_case")))
        if params.name not in registry.names():
            return text({"error": f"unknown tool {params.name!r}"}, error=True)
        out, ok = session.call(params.name, args)
        return text(out, error=not ok)

    server = Server(
        name,
        instructions=(
            "Musculoskeletal imaging tools (orthoagent). You cannot see images: learn about a case "
            "only from these tools, copy numbers exactly, cite call_ids as evidence, and run "
            "check_report on your final report."
        ),
        on_list_tools=list_tools,
        on_call_tool=call_tool,
    )
    server.orthoagent_session = session  # for tests and debugging
    return server


async def serve_stdio(registry: ToolRegistry) -> None:  # pragma: no cover - real stdio
    from mcp.server.stdio import stdio_server

    server = build_mcp_server(registry)
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())
