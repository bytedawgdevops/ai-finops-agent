"""Step 5: expose the read-only tools over MCP (stdio). Written for the mcp Python SDK 2.x.

With mcp 1.x use: from mcp.server.fastmcp import FastMCP as MCPServer
"""

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from finops import tools

server = MCPServer(
    name="finops-tools",
    instructions="Read-only AI FinOps tools. Every figure you report must come from a tool result. "
    "Dates are ISO (YYYY-MM-DD). Amounts are in the currency each result reports.",
)
RO = ToolAnnotations(readOnlyHint=True, idempotentHint=True, openWorldHint=False)


@server.tool(annotations=RO)
def get_spend(start: str, end: str, group_by: str = "team") -> dict:
    """AI spend (effective cost) between start and end, grouped by team, application or resource_id.
    Untagged spend is returned as an 'Unallocated' row."""
    return tools.get_spend(start, end, group_by)


@server.tool(annotations=RO)
def get_usage(start: str, end: str, group_by: str = "application", metric: str = "input_tokens") -> dict:
    """Token or request volumes. metric: input_tokens, output_tokens, cached_input_tokens or requests."""
    return tools.get_usage(start, end, group_by, metric)


@server.tool(annotations=RO)
def daily_spend(start: str, end: str, group_by: str = "team") -> dict:
    """AI spend per day between start and end, split by team, application or resource_id (for trends)."""
    return tools.daily_spend(start, end, group_by)


@server.tool(annotations=RO)
def unit_cost(application: str, metric: str, start: str, end: str) -> dict:
    """Unit economics for one application vs the prior period of equal length.
    metric: cost_per_request, cost_per_1k_tokens or tokens_per_request."""
    return tools.unit_cost(application, metric, start, end)


@server.tool(annotations=RO)
def detect_anomalies(start: str, end: str, group_by: str = "application") -> dict:
    """Cost spikes per day in the window, using a robust z-score against the same weekday
    over the previous 8 weeks. Each anomaly includes its likely driver."""
    return tools.detect_anomalies(start, end, group_by)


@server.tool(annotations=RO)
def capacity_check(resource_id: str, start: str, end: str) -> dict:
    """Peak utilization and fallback share for a provisioned deployment, with a sizing recommendation."""
    return tools.capacity_check(resource_id, start, end)


@server.tool(annotations=RO)
def scan_optimizations(start: str, end: str) -> dict:
    """Ranked optimization opportunities (caching, model right-sizing, token reduction) with
    estimated monthly savings and the quality risk of each."""
    return tools.scan_optimizations(start, end)


@server.tool(annotations=RO)
def forecast(application: str, horizon_months: int = 3, saving_pct: float = 0.0, price_change_pct: float = 0.0) -> dict:
    """Monthly cost forecast with a low-high band. saving_pct = expected saving from approved
    optimizations; price_change_pct = assumed price change (negative for a drop)."""
    return tools.forecast(application, horizon_months, saving_pct, price_change_pct)


if __name__ == "__main__":
    server.run("stdio")
