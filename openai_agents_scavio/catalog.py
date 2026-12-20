"""Every Scavio endpoint for the OpenAI Agents SDK, from the Scavio SDK's built-in tool list.

    from agents import Agent
    from openai_agents_scavio import get_scavio_agent_tools, get_scavio_platform_tools

    # Three tools that reach all 2,400+ endpoints: the agent searches, reads the inputs, calls.
    agent = Agent(name="Research", tools=get_scavio_agent_tools())

    # Or every endpoint of a few platforms as its own tool.
    agent = Agent(name="Retail", tools=get_scavio_platform_tools(["costco", "walmart"]))

Both read the tool list bundled with the `scavio` package (``client.tools``), so they cover
endpoints that have no hand-written tool in ``get_scavio_tools``. Searching and reading a
tool's details are free; calling a tool bills that endpoint's credits.
"""

import asyncio
import json
from typing import Any, Callable, Dict, Iterable, List, Optional, Union

from agents import FunctionTool
from scavio import ScavioClient


def _tool_name(name: str) -> str:
    """Catalog name -> tool name: prefixed so it cannot clash, hyphens made underscores."""
    return "scavio_" + name.replace("-", "_")


def _function_tool(name: str, description: str, schema: Dict[str, Any], run: Callable[[Dict[str, Any]], Dict[str, Any]]) -> FunctionTool:
    async def on_invoke(_ctx: Any, args_json: str) -> Dict[str, Any]:
        try:
            args = json.loads(args_json) if args_json else {}
        except json.JSONDecodeError as exc:
            return {"error": f"arguments are not valid JSON: {exc}"}
        return await asyncio.to_thread(run, args if isinstance(args, dict) else {})

    return FunctionTool(
        name=name,
        description=description,
        params_json_schema=schema,
        on_invoke_tool=on_invoke,
        strict_json_schema=False,
    )


def get_scavio_agent_tools(api_key: Optional[str] = None, *, client: Optional[ScavioClient] = None) -> List[FunctionTool]:
    """search_tools, get_tool_details and call_tool: three tools that give an agent every Scavio endpoint.

    The agent describes the data it needs, reads the inputs of the tool it picked, and calls
    it. Errors come back as ``{"error": ...}`` for the model to read; an input the API refuses
    returns the tool's schema and is not charged.

    Args:
        api_key: Scavio API key. Falls back to the SCAVIO_API_KEY env var.
        client: An existing ScavioClient to use instead.
    """
    client = client or ScavioClient(api_key=api_key)
    return [
        _function_tool(spec["name"], spec["description"], spec["parameters"], lambda args, n=spec["name"]: client.tools.run_agent_tool(n, args))
        for spec in client.tools.agent_tools("json_schema")
    ]


def get_scavio_platform_tools(
    platforms: Union[str, Iterable[str]],
    api_key: Optional[str] = None,
    *,
    client: Optional[ScavioClient] = None,
) -> List[FunctionTool]:
    """Every endpoint of the named platforms as its own tool, e.g. ``["costco", "walmart"]``.

    Tool names are ``scavio_<platform>_<endpoint>`` (``scavio_costco_gas``); descriptions state the
    credit cost and the parameters are the endpoint's own JSON Schema. Platform names accept the
    usual spellings ("Home Depot", "twitter"). Keep the list short: each tool's definition is sent
    to the model on every turn.

    Args:
        platforms: One platform or several. ``scavio.tool_catalog.platforms()`` lists them all.
        api_key: Scavio API key. Falls back to the SCAVIO_API_KEY env var.
        client: An existing ScavioClient to use instead.
    """
    client = client or ScavioClient(api_key=api_key)
    tools = []
    for d in client.tools.definitions(platforms=platforms, format="json_schema"):

        def run(args: Dict[str, Any], name: str = d["name"]) -> Dict[str, Any]:
            try:
                return client.tools.call(name, args)
            except Exception as exc:  # noqa: BLE001 - surface errors to the agent
                return {"error": str(exc)}

        tools.append(_function_tool(_tool_name(d["name"]), d["description"], d["parameters"], run))
    return tools
