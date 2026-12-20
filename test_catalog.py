"""Tests for the catalog tools. HTTP is stubbed at the Scavio SDK's transport; no key or network used."""

import asyncio
import json

import pytest
from agents import FunctionTool

from openai_agents_scavio import get_scavio_agent_tools, get_scavio_platform_tools
from scavio import ScavioClient


@pytest.fixture
def calls(monkeypatch):
    sent = []

    def fake(method, path, *, json=None, params=None, extra_headers=None, **_):
        sent.append({"method": method, "path": path, "json": json, "params": params})
        return {"data": {"ok": True}}

    monkeypatch.setattr("scavio._client.sync_request", fake)
    return sent


def _invoke(tool: FunctionTool, args: dict):
    return asyncio.run(tool.on_invoke_tool(None, json.dumps(args)))


def test_agent_tools(calls):
    tools = get_scavio_agent_tools(client=ScavioClient(api_key="sk_test"))
    assert [t.name for t in tools] == ["search_tools", "get_tool_details", "call_tool"]
    assert all(isinstance(t, FunctionTool) and t.strict_json_schema is False for t in tools)
    search, details, call = tools
    assert _invoke(search, {"query": "etsy ceramic mug"})["tools"][0]["name"] == "etsy_search"
    assert _invoke(details, {"name": "etsy_search"})["path"] == "/api/v1/etsy/search"
    assert "needs query" in _invoke(call, {"name": "etsy_search"})["error"]
    assert calls == []
    assert _invoke(call, {"name": "etsy_search", "arguments": {"query": "mug"}}) == {"data": {"ok": True}}
    assert calls[0]["path"] == "/api/v1/etsy/search" and calls[0]["json"] == {"query": "mug"}


def test_platform_tools(calls):
    tools = get_scavio_platform_tools(["costco", "Home Depot"], client=ScavioClient(api_key="sk_test"))
    names = {t.name for t in tools}
    assert {"scavio_costco_gas", "scavio_homedepot_clearance"} <= names
    assert all(t.name.startswith("scavio_") and "-" not in t.name for t in tools)
    gas = next(t for t in tools if t.name == "scavio_costco_gas")
    assert "credit" in gas.description and gas.params_json_schema["type"] == "object"
    clearance = next(t for t in tools if t.name == "scavio_homedepot_clearance")
    _invoke(clearance, {"store_id": "1103"})
    assert calls[-1]["path"] == "/api/v1/homedepot/clearance"
    assert "error" in _invoke(clearance, {})


def test_bad_json_and_unknown_platform():
    client = ScavioClient(api_key="sk_test")
    tool = get_scavio_agent_tools(client=client)[0]
    assert "not valid JSON" in asyncio.run(tool.on_invoke_tool(None, "{oops"))["error"]
    with pytest.raises(Exception, match="Unknown platform"):
        get_scavio_platform_tools("not-a-site", client=client)
