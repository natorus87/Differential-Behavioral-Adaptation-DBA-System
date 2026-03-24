"""
DBA System – Dynamic API Tool Manager

Tools follow the OpenAI tool calling format.
ToolManager handles registration, schema generation, and async execution.
Tool calls are recorded as {name, args, result, latency_ms, success}.
"""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from typing import Any

from loguru import logger

from .config import DBAConfig


# ─── Abstract Tool ────────────────────────────────────────────────────────────

class Tool(ABC):
    name: str
    description: str
    parameters: dict  # JSON Schema for the tool's input

    @abstractmethod
    async def run(self, **kwargs) -> str:
        """Execute the tool and return a string result."""
        ...

    def to_openai_schema(self) -> dict:
        """Return tool definition in OpenAI tools format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


# ─── Built-in Tools ───────────────────────────────────────────────────────────

class WeatherTool(Tool):
    name = "get_weather"
    description = "Get current weather and 24h forecast for a location"
    parameters = {
        "type": "object",
        "properties": {
            "location": {
                "type": "string",
                "description": "City name or location (e.g. 'Berlin', 'New York')",
            }
        },
        "required": ["location"],
    }

    async def run(self, location: str, **kwargs) -> str:
        from .tools.weather import get_weather
        return await get_weather(location)


class WebSearchTool(Tool):
    name = "web_search"
    description = "Search the web for current information"
    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Search query",
            },
            "max_results": {
                "type": "integer",
                "description": "Maximum number of results to return (default 5)",
                "default": 5,
            },
        },
        "required": ["query"],
    }

    async def run(self, query: str, max_results: int = 5, **kwargs) -> str:
        from .tools.web_search import web_search
        return await web_search(query, max_results)


class DateTimeTool(Tool):
    name = "get_datetime"
    description = "Get the current date, time, and weekday"
    parameters = {
        "type": "object",
        "properties": {
            "timezone_name": {
                "type": "string",
                "description": "IANA timezone name (e.g. 'Europe/Berlin', 'UTC')",
                "default": "UTC",
            }
        },
        "required": [],
    }

    async def run(self, timezone_name: str = "UTC", **kwargs) -> str:
        from .tools.datetime_tool import get_datetime
        return await get_datetime(timezone_name)


# ─── Tool Manager ─────────────────────────────────────────────────────────────

_BUILTIN_TOOLS: dict[str, Tool] = {
    "get_weather": WeatherTool(),
    "web_search": WebSearchTool(),
    "get_datetime": DateTimeTool(),
}


class ToolManager:
    def __init__(self, config: DBAConfig) -> None:
        self._config = config
        self._tools: dict[str, Tool] = {}
        self._register_builtins()

    def _register_builtins(self) -> None:
        for name in self._config.tools_enabled:
            if name in _BUILTIN_TOOLS:
                self._tools[name] = _BUILTIN_TOOLS[name]
            else:
                logger.warning(f"Tool {name!r} listed in config but not found in builtins")

    async def register_tool(self, tool: Tool) -> None:
        """Register a custom tool at runtime."""
        self._tools[tool.name] = tool
        logger.info(
            f"Tool registered: {tool.name}",
            extra={"tool": tool.name, "event": "tool_registered"},
        )

    def get_tools_schema(self) -> list[dict]:
        """Return all enabled tools in OpenAI tools format."""
        return [tool.to_openai_schema() for tool in self._tools.values()]

    async def execute(self, tool_name: str, kwargs: dict) -> dict:
        """
        Execute a tool by name.
        Returns: {result: str, latency_ms: int, success: bool}
        """
        tool = self._tools.get(tool_name)
        if tool is None:
            msg = f"Tool {tool_name!r} not found"
            logger.warning(msg, extra={"tool": tool_name, "event": "tool_not_found"})
            return {"result": msg, "latency_ms": 0, "success": False}

        start = time.monotonic()
        try:
            result = await tool.run(**kwargs)
            latency_ms = int((time.monotonic() - start) * 1000)
            logger.info(
                f"Tool executed: {tool_name}",
                extra={
                    "tool": tool_name,
                    "latency_ms": latency_ms,
                    "success": True,
                    "event": "tool_executed",
                },
            )
            return {"result": result, "latency_ms": latency_ms, "success": True}
        except Exception as exc:
            latency_ms = int((time.monotonic() - start) * 1000)
            logger.error(
                f"Tool {tool_name!r} failed: {exc}",
                extra={
                    "tool": tool_name,
                    "latency_ms": latency_ms,
                    "success": False,
                    "event": "tool_failed",
                },
            )
            return {
                "result": f"Tool error: {exc}",
                "latency_ms": latency_ms,
                "success": False,
            }

    def update_enabled_tools(self, enabled: list[str]) -> None:
        """Hot-reload: update enabled tools from new config."""
        self._tools = {}
        self._config.tools_enabled = enabled
        self._register_builtins()
