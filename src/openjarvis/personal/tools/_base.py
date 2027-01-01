"""Shared helpers for personal tools."""

from __future__ import annotations

from typing import Any

from openjarvis.core.types import ToolResult
from openjarvis.tools._stubs import BaseTool, ToolSpec


def ok(name: str, text: str) -> ToolResult:
    return ToolResult(tool_name=name, content=text, success=True)


def fail(name: str, text: str) -> ToolResult:
    return ToolResult(tool_name=name, content=text, success=False)


class SimpleTool(BaseTool):
    """Small helper: a tool defined by a name, description and parameters."""

    _name = ""
    _description = ""
    _parameters: dict[str, Any] = {"type": "object", "properties": {}}
    _category = "system"
    _capabilities: tuple[str, ...] = ()
    _timeout = 10.0
    _confirm = False

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=self._name,
            description=self._description,
            parameters=self._parameters,
            category=self._category,
            required_capabilities=list(self._capabilities),
            requires_confirmation=self._confirm,
            timeout_seconds=self._timeout,
        )
