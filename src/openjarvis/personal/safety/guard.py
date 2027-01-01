"""Wrap risky upstream tools with the blacklist and a Git checkpoint.

OpenJarvis' ``ToolExecutor`` has no pre-execution hook that can veto a call, so
the guard wraps ``execute`` on the specific tool classes instead. The wrapper:

1. blocks the call if the arguments match the command blacklist;
2. creates a non-intrusive Git checkpoint of the target repository;
3. runs the original tool.

Environment switches: ``JARVIS_SAFETY=off`` disables both; and
``JARVIS_SAFETY_CHECKPOINT=off`` disables only the checkpoint.
"""

from __future__ import annotations

import functools
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from openjarvis.core.registry import ToolRegistry
from openjarvis.core.types import ToolResult
from openjarvis.personal.safety.blacklist import check_blacklist
from openjarvis.personal.safety.git_safety import create_checkpoint

logger = logging.getLogger(__name__)

_MARKER = "_personal_guarded"


@dataclass(frozen=True)
class GuardSpec:
    """How to guard one tool."""

    blacklist: bool = True
    checkpoint: bool = True
    # Computes the directory whose repository gets checkpointed.
    repo_of: Callable[[Mapping[str, Any]], str] = lambda params: "."


def _existing_parent(path: str) -> str:
    """Nearest existing directory of *path* (the file may not exist yet)."""
    p = Path(path or ".").expanduser()
    p = p if p.is_dir() else p.parent
    while not p.exists() and p != p.parent:
        p = p.parent
    return str(p)


GUARDS: dict[str, GuardSpec] = {
    "shell_exec": GuardSpec(repo_of=lambda p: str(p.get("working_dir") or ".")),
    "file_write": GuardSpec(
        blacklist=False, repo_of=lambda p: _existing_parent(str(p.get("path", ".")))
    ),
    "apply_patch": GuardSpec(
        blacklist=False, repo_of=lambda p: _existing_parent(str(p.get("path", ".")))
    ),
    # Typed text is an attack vector (e.g. into a terminal): scan it. No
    # checkpoint: these actions do not touch the repository.
    "scrie_text": GuardSpec(checkpoint=False),
    "apasa_tasta": GuardSpec(checkpoint=False),
    "git_commit": GuardSpec(
        blacklist=False, repo_of=lambda p: str(p.get("repo_path") or ".")
    ),
}


def _enabled(var: str) -> bool:
    return os.getenv(var, "on").strip().lower() not in {"off", "0", "false", "no"}


def guard_tool_class(cls: type, name: str, spec: GuardSpec) -> bool:
    """Wrap ``cls.execute`` in place; return False if it was already wrapped."""
    if getattr(cls, _MARKER, False):
        return False
    original = cls.execute

    @functools.wraps(original)
    def execute(self: Any, **params: Any) -> ToolResult:
        if _enabled("JARVIS_SAFETY"):
            if spec.blacklist:
                ok, reason = check_blacklist(name, params)
                if not ok:
                    logger.warning("blocked %s: %s", name, reason)
                    return ToolResult(tool_name=name, content=reason, success=False)
            if spec.checkpoint and _enabled("JARVIS_SAFETY_CHECKPOINT"):
                try:
                    create_checkpoint(f"{name} {params}", spec.repo_of(params))
                except Exception:  # a failed checkpoint never blocks the action
                    logger.debug("checkpoint failed", exc_info=True)
        return original(self, **params)

    cls.execute = execute  # type: ignore[method-assign]
    setattr(cls, _MARKER, True)
    return True


def install_guards() -> list[str]:
    """Guard every configured tool that is registered; return the names wrapped."""
    wrapped: list[str] = []
    for name, spec in GUARDS.items():
        if not ToolRegistry.contains(name):
            continue
        if guard_tool_class(ToolRegistry.get(name), name, spec):
            wrapped.append(name)
    return wrapped
