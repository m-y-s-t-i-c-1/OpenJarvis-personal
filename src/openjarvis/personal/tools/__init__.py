"""Personal tools. Importing this package registers them in ``ToolRegistry``."""

from __future__ import annotations

import importlib
import logging

logger = logging.getLogger(__name__)

_PERSONAL_TOOL_MODULES = ("hardware",)

for _name in _PERSONAL_TOOL_MODULES:
    try:
        importlib.import_module(f"openjarvis.personal.tools.{_name}")
    except ImportError as _exc:
        logger.debug("Personal tool %s not loaded: %s", _name, _exc)
