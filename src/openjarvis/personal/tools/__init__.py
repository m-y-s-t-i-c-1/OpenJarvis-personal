"""Personal tools. Importing this package registers them in ``ToolRegistry``."""

from __future__ import annotations

import importlib
import logging

logger = logging.getLogger(__name__)

_PERSONAL_TOOL_MODULES = ("hardware", "control_ecran", "vedere")

for _name in _PERSONAL_TOOL_MODULES:
    try:
        importlib.import_module(f"openjarvis.personal.tools.{_name}")
    except ImportError as _exc:
        logger.debug("Personal tool %s not loaded: %s", _name, _exc)

# Guard risky upstream tools (blacklist + Git checkpoint). Upstream tools are
# already registered at this point: ``openjarvis.tools`` imports this package
# after its own tool modules.
try:
    from openjarvis.personal.safety.guard import install_guards

    install_guards()
except Exception:  # never let the safety layer break tool loading
    logger.warning("could not install tool guards", exc_info=True)
