"""Personal speech backends. Importing this package registers them."""

from __future__ import annotations

import importlib
import logging

logger = logging.getLogger(__name__)

for _mod in ("piper_tts",):
    try:
        importlib.import_module(f"openjarvis.personal.speech.{_mod}")
    except ImportError as _exc:
        logger.debug("Personal TTS backend %s not loaded: %s", _mod, _exc)
