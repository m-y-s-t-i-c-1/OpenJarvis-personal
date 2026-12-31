"""Personal tests always run with the safety layer on, whatever the shell says."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _safety_on(monkeypatch):
    monkeypatch.setenv("JARVIS_SAFETY", "on")
    monkeypatch.setenv("JARVIS_SAFETY_CHECKPOINT", "on")
