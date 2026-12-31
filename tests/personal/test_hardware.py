"""Tests for personal hardware tools (subprocess and psutil mocked)."""

from __future__ import annotations

import subprocess
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from openjarvis.core.registry import ToolRegistry
from openjarvis.personal.tools import hardware as hw

ALL_TOOLS = [
    "status_cpu",
    "status_ram",
    "status_disc",
    "status_temperatura",
    "status_sistem_general",
    "seteaza_volum",
    "status_volum",
    "comuta_mute",
    "seteaza_luminozitate",
    "status_luminozitate",
]


def _proc(stdout="", stderr="", returncode=0):
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


def _tool(name):
    return ToolRegistry.get(name)()


@pytest.fixture(autouse=True)
def _register():
    # Registry may be cleared by other tests; re-register by reloading classes.
    import importlib

    importlib.reload(hw)


@pytest.mark.parametrize("name", ALL_TOOLS)
def test_registered_with_spec(name):
    spec = _tool(name).spec
    assert spec.name == name
    assert spec.description
    assert spec.parameters["type"] == "object"


# --- volume -----------------------------------------------------------------


def test_set_volume_clamps_high():
    with patch.object(hw, "_run", return_value=_proc()) as run:
        res = _tool("seteaza_volum").execute(procent=250)
    assert res.success and "100%" in res.content
    assert run.call_args[0][0][-1] == "100%"


def test_set_volume_clamps_low():
    with patch.object(hw, "_run", return_value=_proc()) as run:
        _tool("seteaza_volum").execute(procent=-5)
    assert run.call_args[0][0][-1] == "0%"


@pytest.mark.parametrize("bad", [None, "abc", True])
def test_set_volume_rejects_non_numbers(bad):
    res = _tool("seteaza_volum").execute(procent=bad)
    assert not res.success


def test_set_volume_missing_pactl():
    with patch.object(hw, "_run", side_effect=FileNotFoundError):
        res = _tool("seteaza_volum").execute(procent=10)
    assert not res.success and "pactl" in res.content


def test_status_volume_parses_and_reports_mute():
    out = (
        "Volume: front-left: 32768 / 50% / -18.06 dB, "
        "front-right: 32768 / 50% / -18 dB"
    )
    with (
        patch.object(hw, "_run", return_value=_proc(out)),
        patch.object(hw, "_is_muted", return_value=True),
    ):
        res = _tool("status_volum").execute()
    assert res.content == "Volumul este 50% (sunetul e oprit)."


def test_status_volume_range():
    out = "Volume: front-left: 1 / 30% / x, front-right: 1 / 40% / y"
    with (
        patch.object(hw, "_run", return_value=_proc(out)),
        patch.object(hw, "_is_muted", return_value=False),
    ):
        res = _tool("status_volum").execute()
    assert "între 30% și 40%" in res.content


@pytest.mark.parametrize(
    "value,expected",
    [("da", "1"), ("Da.", "1"), ("mute", "1"), ("nu", "0"), ("OFF", "0")],
)
def test_mute_values(value, expected):
    with patch.object(hw, "_run", return_value=_proc()) as run:
        res = _tool("comuta_mute").execute(activeaza_mute=value)
    assert res.success
    assert run.call_args[0][0][-1] == expected


def test_mute_unknown_value_is_rejected_not_unmuted():
    with patch.object(hw, "_run") as run:
        res = _tool("comuta_mute").execute(activeaza_mute="poate")
    assert not res.success
    run.assert_not_called()


# --- brightness -------------------------------------------------------------


def test_brightness_never_below_one_percent():
    with patch.object(hw, "_run", return_value=_proc()) as run:
        res = _tool("seteaza_luminozitate").execute(procent=0)
    assert res.success and "1%" in res.content
    assert run.call_args[0][0][-1] == "1%"


def test_brightness_status_percent():
    with patch.object(hw, "_run", side_effect=[_proc("50\n"), _proc("200\n")]):
        res = _tool("status_luminozitate").execute()
    assert "25%" in res.content


def test_brightness_status_bad_output():
    with patch.object(hw, "_run", side_effect=[_proc("x"), _proc("0")]):
        res = _tool("status_luminozitate").execute()
    assert not res.success


def test_brightness_missing_binary():
    with patch.object(hw, "_run", side_effect=FileNotFoundError):
        res = _tool("seteaza_luminozitate").execute(procent=50)
    assert not res.success and "brightnessctl" in res.content


# --- monitoring -------------------------------------------------------------


def test_disc_empty_path_defaults_to_root():
    usage = SimpleNamespace(percent=10, used=GB, total=10 * GB, free=9 * GB)
    with patch.object(hw.psutil, "disk_usage", return_value=usage) as du:
        res = _tool("status_disc").execute(cale="")
    assert res.success
    du.assert_called_once_with("/")


def test_disc_bad_path():
    with patch.object(hw.psutil, "disk_usage", side_effect=FileNotFoundError("x")):
        res = _tool("status_disc").execute(cale="/nu/exista")
    assert not res.success


def test_ram_format():
    mem = SimpleNamespace(percent=40.0, used=4 * GB, total=10 * GB, available=6 * GB)
    with patch.object(hw.psutil, "virtual_memory", return_value=mem):
        res = _tool("status_ram").execute()
    assert "40.0%" in res.content and "10.0 GB" in res.content


def test_temperature_none_available():
    with patch.object(hw.psutil, "sensors_temperatures", return_value={}):
        res = _tool("status_temperatura").execute()
    assert not res.success


GB = 1024**3
