"""Tests for mouse/keyboard tools using a fake pyautogui (no display needed)."""

from __future__ import annotations

import builtins
import importlib
import json
import sys

import pytest

from openjarvis.core.registry import ToolRegistry
from openjarvis.core.types import ToolCall
from openjarvis.personal.safety import guard
from openjarvis.personal.tools import control_ecran as ce
from openjarvis.tools._stubs import ToolExecutor

INPUT_TOOLS = [
    "muta_mouse",
    "click_la_pozitie",
    "scrie_text",
    "apasa_tasta",
    "deruleaza",
]


class FakePG:
    class FailSafeException(Exception):
        pass

    KEYBOARD_KEYS = ["enter", "esc", "ctrl", "alt", "shift", "tab", "t", "c", "+", "a"]

    def __init__(self):
        self.calls = []
        self.raise_failsafe = False
        self.PAUSE = 0.2
        self.FAILSAFE = True

    def size(self):
        return (1920, 1080)

    def position(self):
        return (10, 20)

    def _rec(self, name, *a, **k):
        if self.raise_failsafe:
            raise self.FailSafeException()
        self.calls.append((name, a, k))

    def moveTo(self, *a, **k):
        self._rec("moveTo", *a, **k)

    def click(self, *a, **k):
        self._rec("click", *a, **k)

    def rightClick(self, *a, **k):
        self._rec("rightClick", *a, **k)

    def doubleClick(self, *a, **k):
        self._rec("doubleClick", *a, **k)

    def write(self, *a, **k):
        self._rec("write", *a, **k)

    def press(self, *a, **k):
        self._rec("press", *a, **k)

    def hotkey(self, *a, **k):
        self._rec("hotkey", *a, **k)

    def scroll(self, *a, **k):
        self._rec("scroll", *a, **k)


@pytest.fixture(autouse=True)
def fake(monkeypatch):
    importlib.reload(ce)  # registry is cleared by the shared conftest
    pg = FakePG()
    monkeypatch.setattr(ce, "_pg", pg)
    monkeypatch.setattr(ce, "_lockout_until", 0.0)
    return pg


def _tool(name):
    return ToolRegistry.get(name)()


@pytest.mark.parametrize("name", INPUT_TOOLS + ["status_ecran"])
def test_registered_with_spec(name):
    assert _tool(name).spec.name == name


@pytest.mark.parametrize("name", ["click_la_pozitie", "scrie_text", "apasa_tasta"])
def test_state_changing_tools_require_confirmation(name):
    assert _tool(name).spec.requires_confirmation


@pytest.mark.parametrize("name", ["muta_mouse", "deruleaza", "status_ecran"])
def test_harmless_tools_do_not_require_confirmation(name):
    assert not _tool(name).spec.requires_confirmation


# --- mouse ------------------------------------------------------------------


def test_move_mouse(fake):
    res = _tool("muta_mouse").execute(x=100, y=200)
    assert res.success
    assert fake.calls[0][0] == "moveTo" and fake.calls[0][1] == (100, 200)


@pytest.mark.parametrize("xy", [(-1, 5), (5, -1), (1920, 5), (5, 1080), (99999, 1)])
def test_out_of_screen_rejected(fake, xy):
    res = _tool("muta_mouse").execute(x=xy[0], y=xy[1])
    assert not res.success and "afara ecranului" in res.content
    assert fake.calls == []


def test_failsafe_corner_rejected_up_front(fake):
    res = _tool("muta_mouse").execute(x=0, y=0)
    assert not res.success and "FailSafe" in res.content
    assert fake.calls == []
    # and it must not have triggered the lockout
    assert _tool("muta_mouse").execute(x=5, y=5).success


@pytest.mark.parametrize("bad", [None, "abc", True])
def test_non_numeric_coordinates(bad):
    assert not _tool("muta_mouse").execute(x=bad, y=5).success


@pytest.mark.parametrize(
    "kind,method",
    [
        ("stanga", "click"),
        ("dreapta", "rightClick"),
        ("dublu", "doubleClick"),
        (None, "click"),
    ],
)
def test_click_kinds(fake, kind, method):
    res = _tool("click_la_pozitie").execute(x=50, y=60, tip=kind)
    assert res.success
    assert [c[0] for c in fake.calls] == ["moveTo", method]


def test_click_invalid_kind_does_not_click(fake):
    res = _tool("click_la_pozitie").execute(x=50, y=60, tip="triplu")
    assert not res.success and fake.calls == []


# --- keyboard ---------------------------------------------------------------


def test_type_ascii(fake):
    res = _tool("scrie_text").execute(text="hello", interval=0.01)
    assert res.success
    assert fake.calls[0] == ("write", ("hello",), {"interval": 0.01})


def test_type_diacritics_uses_xdotool(fake, monkeypatch):
    seen = {}
    monkeypatch.setattr(ce.shutil, "which", lambda name: "/usr/bin/xdotool")
    monkeypatch.setattr(ce.subprocess, "run", lambda cmd, **k: seen.update(cmd=cmd))
    res = _tool("scrie_text").execute(text="ștefan și țara")
    assert res.success and fake.calls == []
    assert seen["cmd"][:2] == ["xdotool", "type"]
    assert seen["cmd"][-1] == "ștefan și țara"


def test_type_diacritics_without_xdotool(fake, monkeypatch):
    monkeypatch.setattr(ce.shutil, "which", lambda name: None)
    res = _tool("scrie_text").execute(text="ă")
    assert not res.success and "xdotool" in res.content


@pytest.mark.parametrize("text", ["", None, 5])
def test_type_rejects_bad_text(text):
    assert not _tool("scrie_text").execute(text=text).success


def test_type_rejects_huge_text(fake):
    assert not _tool("scrie_text").execute(text="a" * 6000).success
    assert fake.calls == []


def test_interval_is_clamped(fake):
    _tool("scrie_text").execute(text="a", interval=999)
    assert fake.calls[0][2]["interval"] == 1.0


def test_hotkey_and_single_key(fake):
    assert _tool("apasa_tasta").execute(tasta="Ctrl+C").success
    assert fake.calls[-1] == ("hotkey", ("ctrl", "c"), {})
    assert _tool("apasa_tasta").execute(tasta="enter").success
    assert fake.calls[-1] == ("press", ("enter",), {})


def test_plus_key_parsing():
    assert ce._split_keys("+") == ["+"]
    assert ce._split_keys("ctrl++") == ["ctrl", "+"]
    assert ce._split_keys(" Ctrl + Shift + T ") == ["ctrl", "shift", "t"]


def test_unknown_key_is_reported_not_swallowed(fake):
    res = _tool("apasa_tasta").execute(tasta="ctrl+banana")
    assert not res.success and "banana" in res.content and fake.calls == []


def test_empty_key(fake):
    assert not _tool("apasa_tasta").execute(tasta="  ").success


def test_scroll(fake):
    assert _tool("deruleaza").execute(cantitate=-10).success
    assert fake.calls[-1] == ("scroll", (-10,), {})
    _tool("deruleaza").execute(cantitate=10**9)
    assert fake.calls[-1][1] == (2000,)
    assert not _tool("deruleaza").execute(cantitate="x").success


def test_status_screen():
    res = _tool("status_ecran").execute()
    assert res.content == "Rezoluție ecran: 1920x1080. Cursor la: (10, 20)."


# --- FailSafe lockout -------------------------------------------------------


def test_failsafe_locks_out_all_input_tools(fake, monkeypatch):
    monkeypatch.setenv("JARVIS_FAILSAFE_LOCKOUT_SECONDS", "30")
    fake.raise_failsafe = True
    res = _tool("click_la_pozitie").execute(x=5, y=5)
    assert not res.success and "FailSafe" in res.content
    fake.raise_failsafe = False
    for name in INPUT_TOOLS:
        args = {"text": "a"} if name == "scrie_text" else {}
        args = {"tasta": "enter"} if name == "apasa_tasta" else args
        args = {"x": 5, "y": 5} if name in ("muta_mouse", "click_la_pozitie") else args
        args = {"cantitate": 1} if name == "deruleaza" else args
        out = _tool(name).execute(**args)
        assert not out.success and "blocat temporar" in out.content, name
    assert fake.calls == []
    assert _tool("status_ecran").execute().success  # read-only tool unaffected


def test_lockout_expires(fake, monkeypatch):
    monkeypatch.setenv("JARVIS_FAILSAFE_LOCKOUT_SECONDS", "0")
    fake.raise_failsafe = True
    _tool("muta_mouse").execute(x=5, y=5)
    fake.raise_failsafe = False
    assert _tool("muta_mouse").execute(x=5, y=5).success


# --- headless ---------------------------------------------------------------


def test_unavailable_when_import_fails(monkeypatch):
    monkeypatch.setattr(ce, "_pg", None)
    monkeypatch.setitem(sys.modules, "pyautogui", None)  # `import` -> ImportError
    res = _tool("click_la_pozitie").execute(x=5, y=5)
    assert not res.success and "nu e disponibil" in res.content
    assert not _tool("status_ecran").execute().success


def test_unavailable_on_keyerror_display(monkeypatch):
    """Headless pyautogui raises KeyError('DISPLAY'); it must not propagate."""
    monkeypatch.setattr(ce, "_pg", None)
    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name == "pyautogui":
            raise KeyError("DISPLAY")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    res = _tool("muta_mouse").execute(x=5, y=5)
    assert not res.success and "DISPLAY" in res.content


def test_unavailable_on_systemexit_from_mouseinfo(monkeypatch):
    """Without tkinter pyautogui calls sys.exit(); that must not kill the process."""
    monkeypatch.setattr(ce, "_pg", None)
    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name == "pyautogui":
            raise SystemExit
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    res = _tool("status_ecran").execute()
    assert not res.success and "tkinter" in res.content


def test_wayland_hint(monkeypatch):
    monkeypatch.setattr(ce, "_pg", None)
    monkeypatch.setitem(sys.modules, "pyautogui", None)
    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
    assert "Wayland" in _tool("muta_mouse").execute(x=5, y=5).content


# --- through the real ToolExecutor + guards ---------------------------------


def _call(executor, name, **args):
    return executor.execute(ToolCall(id="1", name=name, arguments=json.dumps(args)))


def test_executor_denies_click_without_confirmation(fake):
    executor = ToolExecutor([_tool("click_la_pozitie")], interactive=False)
    res = _call(executor, "click_la_pozitie", x=5, y=5)
    assert not res.success and "confirmation" in res.content
    assert fake.calls == []


def test_executor_respects_user_denial(fake):
    executor = ToolExecutor(
        [_tool("click_la_pozitie")], interactive=True, confirm_callback=lambda p: False
    )
    assert not _call(executor, "click_la_pozitie", x=5, y=5).success
    assert fake.calls == []


def test_typed_dangerous_command_is_blocked_by_guard(fake):
    guard.install_guards()
    executor = ToolExecutor(
        [_tool("scrie_text")], interactive=True, confirm_callback=lambda p: True
    )
    bad = _call(executor, "scrie_text", text="rm -rf /")
    assert not bad.success and "blocat" in bad.content
    assert fake.calls == []
    good = _call(executor, "scrie_text", text="salut")
    assert good.success and fake.calls[0][0] == "write"
