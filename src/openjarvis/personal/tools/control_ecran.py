"""Screen control: mouse and keyboard (X11, via pyautogui / xdotool).

Ported from jarvis-assistant ``src/tools/control_ecran.py``. Actions that
change system state (click, typing, key presses) require confirmation.

* ``pyautogui`` is imported lazily. Importing it without an X server raises
  ``KeyError('DISPLAY')``; at module level that used to stop the whole
  assistant from starting. Now only these tools become unavailable.
* Wayland is not supported (no global input injection); use ydotool/wtype.
* FailSafe: moving the mouse into the top-left corner (0, 0) aborts the action.
  OpenJarvis cannot abort an agent turn from inside a tool, so after a FailSafe
  all input tools refuse to act for ``JARVIS_FAILSAFE_LOCKOUT_SECONDS``
  (default 30) and tell the model to stop and ask the user.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from typing import Any

from openjarvis.core.registry import ToolRegistry
from openjarvis.core.types import ToolResult
from openjarvis.personal.tools._base import SimpleTool, fail, ok

_MAX_TYPED_CHARS = 5000
_CLICK_TYPES = {"stanga", "dreapta", "dublu"}

_pg: Any = None
_load_error = ""
_lock = threading.Lock()
_lockout_until = 0.0


def _load_pyautogui() -> Any:
    """Return the pyautogui module, or None (reason in ``_load_error``)."""
    global _pg, _load_error
    if _pg is not None:
        return _pg
    with _lock:
        if _pg is not None:
            return _pg
        try:
            import pyautogui

            pyautogui.PAUSE = 0.2
            pyautogui.FAILSAFE = True
        # Headless raises KeyError('DISPLAY'), not ImportError; and without tkinter
        # pyautogui's ``mouseinfo`` dependency calls sys.exit() -> SystemExit, which
        # is not an Exception and would otherwise take the whole process down.
        except (Exception, SystemExit) as exc:
            _load_error = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, SystemExit):
                _load_error = "lipsește tkinter (sudo pacman -S tk)"
            return None
        _pg = pyautogui
        _load_error = ""
        return _pg


def _unavailable() -> str:
    hint = ""
    if os.getenv("XDG_SESSION_TYPE", "").lower() == "wayland":
        hint = " Ești pe Wayland, unde controlul input-ului nu funcționează."
    return (
        "Controlul ecranului nu e disponibil în această sesiune "
        f"(pyautogui nu a putut porni: {_load_error}). "
        f"Necesită X11 cu DISPLAY setat.{hint}"
    )


def _lockout_seconds() -> float:
    try:
        return max(0.0, float(os.getenv("JARVIS_FAILSAFE_LOCKOUT_SECONDS", "30")))
    except ValueError:
        return 30.0


def _trip_failsafe() -> ToolResult:
    global _lockout_until
    _lockout_until = time.monotonic() + _lockout_seconds()
    return fail(
        "failsafe",
        "Acțiune oprită de FailSafe (mouse-ul a fost mutat în colțul ecranului). "
        "OPREȘTE orice acțiune pe ecran și întreabă utilizatorul ce vrea să facă.",
    )


def _locked() -> str:
    remaining = _lockout_until - time.monotonic()
    if remaining > 0:
        return (
            "Controlul ecranului e blocat temporar după un FailSafe "
            f"(încă {remaining:.0f} s). Nu încerca din nou; întreabă utilizatorul."
        )
    return ""


def _to_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


class _InputTool(SimpleTool):
    """Base for tools that drive mouse/keyboard via pyautogui."""

    _category = "desktop"
    _capabilities = ("system:admin",)

    def execute(self, **params: Any) -> ToolResult:
        locked = _locked()
        if locked:
            return fail(self._name, locked)
        pg = _load_pyautogui()
        if pg is None:
            return fail(self._name, _unavailable())
        try:
            return self._run(pg, params)
        except Exception as exc:
            if isinstance(exc, getattr(pg, "FailSafeException", ())):
                return _trip_failsafe()
            return fail(self._name, f"Eroare ({self._name}): {exc}")

    def _run(self, pg: Any, params: dict[str, Any]) -> ToolResult:  # pragma: no cover
        raise NotImplementedError

    def _point(
        self, pg: Any, params: dict[str, Any]
    ) -> tuple[int, int] | ToolResult:
        """Validated (x, y) inside the screen, or a failure result."""
        x, y = _to_int(params.get("x")), _to_int(params.get("y"))
        if x is None or y is None:
            return fail(self._name, "Coordonatele x și y trebuie să fie numere.")
        width, height = pg.size()
        if not (0 <= x < width and 0 <= y < height):
            return fail(
                self._name,
                f"Coordonate în afara ecranului: ({x}, {y}); "
                f"ecranul e {width}x{height}.",
            )
        if (x, y) == (0, 0):
            # (0, 0) is pyautogui's FailSafe corner: moving there aborts everything.
            return fail(
                self._name,
                "Poziția (0, 0) e colțul FailSafe și nu poate fi folosită. "
                "Alege alte coordonate.",
            )
        return x, y


_XY = {
    "x": {"type": "integer", "description": "Coordonata X în pixeli."},
    "y": {"type": "integer", "description": "Coordonata Y în pixeli."},
}


@ToolRegistry.register("muta_mouse")
class MutaMouseTool(_InputTool):
    tool_id = "muta_mouse"
    _name = "muta_mouse"
    _description = (
        "Mută cursorul mouse-ului la o poziție exactă pe ecran, fără click. "
        "Folosește coordonate obținute anterior, nu ghici niciodată coordonate."
    )
    _parameters = {
        "type": "object",
        "properties": {
            **_XY,
            "durata": {
                "type": "number",
                "description": "Durata mișcării în secunde (implicit 0.3).",
            },
        },
        "required": ["x", "y"],
    }

    def _run(self, pg: Any, params: dict[str, Any]) -> ToolResult:
        point = self._point(pg, params)
        if isinstance(point, ToolResult):
            return point
        try:
            duration = max(0.0, min(5.0, float(params.get("durata", 0.3))))
        except (TypeError, ValueError):
            duration = 0.3
        pg.moveTo(point[0], point[1], duration=duration)
        return ok(self._name, f"Mouse mutat la ({point[0]}, {point[1]}).")


@ToolRegistry.register("click_la_pozitie")
class ClickLaPozitieTool(_InputTool):
    tool_id = "click_la_pozitie"
    _name = "click_la_pozitie"
    _description = (
        "Dă click la o poziție exactă pe ecran. Folosește ÎNTOTDEAUNA coordonate "
        "obținute anterior, nu ghici. Tipuri: 'stanga' (implicit), 'dreapta', 'dublu'."
    )
    _parameters = {
        "type": "object",
        "properties": {
            **_XY,
            "tip": {
                "type": "string",
                "description": "'stanga' (implicit), 'dreapta' sau 'dublu'.",
            },
        },
        "required": ["x", "y"],
    }
    _confirm = True

    def _run(self, pg: Any, params: dict[str, Any]) -> ToolResult:
        kind = str(params.get("tip") or "stanga").lower().strip()
        if kind not in _CLICK_TYPES:
            return fail(
                self._name,
                f"Tip de click invalid '{kind}'. "
                "Valori permise: stanga, dreapta, dublu.",
            )
        point = self._point(pg, params)
        if isinstance(point, ToolResult):
            return point
        pg.moveTo(point[0], point[1], duration=0.2)
        if kind == "dreapta":
            pg.rightClick()
        elif kind == "dublu":
            pg.doubleClick()
        else:
            pg.click()
        return ok(self._name, f"Click ({kind}) executat la ({point[0]}, {point[1]}).")


@ToolRegistry.register("scrie_text")
class ScrieTextTool(_InputTool):
    tool_id = "scrie_text"
    _name = "scrie_text"
    _description = (
        "Scrie text la poziția curentă a cursorului (de obicei un câmp selectat "
        "anterior cu click). Simulează tastare reală, caracter cu caracter."
    )
    _parameters = {
        "type": "object",
        "properties": {
            "text": {"type": "string", "description": "Textul de scris."},
            "interval": {
                "type": "number",
                "description": "Pauza între caractere, în secunde (implicit 0.02).",
            },
        },
        "required": ["text"],
    }
    _confirm = True
    _timeout = 120.0

    def _run(self, pg: Any, params: dict[str, Any]) -> ToolResult:
        text = params.get("text")
        if not isinstance(text, str) or not text:
            return fail(self._name, "Parametrul 'text' lipsește sau e gol.")
        if len(text) > _MAX_TYPED_CHARS:
            return fail(
                self._name,
                f"Text prea lung ({len(text)} caractere, maxim {_MAX_TYPED_CHARS}).",
            )
        try:
            interval = max(0.0, min(1.0, float(params.get("interval", 0.02))))
        except (TypeError, ValueError):
            interval = 0.02
        if text.isascii():
            pg.write(text, interval=interval)
        else:
            # pyautogui drops characters missing from the US layout (ă â î ș ț);
            # xdotool types Unicode correctly on X11.
            if not shutil.which("xdotool"):
                return fail(
                    self._name,
                    "Textul conține diacritice, iar pyautogui nu le poate tasta. "
                    "Instalează xdotool (sudo pacman -S xdotool).",
                )
            subprocess.run(
                ["xdotool", "type", "--delay", str(int(interval * 1000)), "--", text],
                check=True,
                timeout=100,
            )
        return ok(self._name, f"Text scris ({len(text)} caractere).")


def _split_keys(raw: str) -> list[str]:
    """Split 'ctrl+shift+t' into parts, treating a trailing '+' as the plus key."""
    key = raw.lower().strip()
    if key == "+":
        return ["+"]
    if key.endswith("++"):
        return [p.strip() for p in key[:-1].split("+") if p.strip()] + ["+"]
    return [p.strip() for p in key.split("+") if p.strip()]


@ToolRegistry.register("apasa_tasta")
class ApasaTastaTool(_InputTool):
    tool_id = "apasa_tasta"
    _name = "apasa_tasta"
    _description = (
        "Apasă o tastă sau o combinație (separate prin '+'): 'enter', 'esc', "
        "'ctrl+c', 'alt+tab', 'ctrl+shift+t'. Nume pyautogui, litere mici."
    )
    _parameters = {
        "type": "object",
        "properties": {
            "tasta": {"type": "string", "description": "Tasta sau combinația."}
        },
        "required": ["tasta"],
    }
    _confirm = True

    def _run(self, pg: Any, params: dict[str, Any]) -> ToolResult:
        parts = _split_keys(str(params.get("tasta") or ""))
        if not parts:
            return fail(self._name, "Nicio tastă specificată.")
        # pyautogui silently ignores unknown keys, so we must check them ourselves.
        unknown = [p for p in parts if p not in pg.KEYBOARD_KEYS]
        if unknown:
            return fail(
                self._name,
                f"Tastă necunoscută: {', '.join(unknown)}. "
                "Folosește nume pyautogui (ex: 'enter', 'ctrl', 'esc').",
            )
        if len(parts) > 1:
            pg.hotkey(*parts)
        else:
            pg.press(parts[0])
        return ok(self._name, f"Tastă apăsată: {'+'.join(parts)}.")


@ToolRegistry.register("deruleaza")
class DeruleazaTool(_InputTool):
    tool_id = "deruleaza"
    _name = "deruleaza"
    _description = (
        "Derulează (scroll) la poziția curentă a mouse-ului. Pozitiv = în sus, "
        "negativ = în jos."
    )
    _parameters = {
        "type": "object",
        "properties": {
            "cantitate": {
                "type": "integer",
                "description": "Cât să derulezi, de exemplu 10 (sus) sau -10 (jos).",
            }
        },
        "required": ["cantitate"],
    }

    def _run(self, pg: Any, params: dict[str, Any]) -> ToolResult:
        amount = _to_int(params.get("cantitate"))
        if amount is None:
            return fail(self._name, "Parametrul 'cantitate' trebuie să fie un număr.")
        amount = max(-2000, min(2000, amount))
        pg.scroll(amount)
        return ok(self._name, f"Derulat {amount} unități.")


@ToolRegistry.register("status_ecran")
class StatusEcranTool(SimpleTool):
    tool_id = "status_ecran"
    _name = "status_ecran"
    _description = (
        "Returnează rezoluția ecranului și poziția cursorului, fără screenshot."
    )
    _category = "desktop"

    def execute(self, **params: Any) -> ToolResult:
        pg = _load_pyautogui()
        if pg is None:
            return fail(self._name, _unavailable())
        try:
            width, height = pg.size()
            x, y = pg.position()
        except Exception as exc:
            return fail(self._name, f"Eroare la citirea ecranului: {exc}")
        return ok(
            self._name, f"Rezoluție ecran: {width}x{height}. Cursor la: ({x}, {y})."
        )
