"""Screen vision: describe the screen and locate elements for clicking.

Ported from jarvis-assistant ``src/tools/vedere.py``.

* ``vezi_ecranul(intrebare)``   - screenshot + multimodal answer.
* ``gaseste_pe_ecran(element)`` - screenshot + bounding box -> pixel coordinates
  ready for ``click_la_pozitie`` / ``muta_mouse``.

Localisation is Gemini-only: it returns ``box_2d`` as ``[y_min, x_min, y_max,
x_max]`` on a 0-1000 scale, while other models use different box conventions.

Screen text is untrusted input (a web page can contain instructions), so both
tools are marked non-local: OpenJarvis then scans their output for prompt
injection before the model sees it.

X11 only (screenshots go through pyautogui). Screenshots are sent to the
configured backends; set ``JARVIS_VISION_BACKENDS=ollama`` to keep them local.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from io import BytesIO
from typing import Any

from openjarvis.core.registry import ToolRegistry
from openjarvis.core.types import ToolResult
from openjarvis.personal.tools import control_ecran as _screen
from openjarvis.personal.tools._base import SimpleTool, fail, ok
from openjarvis.personal.vision import provider

_DEFAULT_QUESTION = "Descrie pe scurt ce se vede pe ecran."
_MAX_QUESTION_CHARS = 2000

_LOCATE_PROMPT = """Analizează imaginea (un screenshot al ecranului) și găsește elementul descris mai jos.

Element căutat: {element}

Returnează DOAR un JSON valid (fără markdown, fără text explicativ), cu formatul exact:
{{"gasit": true, "box_2d": [y_min, x_min, y_max, x_max], "eticheta": "ce ai găsit"}}

box_2d este normalizat pe o scală 0-1000 (NU pixeli reali), format [y_min, x_min, y_max, x_max].
Dacă nu găsești elementul, returnează exact:
{{"gasit": false, "box_2d": null, "eticheta": ""}}
"""  # noqa: E501


class _ScreenshotError(RuntimeError):
    pass


def _grab_with_grim() -> bytes:
    """Capture the Wayland screen using grim and return PNG bytes."""
    exe = shutil.which("grim")
    if not exe:
        raise OSError("grim not installed")
    res = subprocess.run([exe, "-t", "png", "-"], capture_output=True, timeout=10)
    if res.returncode != 0:
        detail = (res.stderr or b"").decode("utf-8", "replace").strip()
        raise OSError(detail or "grim failed")
    if not res.stdout.startswith(b"\x89PNG"):
        raise OSError("grim returned no PNG data")
    return res.stdout


def _grab_with_pillow() -> Any:
    """Capture with Pillow's ImageGrab (needs an XCB-enabled Pillow, as on Arch).

    ``pyautogui.screenshot()`` insists on ``scrot`` or ``gnome-screenshot`` being
    installed even when Pillow alone can do the job, so we try this first.
    """
    from PIL import ImageGrab

    return ImageGrab.grab(xdisplay=None)


def _screenshot() -> tuple[bytes, tuple[int, int]]:
    """Return ``(png_bytes, (screen_width, screen_height))``.

    The size is the one pyautogui uses for mouse coordinates, which can differ
    from the screenshot's pixel size on scaled (HiDPI) displays.
    """
    pg = _screen._load_pyautogui()
    if pg is None:
        raise _ScreenshotError(_screen._unavailable())
    try:
        is_wayland = os.getenv("XDG_SESSION_TYPE", "").lower() == "wayland"
        if is_wayland and shutil.which("grim"):
            png = _grab_with_grim()
            from io import BytesIO as ImageBytesIO

            from PIL import Image
            image = Image.open(ImageBytesIO(png))
            buffer = BytesIO()
            image.save(buffer, format="PNG")
            return buffer.getvalue(), tuple(pg.size())
        try:
            image = _grab_with_pillow()
        except Exception:
            image = pg.screenshot()
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        return buffer.getvalue(), tuple(pg.size())
    except Exception as exc:
        raise _ScreenshotError(f"Nu am putut face screenshot: {exc}") from exc


def _parse_json(text: str) -> dict[str, Any] | None:
    """Tolerant JSON object parser (handles ```json fences)."""
    text = (text or "").strip()
    if text.startswith("```"):
        parts = text.split("```")
        text = parts[1] if len(parts) > 1 else ""
        if text.startswith("json"):
            text = text[4:]
    try:
        data = json.loads(text.strip())
    except (json.JSONDecodeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


class _VisionTool(SimpleTool):
    _category = "desktop"
    _capabilities = ("network:fetch",)
    _timeout = 110.0
    is_local = False  # screen content is untrusted: scan output for injection


@ToolRegistry.register("vezi_ecranul")
class VeziEcranulTool(_VisionTool):
    tool_id = "vezi_ecranul"
    _name = "vezi_ecranul"
    _description = (
        "Face un screenshot al ecranului curent și îl analizează vizual, "
        "returnând o descriere (ferestre, conținut, text vizibil). Pentru 'ce am "
        "pe ecran?', 'descrie ecranul', 'citește ce scrie acolo'."
    )
    _parameters = {
        "type": "object",
        "properties": {
            "intrebare": {
                "type": "string",
                "description": "Ce să observe sau să răspundă despre ecran. "
                "Implicit: o descriere generală.",
            }
        },
    }

    def execute(self, **params: Any) -> ToolResult:
        question = str(params.get("intrebare") or "").strip() or _DEFAULT_QUESTION
        question = question[:_MAX_QUESTION_CHARS]
        try:
            image, _ = _screenshot()
        except _ScreenshotError as exc:
            return fail(self._name, str(exc))
        try:
            answer = provider.ask_vision(image, question)
        except provider.VisionError as exc:
            return fail(self._name, f"Eroare la analiza ecranului: {exc}")
        return ok(self._name, answer)


@ToolRegistry.register("gaseste_pe_ecran")
class GasestePeEcranTool(_VisionTool):
    tool_id = "gaseste_pe_ecran"
    _name = "gaseste_pe_ecran"
    _description = (
        "Localizează un element pe ecran (buton, câmp, iconiță, link) și "
        "returnează coordonatele lui în pixeli. Folosește ÎNTOTDEAUNA această "
        "unealtă ÎNAINTE de click sau mișcare de mouse; nu ghici coordonate."
    )
    _parameters = {
        "type": "object",
        "properties": {
            "element": {
                "type": "string",
                "description": "Descrierea cât mai specifică a elementului, de "
                "exemplu 'butonul Trimite din formular'.",
            }
        },
        "required": ["element"],
    }

    def execute(self, **params: Any) -> ToolResult:
        element = str(params.get("element") or "").strip()
        if not element:
            return fail(self._name, "Parametrul 'element' lipsește.")
        element = element[:_MAX_QUESTION_CHARS]
        try:
            image, (width, height) = _screenshot()
        except _ScreenshotError as exc:
            return fail(self._name, str(exc))
        try:
            raw = provider.ask_vision(
                image,
                _LOCATE_PROMPT.format(element=element),
                json_mode=True,
                only="gemini",
            )
        except provider.VisionError as exc:
            return fail(self._name, f"Eroare la localizare: {exc}")

        data = _parse_json(raw)
        if data is None:
            return fail(
                self._name, "Eroare la localizare: răspuns invalid de la model."
            )
        if not data.get("gasit") or not data.get("box_2d"):
            return ok(self._name, f"Nu am găsit '{element}' pe ecran.")
        return self._to_pixels(data, element, width, height)

    def _to_pixels(
        self, data: dict[str, Any], element: str, width: int, height: int
    ) -> ToolResult:
        box = data["box_2d"]
        try:
            y_min, x_min, y_max, x_max = (float(v) for v in box)
        except (TypeError, ValueError):
            return fail(self._name, "Eroare la localizare: box_2d invalid.")
        # Clamp to the 0-1000 scale, then require a non-empty box.
        y_min, y_max = (max(0.0, min(1000.0, v)) for v in (y_min, y_max))
        x_min, x_max = (max(0.0, min(1000.0, v)) for v in (x_min, x_max))
        if y_min >= y_max or x_min >= x_max:
            return fail(self._name, "Eroare la localizare: box_2d gol sau inversat.")

        left, right = round(x_min / 1000 * width), round(x_max / 1000 * width)
        top, bottom = round(y_min / 1000 * height), round(y_max / 1000 * height)
        cx = min(width - 1, (left + right) // 2)
        cy = min(height - 1, (top + bottom) // 2)
        label = str(data.get("eticheta") or element)[:200]
        return ToolResult(
            tool_name=self._name,
            content=(
                f"Găsit: '{label}' - centru la ({cx}, {cy}), colț stânga-sus "
                f"({left}, {top}), colț dreapta-jos ({right}, {bottom})."
            ),
            success=True,
            metadata={"x": cx, "y": cy, "box": [left, top, right, bottom]},
        )
