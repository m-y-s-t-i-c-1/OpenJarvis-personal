"""Hardware monitoring and peripheral control (volume, brightness).

Ported from jarvis-assistant ``src/tools/hardware.py`` onto OpenJarvis'
``BaseTool`` interface. Monitoring is read-only (psutil); volume uses ``pactl``
(PipeWire/PulseAudio) and brightness uses ``brightnessctl``.
"""

from __future__ import annotations

import re
import subprocess
from typing import Any

from openjarvis.core.registry import ToolRegistry
from openjarvis.core.types import ToolResult
from openjarvis.tools._stubs import BaseTool, ToolSpec

try:  # optional dependency
    import psutil

    _PSUTIL = True
except ImportError:  # pragma: no cover - depends on environment
    psutil = None  # type: ignore[assignment]
    _PSUTIL = False

_GB = 1024**3
_NO_PSUTIL = "Librăria psutil nu e instalată. Rulează: pip install psutil"
_NO_PACTL = "Comanda 'pactl' nu a fost găsită. Verifică instalarea PipeWire/PulseAudio."
_NO_BRIGHTNESSCTL = (
    "Comanda 'brightnessctl' nu a fost găsită. "
    "Instalează cu: sudo pacman -S brightnessctl "
    "(și adaugă-ți userul în grupul 'video')."
)
_TRUE = {"da", "yes", "true", "1", "on", "mute"}
_FALSE = {"nu", "no", "false", "0", "off", "unmute"}


def _ok(name: str, text: str) -> ToolResult:
    return ToolResult(tool_name=name, content=text, success=True)


def _fail(name: str, text: str) -> ToolResult:
    return ToolResult(tool_name=name, content=text, success=False)


def _run(cmd: list[str], timeout: int = 5) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def _clamp_percent(value: Any, minimum: int) -> int | None:
    """Parse *value* as an int percent clamped to [minimum, 100]; None if invalid."""
    if isinstance(value, bool):
        return None
    try:
        return max(minimum, min(100, int(float(value))))
    except (TypeError, ValueError):
        return None


class _SimpleTool(BaseTool):
    """Small helper: a tool defined by a name, description and parameters."""

    _name = ""
    _description = ""
    _parameters: dict[str, Any] = {"type": "object", "properties": {}}
    _category = "system"
    _capabilities: tuple[str, ...] = ()
    _timeout = 10.0

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=self._name,
            description=self._description,
            parameters=self._parameters,
            category=self._category,
            required_capabilities=list(self._capabilities),
            timeout_seconds=self._timeout,
        )


# --------------------------------------------------------------------------
# Monitoring
# --------------------------------------------------------------------------


@ToolRegistry.register("status_cpu")
class StatusCpuTool(_SimpleTool):
    tool_id = "status_cpu"
    _name = "status_cpu"
    _description = (
        "Returnează utilizarea curentă a procesorului (CPU), în procente. "
        "Pentru 'cât e încărcat procesorul?', 'cum stă CPU-ul?'."
    )

    def execute(self, **params: Any) -> ToolResult:
        if not _PSUTIL:
            return _fail(self._name, _NO_PSUTIL)
        pct = psutil.cpu_percent(interval=1)
        logical = psutil.cpu_count(logical=True)
        physical = psutil.cpu_count(logical=False)
        return _ok(
            self._name,
            f"CPU: {pct}% utilizare curentă "
            f"({physical} nuclee fizice, {logical} thread-uri logice).",
        )


@ToolRegistry.register("status_ram")
class StatusRamTool(_SimpleTool):
    tool_id = "status_ram"
    _name = "status_ram"
    _description = (
        "Returnează utilizarea memoriei RAM: procent și GB. "
        "Pentru 'câtă memorie am liberă?', 'cum stă RAM-ul?'."
    )

    def execute(self, **params: Any) -> ToolResult:
        if not _PSUTIL:
            return _fail(self._name, _NO_PSUTIL)
        mem = psutil.virtual_memory()
        return _ok(
            self._name,
            f"RAM: {mem.percent}% utilizat — {mem.used / _GB:.1f} GB folosiți "
            f"din {mem.total / _GB:.1f} GB total "
            f"({mem.available / _GB:.1f} GB disponibili).",
        )


@ToolRegistry.register("status_disc")
class StatusDiscTool(_SimpleTool):
    tool_id = "status_disc"
    _name = "status_disc"
    _description = (
        "Returnează spațiul pe disc pentru un punct de montare (implicit '/'). "
        "Pentru 'cât spațiu am pe disc?', 'mai am loc?'."
    )
    _parameters = {
        "type": "object",
        "properties": {
            "cale": {
                "type": "string",
                "description": "Punctul de montare de verificat. Implicit '/'.",
            }
        },
    }

    def execute(self, **params: Any) -> ToolResult:
        if not _PSUTIL:
            return _fail(self._name, _NO_PSUTIL)
        # The model sometimes sends an empty string for optional params.
        path = str(params.get("cale") or "").strip() or "/"
        try:
            disk = psutil.disk_usage(path)
        except OSError as exc:
            return _fail(self._name, f"Nu am putut accesa calea '{path}': {exc}")
        return _ok(
            self._name,
            f"Disc ({path}): {disk.percent}% utilizat — {disk.used / _GB:.1f} GB "
            f"folosiți din {disk.total / _GB:.1f} GB total "
            f"({disk.free / _GB:.1f} GB liberi).",
        )


@ToolRegistry.register("status_temperatura")
class StatusTemperaturaTool(_SimpleTool):
    tool_id = "status_temperatura"
    _name = "status_temperatura"
    _description = (
        "Returnează temperatura senzorilor hardware disponibili (CPU etc.). "
        "Pentru 'cât de cald e procesorul?'."
    )

    def execute(self, **params: Any) -> ToolResult:
        if not _PSUTIL:
            return _fail(self._name, _NO_PSUTIL)
        try:
            sensors = psutil.sensors_temperatures()
        except AttributeError:
            return _fail(self._name, "Citirea temperaturii nu e suportată aici.")
        if not sensors:
            return _fail(
                self._name,
                "Nu am găsit senzori de temperatură accesibili "
                "(pe unele laptopuri e nevoie de lm_sensors).",
            )
        parts = [
            f"{reading.label or sensor}: {reading.current:.0f}°C"
            for sensor, readings in sensors.items()
            for reading in readings
        ]
        return _ok(self._name, " | ".join(parts))


@ToolRegistry.register("status_sistem_general")
class StatusSistemGeneralTool(_SimpleTool):
    tool_id = "status_sistem_general"
    _name = "status_sistem_general"
    _description = (
        "Rezumat al stării sistemului: CPU, RAM și disc într-un singur răspuns. "
        "Pentru 'cum stă sistemul?'."
    )

    def execute(self, **params: Any) -> ToolResult:
        if not _PSUTIL:
            return _fail(self._name, _NO_PSUTIL)
        cpu = psutil.cpu_percent(interval=0.5)
        mem = psutil.virtual_memory()
        disk = psutil.disk_usage("/")
        return _ok(
            self._name,
            f"CPU: {cpu}% | RAM: {mem.percent}% "
            f"({mem.used / _GB:.1f}/{mem.total / _GB:.1f} GB) | "
            f"Disc: {disk.percent}% ({disk.used / _GB:.1f}/{disk.total / _GB:.1f} GB)",
        )


# --------------------------------------------------------------------------
# Volume (pactl)
# --------------------------------------------------------------------------


def _is_muted() -> bool:
    try:
        res = _run(["pactl", "get-sink-mute", "@DEFAULT_SINK@"])
    except (OSError, subprocess.SubprocessError):
        return False
    return res.returncode == 0 and "yes" in res.stdout.lower()


@ToolRegistry.register("seteaza_volum")
class SeteazaVolumTool(_SimpleTool):
    tool_id = "seteaza_volum"
    _name = "seteaza_volum"
    _description = (
        "Setează volumul sistemului la un procent (0-100). "
        "Pentru 'pune volumul la X%', 'dă mai tare/încet'."
    )
    _parameters = {
        "type": "object",
        "properties": {
            "procent": {
                "type": "integer",
                "description": "Nivelul de volum dorit, între 0 și 100.",
            }
        },
        "required": ["procent"],
    }
    _capabilities = ("system:admin",)

    def execute(self, **params: Any) -> ToolResult:
        pct = _clamp_percent(params.get("procent"), 0)
        if pct is None:
            return _fail(self._name, "Parametrul 'procent' trebuie să fie un număr.")
        try:
            res = _run(["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{pct}%"])
        except FileNotFoundError:
            return _fail(self._name, _NO_PACTL)
        except (OSError, subprocess.SubprocessError) as exc:
            return _fail(self._name, f"Eroare la setarea volumului: {exc}")
        if res.returncode != 0:
            return _fail(
                self._name, f"Eroare la setarea volumului: {res.stderr.strip()}"
            )
        return _ok(self._name, f"Volum setat la {pct}%.")


@ToolRegistry.register("status_volum")
class StatusVolumTool(_SimpleTool):
    tool_id = "status_volum"
    _name = "status_volum"
    _description = (
        "Returnează nivelul curent al volumului, în procente. "
        "Pentru 'cât e volumul?', 'ce volum am?'."
    )

    def execute(self, **params: Any) -> ToolResult:
        try:
            res = _run(["pactl", "get-sink-volume", "@DEFAULT_SINK@"])
        except FileNotFoundError:
            return _fail(self._name, _NO_PACTL)
        except (OSError, subprocess.SubprocessError) as exc:
            return _fail(self._name, f"Eroare la citirea volumului: {exc}")
        if res.returncode != 0:
            return _fail(
                self._name, f"Eroare la citirea volumului: {res.stderr.strip()}"
            )
        # Never return pactl's raw output; it is unreadable when spoken aloud.
        levels = [int(p) for p in re.findall(r"(\d+)%", res.stdout)]
        if not levels:
            return _ok(self._name, res.stdout.strip())
        if min(levels) == max(levels):
            text = f"Volumul este {levels[0]}%"
        else:
            text = f"Volumul este între {min(levels)}% și {max(levels)}%"
        return _ok(self._name, text + (" (sunetul e oprit)." if _is_muted() else "."))


@ToolRegistry.register("comuta_mute")
class ComutaMuteTool(_SimpleTool):
    tool_id = "comuta_mute"
    _name = "comuta_mute"
    _description = (
        "Oprește sau pornește sunetul sistemului (mute/unmute). "
        "Pentru 'oprește sunetul', 'pune pe silent', 'pornește sunetul'."
    )
    _parameters = {
        "type": "object",
        "properties": {
            "activeaza_mute": {
                "type": "string",
                "description": "'da' pentru a opri sunetul, 'nu' pentru a-l reactiva.",
            }
        },
        "required": ["activeaza_mute"],
    }
    _capabilities = ("system:admin",)

    def execute(self, **params: Any) -> ToolResult:
        raw = str(params.get("activeaza_mute", "")).strip().lower().rstrip(".!")
        # Unknown values must be rejected: silently treating them as "unmute"
        # turned "mute it" into the opposite action in the original assistant.
        if raw in _TRUE:
            value = "1"
        elif raw in _FALSE:
            value = "0"
        else:
            return _fail(
                self._name,
                f"Valoare necunoscută pentru activeaza_mute: '{raw}'. "
                "Folosește 'da' sau 'nu'.",
            )
        try:
            res = _run(["pactl", "set-sink-mute", "@DEFAULT_SINK@", value])
        except FileNotFoundError:
            return _fail(self._name, _NO_PACTL)
        except (OSError, subprocess.SubprocessError) as exc:
            return _fail(self._name, f"Eroare: {exc}")
        if res.returncode != 0:
            return _fail(self._name, f"Eroare: {res.stderr.strip()}")
        text = "Sunet oprit (mute)." if value == "1" else "Sunet pornit."
        return _ok(self._name, text)


# --------------------------------------------------------------------------
# Brightness (brightnessctl)
# --------------------------------------------------------------------------


@ToolRegistry.register("seteaza_luminozitate")
class SeteazaLuminozitateTool(_SimpleTool):
    tool_id = "seteaza_luminozitate"
    _name = "seteaza_luminozitate"
    _description = (
        "Setează luminozitatea ecranului la un procent (1-100). "
        "Pentru 'pune luminozitatea la X%'."
    )
    _parameters = {
        "type": "object",
        "properties": {
            "procent": {
                "type": "integer",
                "description": "Luminozitatea dorită, între 1 și 100.",
            }
        },
        "required": ["procent"],
    }
    _capabilities = ("system:admin",)

    def execute(self, **params: Any) -> ToolResult:
        # Minimum is 1%: 0% turns the backlight fully off on many laptops and
        # is hard to recover from by voice.
        pct = _clamp_percent(params.get("procent"), 1)
        if pct is None:
            return _fail(self._name, "Parametrul 'procent' trebuie să fie un număr.")
        try:
            res = _run(["brightnessctl", "set", f"{pct}%"])
        except FileNotFoundError:
            return _fail(self._name, _NO_BRIGHTNESSCTL)
        except (OSError, subprocess.SubprocessError) as exc:
            return _fail(self._name, f"Eroare la setarea luminozității: {exc}")
        if res.returncode != 0:
            return _fail(
                self._name,
                f"Eroare la setarea luminozității: {res.stderr.strip()}. "
                "Verifică dacă userul e în grupul 'video'.",
            )
        return _ok(self._name, f"Luminozitate setată la {pct}%.")


@ToolRegistry.register("status_luminozitate")
class StatusLuminozitateTool(_SimpleTool):
    tool_id = "status_luminozitate"
    _name = "status_luminozitate"
    _description = (
        "Returnează luminozitatea curentă a ecranului, în procente. "
        "Pentru 'cât e luminozitatea?'."
    )

    def execute(self, **params: Any) -> ToolResult:
        try:
            cur = _run(["brightnessctl", "g"])
            mx = _run(["brightnessctl", "m"])
        except FileNotFoundError:
            return _fail(self._name, _NO_BRIGHTNESSCTL)
        except (OSError, subprocess.SubprocessError) as exc:
            return _fail(self._name, f"Eroare la citirea luminozității: {exc}")
        if cur.returncode != 0 or mx.returncode != 0:
            err = (cur.stderr or mx.stderr).strip()
            return _fail(self._name, f"Eroare la citirea luminozității: {err}")
        try:
            current, maximum = int(cur.stdout.strip()), int(mx.stdout.strip())
            percent = round(current / maximum * 100)
        except (ValueError, ZeroDivisionError):
            return _fail(self._name, "Răspuns neașteptat de la brightnessctl.")
        return _ok(self._name, f"Luminozitate: {percent}% ({current}/{maximum}).")
