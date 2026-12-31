"""Piper TTS backend (local, offline, Romanian voice supported).

Ported from jarvis-assistant ``src/core/tts.py``. Piper is run as an external
process (text on stdin, WAV file out), so no Python dependency is needed.

Configuration (environment variables):

``PIPER_BINARY``      path/name of the ``piper`` executable (default ``piper``)
``PIPER_MODEL``       default ``.onnx`` voice model
``PIPER_VOICES_DIR``  folder with ``*.onnx`` voices, so ``voice_id`` can be a
                      bare name such as ``ro_RO-mihai-medium``
                      (default ``~/.local/share/piper-voices``)

Select it with ``speech.tts_backend = "piper"`` in the OpenJarvis config.
"""

from __future__ import annotations

import io
import logging
import os
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import List

from openjarvis.core.registry import TTSRegistry
from openjarvis.speech.tts import TTSBackend, TTSResult

logger = logging.getLogger(__name__)

_DEFAULT_VOICE = "ro_RO-mihai-medium"
_TIMEOUT_SECONDS = 60
# Piper's CLI spelled this flag with underscores in the original release and
# with dashes in the newer one; we try both.
_LENGTH_SCALE_FLAGS = ("--length_scale", "--length-scale")


def _voices_dir() -> Path:
    raw = os.getenv("PIPER_VOICES_DIR", "~/.local/share/piper-voices")
    return Path(os.path.expandvars(raw)).expanduser()


def _binary() -> str:
    return os.getenv("PIPER_BINARY", "piper")


def _resolve_model(voice_id: str) -> Path | None:
    """Return the ``.onnx`` file to use, or None if none can be found."""
    if voice_id:
        direct = Path(voice_id).expanduser()
        if direct.suffix == ".onnx" and direct.is_file():
            return direct
        named = _voices_dir() / (
            voice_id if voice_id.endswith(".onnx") else f"{voice_id}.onnx"
        )
        if named.is_file():
            return named
        return None
    env_model = os.getenv("PIPER_MODEL")
    if env_model:
        path = Path(os.path.expandvars(env_model)).expanduser()
        return path if path.is_file() else None
    default = _voices_dir() / f"{_DEFAULT_VOICE}.onnx"
    return default if default.is_file() else None


def _wav_info(audio: bytes) -> tuple[int, float]:
    """Return ``(sample_rate, duration_seconds)`` for WAV bytes."""
    try:
        with wave.open(io.BytesIO(audio)) as wav:
            rate = wav.getframerate()
            return rate, wav.getnframes() / float(rate or 1)
    except (wave.Error, EOFError):
        return 22050, 0.0


@TTSRegistry.register("piper")
class PiperTTSBackend(TTSBackend):
    """Text-to-speech through the local ``piper`` executable.

    Output is always WAV; ``output_format`` is accepted for interface
    compatibility but other formats are not produced.
    """

    backend_id = "piper"

    def synthesize(
        self,
        text: str,
        *,
        voice_id: str = "",
        speed: float = 1.0,
        output_format: str = "wav",
    ) -> TTSResult:
        text = (text or "").strip()
        if not text:
            raise ValueError("Text must not be empty.")
        exe = shutil.which(_binary())
        if exe is None:
            raise RuntimeError(f"Piper executable not found: {_binary()!r}")
        model = _resolve_model(voice_id)
        if model is None:
            raise RuntimeError(
                "Piper voice model not found. Set PIPER_MODEL or put the "
                f".onnx file in {_voices_dir()}."
            )

        scale = 1.0 / speed if speed and speed > 0 else 1.0
        with tempfile.TemporaryDirectory(prefix="oj-piper-") as tmp:
            out = Path(tmp) / "out.wav"
            audio = self._run(exe, model, out, text, scale)

        rate, duration = _wav_info(audio)
        return TTSResult(
            audio=audio,
            format="wav",
            duration_seconds=duration,
            voice_id=model.stem,
            sample_rate=rate,
        )

    @staticmethod
    def _run(exe: str, model: Path, out: Path, text: str, scale: float) -> bytes:
        last_err = ""
        flags = _LENGTH_SCALE_FLAGS if abs(scale - 1.0) > 1e-6 else (None,)
        for flag in flags:
            cmd = [exe, "--model", str(model), "--output_file", str(out)]
            if flag:
                cmd += [flag, f"{scale:.3f}"]
            try:
                res = subprocess.run(
                    cmd,
                    input=text,
                    capture_output=True,
                    text=True,
                    timeout=_TIMEOUT_SECONDS,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError("Piper timed out.") from exc
            if res.returncode == 0 and out.is_file() and out.stat().st_size > 0:
                return out.read_bytes()
            last_err = (res.stderr or "").strip()
            if "unrecognized" not in last_err.lower():
                break
        raise RuntimeError(f"Piper failed: {last_err or 'no audio produced'}")

    def available_voices(self) -> List[str]:
        folder = _voices_dir()
        if not folder.is_dir():
            return []
        return sorted(p.stem for p in folder.glob("*.onnx"))

    def health(self) -> bool:
        return shutil.which(_binary()) is not None and _resolve_model("") is not None


__all__ = ["PiperTTSBackend"]
