"""Multimodal providers: NVIDIA (OpenAI-compatible), Gemini, local Ollama.

Ported from jarvis-assistant (``llm_provider.intreaba_nvidia_multimodal`` and the
Gemini key rotation in ``tools/vedere.py``) onto plain ``httpx`` calls, so the
personal tools do not depend on a specific OpenJarvis engine.

Order of backends: ``JARVIS_VISION_BACKENDS`` (default ``nvidia,gemini,ollama``).
Backends without configuration (no API key) are skipped. Set it to ``ollama`` to
keep screenshots on the machine.

Keys (same names as jarvis-assistant):
    GEMINI_API_KEY, GEMINI_API_KEY_2 .. _5        model: GEMINI_MODEL
    NVIDIA_API_KEY_MULTIMODAL, ``_2``, ``_3``     model: NVIDIA_MODEL_MULTIMODAL
Ollama: ``OLLAMA_HOST`` (default http://localhost:11434), model
``JARVIS_VISION_OLLAMA_MODEL`` (default ``qwen2.5vl``).

``JARVIS_VISION_TIMEOUT`` bounds the *whole* call (default 90 s) so a long key x
model cascade can never outlive the tool's own timeout.
"""

from __future__ import annotations

import base64
import logging
import os
import time
from typing import Callable

import httpx

logger = logging.getLogger(__name__)

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_GEMINI_MODEL = "gemini-3.6-flash"
NVIDIA_FALLBACK_MODELS = ("meta/llama-3.2-90b-vision-instruct", "nvidia/neva-22b")
_REQUEST_TIMEOUT = 30.0
_TEMPORARY = {403, 429, 500, 502, 503, 504}


class VisionError(RuntimeError):
    """No backend produced an answer."""


class _RateLimited(Exception):
    """A key hit its rate limit: move on to the next key, not the next model."""


class _Gone(Exception):
    """Model retired (HTTP 410): skip it for the rest of the process."""


_retired_models: set[str] = set()


def _http() -> httpx.Client:
    return httpx.Client(timeout=_REQUEST_TIMEOUT)


def detect_mime(data: bytes) -> str:
    if data[:2] == b"\xff\xd8":
        return "image/jpeg"
    if data[:4] == b"\x89PNG":
        return "image/png"
    if data[:4] == b"GIF8":
        return "image/gif"
    if len(data) > 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


def _keys(prefix: str, count: int) -> list[str]:
    names = [prefix] + [f"{prefix}_{i}" for i in range(2, count + 1)]
    return [v.strip() for n in names if (v := os.getenv(n)) and v.strip()]


def _total_timeout() -> float:
    try:
        return max(1.0, float(os.getenv("JARVIS_VISION_TIMEOUT", "90")))
    except ValueError:
        return 90.0


def _safe(exc: Exception) -> str:
    """Error text without anything that could carry an API key."""
    text = str(exc)
    for name, value in os.environ.items():
        if value and len(value) > 8 and ("KEY" in name or "TOKEN" in name):
            text = text.replace(value, "***")
    return text


# --------------------------------------------------------------------------
# Backends. Each takes (image, mime, prompt, json_mode, deadline) and returns
# text, or raises VisionError when it cannot / should not continue.
# --------------------------------------------------------------------------


def _remaining(deadline: float) -> float:
    left = deadline - time.monotonic()
    if left <= 0:
        raise VisionError("timp depășit pentru analiza vizuală")
    return left


def _nvidia(
    image: bytes, mime: str, prompt: str, json_mode: bool, deadline: float
) -> str:
    keys = _keys("NVIDIA_API_KEY_MULTIMODAL", 3)
    if not keys:
        raise VisionError("nicio cheie NVIDIA_API_KEY_MULTIMODAL configurată")
    models = list(
        dict.fromkeys(
            [os.getenv("NVIDIA_MODEL_MULTIMODAL", "minimaxai/minimax-m3")]
            + list(NVIDIA_FALLBACK_MODELS)
        )
    )
    b64 = base64.b64encode(image).decode()
    body_messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{b64}"},
                },
            ],
        }
    ]
    last = ""
    with _http() as client:
        for key in keys:
            for model in models:
                if model in _retired_models:
                    continue
                timeout = min(_REQUEST_TIMEOUT, _remaining(deadline))
                try:
                    resp = client.post(
                        f"{NVIDIA_BASE_URL}/chat/completions",
                        headers={"Authorization": f"Bearer {key}"},
                        json={
                            "model": model,
                            "messages": body_messages,
                            "temperature": 1.0,
                            "top_p": 0.95,
                            "max_tokens": 8192,
                        },
                        timeout=timeout,
                    )
                    if resp.status_code == 429:
                        raise _RateLimited
                    if resp.status_code == 410:
                        raise _Gone
                    resp.raise_for_status()
                    text = (
                        resp.json()["choices"][0]["message"].get("content") or ""
                    ).strip()
                    if text:
                        return text
                    last = f"{model}: răspuns gol"
                except _RateLimited:
                    last = "limită de rată (429)"
                    break  # same key, any model -> 429; go to the next key
                except _Gone:
                    _retired_models.add(model)
                    last = f"{model}: retras (410)"
                except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
                    last = f"{model}: {_safe(exc)}"
    raise VisionError(f"NVIDIA a eșuat ({last})")


def _gemini(
    image: bytes, mime: str, prompt: str, json_mode: bool, deadline: float
) -> str:
    keys = _keys("GEMINI_API_KEY", 5)
    if not keys:
        raise VisionError("nicio cheie GEMINI_API_KEY configurată")
    model = os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL
    payload: dict = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "inline_data": {
                            "mime_type": mime,
                            "data": base64.b64encode(image).decode(),
                        }
                    },
                    {"text": prompt},
                ],
            }
        ]
    }
    if json_mode:
        payload["generationConfig"] = {"responseMimeType": "application/json"}
    last = ""
    with _http() as client:
        # Try every key, not just the one whose turn it is: a blocked key (403)
        # must not make the tool fail while other keys would work.
        for key in keys:
            timeout = min(_REQUEST_TIMEOUT, _remaining(deadline))
            try:
                resp = client.post(
                    f"{GEMINI_BASE_URL}/models/{model}:generateContent",
                    headers={"x-goog-api-key": key},
                    json=payload,
                    timeout=timeout,
                )
                if resp.status_code in _TEMPORARY:
                    last = f"HTTP {resp.status_code}"
                    continue
                resp.raise_for_status()
                parts = resp.json()["candidates"][0]["content"]["parts"]
                text = "".join(p.get("text", "") for p in parts).strip()
                if text:
                    return text
                last = "răspuns gol"
            except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
                last = _safe(exc)
                if isinstance(exc, httpx.HTTPStatusError):
                    raise VisionError(f"Gemini a respins cererea ({last})") from exc
    raise VisionError(f"Gemini a eșuat ({last})")


def _ollama(
    image: bytes, mime: str, prompt: str, json_mode: bool, deadline: float
) -> str:
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    if not host.startswith("http"):
        host = f"http://{host}"
    model = os.getenv("JARVIS_VISION_OLLAMA_MODEL", "qwen2.5vl")
    body = {
        "model": model,
        "stream": False,
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": [base64.b64encode(image).decode()],
            }
        ],
    }
    if json_mode:
        body["format"] = "json"
    try:
        with _http() as client:
            resp = client.post(
                f"{host}/api/chat",
                json=body,
                timeout=min(_REQUEST_TIMEOUT * 3, _remaining(deadline)),
            )
            resp.raise_for_status()
            text = (resp.json().get("message", {}).get("content") or "").strip()
    except (httpx.HTTPError, ValueError) as exc:
        raise VisionError(f"Ollama ({model}) a eșuat: {_safe(exc)}") from exc
    if not text:
        raise VisionError(f"Ollama ({model}): răspuns gol")
    return text


BACKENDS: dict[str, Callable[..., str]] = {
    "nvidia": _nvidia,
    "gemini": _gemini,
    "ollama": _ollama,
}


def _order() -> list[str]:
    raw = os.getenv("JARVIS_VISION_BACKENDS", "nvidia,gemini,ollama")
    names = [n.strip().lower() for n in raw.split(",") if n.strip()]
    return [n for n in dict.fromkeys(names) if n in BACKENDS]


def ask_vision(
    image: bytes,
    prompt: str,
    *,
    json_mode: bool = False,
    only: str | None = None,
) -> str:
    """Ask the first working backend about *image*; raise VisionError if none works."""
    mime = detect_mime(image)
    deadline = time.monotonic() + _total_timeout()
    names = [only] if only else _order()
    if not names:
        raise VisionError("niciun backend de vedere valid în JARVIS_VISION_BACKENDS")
    errors: list[str] = []
    for name in names:
        try:
            return BACKENDS[name](image, mime, prompt, json_mode, deadline)
        except VisionError as exc:
            logger.info("vision backend %s: %s", name, exc)
            errors.append(f"{name}: {exc}")
            if time.monotonic() >= deadline:
                break
    raise VisionError("; ".join(errors))
