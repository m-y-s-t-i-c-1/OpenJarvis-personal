"""Tests for the Piper TTS backend using a fake ``piper`` executable."""

from __future__ import annotations

import importlib
import stat
import sys
import wave

import pytest

import openjarvis.speech  # noqa: F401  (registers backends)
from openjarvis.core.registry import TTSRegistry
from openjarvis.personal.speech import piper_tts


@pytest.fixture(autouse=True)
def _register():
    # The shared conftest clears registries between tests; re-register.
    importlib.reload(piper_tts)


def _fake_piper(path, *, reject_underscore_flag=False, fail=False):
    """Write a fake piper script that records its args and emits a tiny WAV."""
    script = f"""#!{sys.executable}
import sys, wave
args = sys.argv[1:]
text = sys.stdin.read()
open(sys.argv[0] + ".log", "w").write(" ".join(args) + "|" + text)
if {fail!r}:
    sys.stderr.write("boom"); sys.exit(2)
if {reject_underscore_flag!r} and "--length_scale" in args:
    sys.stderr.write("error: unrecognized arguments: --length_scale"); sys.exit(2)
out = args[args.index("--output_file") + 1]
with wave.open(out, "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(22050)
    w.writeframes(b"\\x00\\x00" * 22050)
"""
    path.write_text(script)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


@pytest.fixture
def env(tmp_path, monkeypatch):
    voices = tmp_path / "voices"
    voices.mkdir()
    (voices / "ro_RO-mihai-medium.onnx").write_bytes(b"x")
    (voices / "ro_RO-other.onnx").write_bytes(b"x")
    exe = _fake_piper(tmp_path / "piper")
    monkeypatch.setenv("PIPER_BINARY", str(exe))
    monkeypatch.setenv("PIPER_VOICES_DIR", str(voices))
    monkeypatch.delenv("PIPER_MODEL", raising=False)
    return tmp_path, voices, exe


def _backend():
    return piper_tts.PiperTTSBackend()


def test_registered():
    assert TTSRegistry.contains("piper")


def test_synthesize_returns_wav(env):
    res = _backend().synthesize("Salut, lume!")
    assert res.format == "wav"
    assert res.sample_rate == 22050
    assert res.duration_seconds == pytest.approx(1.0)
    assert res.voice_id == "ro_RO-mihai-medium"
    assert res.audio[:4] == b"RIFF"


def test_text_goes_over_stdin(env):
    tmp, _, exe = env
    _backend().synthesize("bună ziua")
    log = (tmp / "piper.log").read_text()
    assert log.endswith("|bună ziua")


def test_named_voice_resolved_from_voices_dir(env):
    res = _backend().synthesize("x", voice_id="ro_RO-other")
    assert res.voice_id == "ro_RO-other"


def test_unknown_voice_errors(env):
    with pytest.raises(RuntimeError, match="voice model"):
        _backend().synthesize("x", voice_id="nu-exista")


def test_empty_text_rejected(env):
    with pytest.raises(ValueError):
        _backend().synthesize("   ")


def test_speed_uses_length_scale(env):
    tmp, _, _ = env
    _backend().synthesize("x", speed=2.0)
    assert "--length_scale 0.500" in (tmp / "piper.log").read_text()


def test_speed_falls_back_to_dashed_flag(env, tmp_path, monkeypatch):
    exe = _fake_piper(tmp_path / "piper2", reject_underscore_flag=True)
    monkeypatch.setenv("PIPER_BINARY", str(exe))
    _backend().synthesize("x", speed=2.0)
    assert "--length-scale 0.500" in (tmp_path / "piper2.log").read_text()


def test_failure_raises_with_stderr(env, tmp_path, monkeypatch):
    exe = _fake_piper(tmp_path / "piper3", fail=True)
    monkeypatch.setenv("PIPER_BINARY", str(exe))
    with pytest.raises(RuntimeError, match="boom"):
        _backend().synthesize("x")


def test_health_and_voices(env, monkeypatch):
    b = _backend()
    assert b.health()
    assert b.available_voices() == ["ro_RO-mihai-medium", "ro_RO-other"]
    monkeypatch.setenv("PIPER_BINARY", "binar-inexistent-xyz")
    assert not b.health()


def test_health_false_without_model(env, monkeypatch, tmp_path):
    monkeypatch.setenv("PIPER_VOICES_DIR", str(tmp_path / "gol"))
    assert not _backend().health()


def test_output_is_valid_wav(env, tmp_path):
    res = _backend().synthesize("x")
    f = tmp_path / "o.wav"
    res.save(f)
    with wave.open(str(f)) as w:
        assert w.getnchannels() == 1
