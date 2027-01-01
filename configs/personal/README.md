# OpenJarvis personal extensions

Everything custom lives in `src/openjarvis/personal/` (tests in `tests/personal/`),
loaded by a guarded import at the end of `openjarvis/tools/__init__.py` and
`openjarvis/speech/__init__.py`.

## What is included

| Area | Tools / modules |
|---|---|
| Hardware | `status_cpu`, `status_ram`, `status_disc`, `status_temperatura`, `status_sistem_general`, `seteaza_volum`, `status_volum`, `comuta_mute`, `seteaza_luminozitate`, `status_luminozitate` |
| Screen control (X11) | `muta_mouse`, `click_la_pozitie`, `scrie_text`, `apasa_tasta`, `deruleaza`, `status_ecran` |
| Screen vision | `vezi_ecranul` (describe / read the screen), `gaseste_pe_ecran` (element -> pixel coordinates for the click tools) |
| Voice | Piper TTS backend (`speech.tts_backend = "piper"`) |
| Persona | `jarvis-ro` (`python -m openjarvis.personal.install`) + `jarvis-ro.toml` preset |
| Safety | command blacklist, Git checkpoints before risky tools (`shell_exec`, `file_write`, `apply_patch`, `git_commit`) |

Enable tools for an agent by adding their names to `agent.tools`.

## System dependencies (Arch)

```
sudo pacman -S brightnessctl xdotool tk       # brightness, Unicode typing, pyautogui/mouseinfo
pip install psutil pyautogui                   # psutil is already an OpenJarvis dependency
```

Piper: put `ro_RO-mihai-medium.onnx` (+ `.onnx.json`) in `~/.local/share/piper-voices/`
or set `PIPER_MODEL` / `PIPER_VOICES_DIR` / `PIPER_BINARY`.

## Environment switches

| Variable | Effect |
|---|---|
| `JARVIS_SAFETY=off` | disable blacklist **and** checkpoints (also needed to run the upstream test suite: the blacklist blocks `python -c`) |
| `JARVIS_SAFETY_CHECKPOINT=off` | disable only the Git checkpoints |
| `JARVIS_FAILSAFE_LOCKOUT_SECONDS` | how long screen input stays locked after a FailSafe (default 30) |

## Screen vision

Backends are tried in the order of `JARVIS_VISION_BACKENDS` (default
`nvidia,gemini,ollama`); those without configuration are skipped.

| Backend | Configuration |
|---|---|
| NVIDIA | `NVIDIA_API_KEY_MULTIMODAL[_2,_3]`, `NVIDIA_MODEL_MULTIMODAL` |
| Gemini | `GEMINI_API_KEY[_2.._5]`, `GEMINI_MODEL` |
| Ollama (local) | `OLLAMA_HOST`, `JARVIS_VISION_OLLAMA_MODEL` (default `qwen2.5vl`) |

* Screenshots leave the machine for NVIDIA/Gemini. Use
  `JARVIS_VISION_BACKENDS=ollama` to keep them local.
* `gaseste_pe_ecran` always uses Gemini: it relies on Gemini's `box_2d` format.
* `JARVIS_VISION_TIMEOUT` (default 90 s) bounds the whole key x model cascade.
* Text read from the screen is untrusted: the tool output is scanned for prompt
  injection and fenced as data when it looks like instructions.
* Capture uses Pillow's `ImageGrab` (needs an XCB-enabled Pillow, as on Arch) and
  falls back to `pyautogui.screenshot()`, which needs `scrot` on X11.

## Screen control notes

* X11 only. Wayland cannot inject global input.
* FailSafe: fling the mouse into the top-left corner to abort; input tools then
  refuse to act for the lockout period and tell the model to ask you.
* Without a display (SSH, systemd, Wayland) or without `tk`, the screen tools
  report "not available" instead of breaking the assistant.
