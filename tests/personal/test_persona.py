"""Tests for the Romanian persona and its installer."""

from __future__ import annotations

from openjarvis.core.config import MemoryFilesConfig
from openjarvis.personal import install
from openjarvis.prompt.builder import SystemPromptBuilder


def test_install_copies_and_keeps_edits(tmp_path):
    written = install.install_persona(dest_root=tmp_path)
    names = {p.name for p in written}
    assert names == {"SOUL.md", "USER.md", "MEMORY.md"}

    user = tmp_path / install.PERSONA_NAME / "USER.md"
    user.write_text("editat de utilizator", encoding="utf-8")
    assert install.install_persona(dest_root=tmp_path) == []
    assert user.read_text(encoding="utf-8") == "editat de utilizator"


def test_force_overwrites(tmp_path):
    install.install_persona(dest_root=tmp_path)
    user = tmp_path / install.PERSONA_NAME / "USER.md"
    user.write_text("x", encoding="utf-8")
    install.install_persona(force=True, dest_root=tmp_path)
    assert "Vasea" in user.read_text(encoding="utf-8")


def test_persona_reaches_system_prompt(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENJARVIS_HOME", str(tmp_path / "home"))
    install.install_persona(dest_root=tmp_path / "home" / "personas")
    builder = SystemPromptBuilder(
        agent_template="BASE",
        memory_files_config=MemoryFilesConfig(persona_name=install.PERSONA_NAME),
    )
    prompt = builder.build()
    assert "Tu ești Jarvis" in prompt
    assert "Vasea" in prompt


def test_main_prints_config(capsys):
    assert install.main(["--print-config"]) == 0
    assert "persona_name" in capsys.readouterr().out
