"""Install the personal persona into the OpenJarvis config directory.

Usage::

    python -m openjarvis.personal.install            # copy persona (keeps edits)
    python -m openjarvis.personal.install --force    # overwrite existing files
    python -m openjarvis.personal.install --print-config
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from openjarvis.core.paths import get_config_dir

PERSONA_NAME = "jarvis-ro"
_SOURCE = Path(__file__).parent / "personas" / PERSONA_NAME
_CONFIG_SNIPPET = Path(__file__).parents[3] / "configs" / "personal" / "jarvis-ro.toml"


def install_persona(
    *, force: bool = False, dest_root: Path | None = None
) -> list[Path]:
    """Copy the persona files; return the files written.

    Existing files are kept unless *force* is set, so edits to ``USER.md`` and
    the accumulated ``MEMORY.md`` are never lost by re-running the installer.
    """
    root = dest_root if dest_root is not None else get_config_dir() / "personas"
    dest = root / PERSONA_NAME
    dest.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for src in sorted(_SOURCE.glob("*.md")):
        target = dest / src.name
        if target.exists() and not force:
            continue
        shutil.copyfile(src, target)
        written.append(target)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="overwrite files")
    parser.add_argument(
        "--print-config", action="store_true", help="print the config snippet"
    )
    args = parser.parse_args(argv)

    if args.print_config:
        if not _CONFIG_SNIPPET.is_file():
            print("Config snippet not found (not running from a source checkout).")
            return 1
        print(_CONFIG_SNIPPET.read_text(encoding="utf-8"))
        return 0

    written = install_persona(force=args.force)
    if written:
        for path in written:
            print(f"scris: {path}")
    else:
        print("Persona e deja instalată (folosește --force pentru a suprascrie).")
    print("Setează memory_files.persona_name = 'jarvis-ro' în config.toml.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
