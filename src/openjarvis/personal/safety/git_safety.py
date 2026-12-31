"""Git safety net: non-intrusive checkpoints before risky actions.

Ported from jarvis-assistant ``src/core/git_safety.py``.

A checkpoint is a commit built from a *temporary* index that holds the full
current state (tracked and untracked files, honouring ``.gitignore``). It never
touches the real index, the working tree, the active branch or the stash, and
it is anchored under ``refs/jarvis-safety/*`` so it does not show up in
``git log`` and is not collected by ``git gc``.

Recover with::

    git restore --source=<hash> --worktree -- .

A clean working tree creates no checkpoint (returns ``""``). A failed checkpoint
must never block the real action, so every error also returns ``""``.
"""

from __future__ import annotations

import logging
import os
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

from openjarvis.core.paths import get_config_dir

logger = logging.getLogger(__name__)

REF_PREFIX = "refs/jarvis-safety"
MAX_KEPT_REFS = 50
EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"  # git's empty tree


def log_path() -> Path:
    """Where checkpoints are logged, one line each."""
    return get_config_dir() / "git_safety_log.txt"


def _git(
    args: list[str],
    cwd: str,
    env: dict[str, str] | None = None,
    timeout: int = 15,
) -> str:
    res = subprocess.run(
        ["git", *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=cwd,
        env=env,
    )
    if res.returncode != 0:
        raise RuntimeError(res.stderr.strip() or f"git {args[0]} failed")
    return res.stdout.strip()


def clean_reason(reason: object) -> str:
    """One printable line, max 200 chars (the log is one line per checkpoint)."""
    text = " ".join(str(reason).split())
    return "".join(c for c in text if c.isprintable())[:200]


def _prune_old_refs(root: str, keep: int | None = None) -> None:
    """Delete checkpoint refs beyond the newest *keep*, so ``git gc`` can reclaim."""
    keep = MAX_KEPT_REFS if keep is None else keep  # read at call time, not def time
    try:
        out = _git(
            ["for-each-ref", "--sort=-refname", "--format=%(refname)", REF_PREFIX],
            root,
        )
        for ref in [r for r in out.splitlines() if r.strip()][keep:]:
            _git(["update-ref", "-d", ref], root)
    except Exception:  # best effort
        logger.debug("could not prune old safety refs", exc_info=True)


def create_checkpoint(reason: str, repo_path: str = ".") -> str:
    """Create a checkpoint; return its hash, or ``""`` if nothing was saved."""
    repo_path = os.path.abspath(repo_path or ".")
    if not os.path.isdir(repo_path):
        return ""
    tmp_index = None
    try:
        root = _git(["rev-parse", "--show-toplevel"], repo_path)
        try:
            head = _git(["rev-parse", "--verify", "-q", "HEAD"], root)
        except RuntimeError:
            head = ""  # repository without any commit

        fd, tmp_index = tempfile.mkstemp(prefix="jarvis-idx-")
        os.close(fd)
        os.unlink(tmp_index)  # git wants to create the index file itself
        env = {**os.environ, "GIT_INDEX_FILE": tmp_index}

        if head:
            _git(["read-tree", head], root, env)
        _git(["add", "-A"], root, env, timeout=30)
        tree = _git(["write-tree"], root, env)

        head_tree = EMPTY_TREE
        if head:
            head_tree = _git(["rev-parse", f"{head}^{{tree}}"], root)
        if tree == head_tree:
            return ""  # clean working tree: nothing to save

        reason_line = clean_reason(reason)
        cmd = ["commit-tree", tree, "-m", f"[Jarvis Safety Net] {reason_line}"]
        if head:
            cmd += ["-p", head]
        commit_env = {
            **env,
            "GIT_AUTHOR_NAME": "Jarvis",
            "GIT_AUTHOR_EMAIL": "jarvis@localhost",
            "GIT_COMMITTER_NAME": "Jarvis",
            "GIT_COMMITTER_EMAIL": "jarvis@localhost",
        }
        commit = _git(cmd, root, commit_env)
        stamp = f"{datetime.now():%Y%m%d-%H%M%S-%f}"
        _git(["update-ref", f"{REF_PREFIX}/{stamp}-{commit[:7]}", commit], root)
        _prune_old_refs(root)
        _log_checkpoint(commit, reason_line)
        logger.info("Git safety checkpoint %s (%s)", commit[:10], reason_line[:80])
        return commit
    except FileNotFoundError:
        logger.warning("git not found: checkpoint not saved")
        return ""
    except Exception as exc:
        logger.warning("could not create checkpoint: %s", exc)
        return ""
    finally:
        if tmp_index:
            try:
                os.unlink(tmp_index)
            except OSError:
                pass


def _log_checkpoint(commit: str, reason: str) -> None:
    try:
        path = log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(f"{datetime.now().isoformat()} | {commit} | {reason}\n")
    except Exception:  # logging is best effort
        logger.debug("could not write checkpoint log", exc_info=True)


def list_checkpoints(limit: int = 20) -> str:
    """Last *limit* logged checkpoints, newest first."""
    if limit <= 0:
        return "Niciun checkpoint afișat (limita <= 0)."
    path = log_path()
    if not path.exists():
        return "Niciun checkpoint înregistrat încă."
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    if not lines:
        return "Niciun checkpoint înregistrat încă."
    return "".join(reversed(lines[-limit:]))
