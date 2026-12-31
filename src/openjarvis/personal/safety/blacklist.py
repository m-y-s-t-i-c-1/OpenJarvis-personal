# ruff: noqa: E501
"""Command blacklist for shell-like tools (ported from jarvis-assistant).

Patterns are regexes matched case-insensitively against the free-form
arguments of a tool call. A match blocks the call outright, with no
confirmation and no exceptions. Anchors (word boundaries, lookbehinds) keep
false positives low: ``halt`` must not block ``asphalt``, ``rm -f`` must not
block ``confirm -f``.
"""

from __future__ import annotations

import re
from typing import Any, Mapping

# Oprire/restart sistem. Definit separat, ca să poată fi tratat diferit pentru
# unelte care primesc text liber (scrie_text) — vezi verifica_blacklist.
_PATTERN_OPRIRE = r"\b(shutdown|reboot|halt|poweroff)\b"
# Varianta "ca și comandă": la început de text / după ; & | newline, opțional cu sudo,
# sau prin systemctl. Nu prinde propoziții ca „trebuie să dau reboot la router".
_PATTERN_OPRIRE_CA_COMANDA = (
    r"(?:^|[;&|\n]\s*)(?:sudo\s+)?(?:shutdown|reboot|halt|poweroff)\b"
    r"|\bsystemctl\s+(?:\w+\s+)*(?:reboot|poweroff|halt|suspend|hibernate)\b"
)

# ---- Pattern-uri blocate complet (blacklist) ----

# ---- Patterns blocked completely ----
BLACKLIST_PATTERNS = [
    # FIX: pattern-urile nu aveau limite de cuvânt, deci "halt" bloca
    # "asphalt", "rm -f" bloca "confirm -f"/"perform -rf", "exec " bloca
    # "execute"-uri etc. Acum (?<![\w-]) / \b ancorează la cuvânt întreg.
    # FIX: `-[rRfF]+` imediat după `rm` lăsa să treacă `rm -vrf`, `rm -v -rf`, `rm -iR`.
    r"(?<![\w-])rm\b[^\n;&|]*\s-\w*[rRfF]\w*",  # rm -rf, rm foo -rf și variante
    r"(?<![\w-])rm\b[^\n;&|]*\s--recursive",  # rm --recursive (indiferent de poziție)
    r":\s*\(\s*\)\s*\{.*\}",         # fork bomb
    r"\bmkfs\.",                    # formatare disc
    r"\bdd\s+if=",                  # dd (suprascrierea discului)
    r">\s*/dev/(sd|nvme|vd)",       # scriere directă pe disc
    r"\bchmod\b[^\n;&|]*\s0?777\b",          # permisiuni 777/0777 (indiferent de ordinea flagurilor)
    r"\bchown\s+-R.*root",          # schimbare owner la root recursiv
    r"\bsudo\s+rm\b",              # rm cu sudo
    _PATTERN_OPRIRE,  # oprire/restart sistem
    r"(?:^|[;&|]\s*)(?:sudo\s+)?passwd\b",  # comanda passwd (nu orice text cu "passwd")
    r"\b(useradd|userdel|usermod)\b",  # modificare utilizatori sistem
    r"\b(visudo|sudoers)\b",        # modificare privilegii sudo
    r"\bcrontab\s+-[re]",           # modificare cron jobs
    r"\b(iptables|nftables)\b",     # modificare firewall
    r"\bcurl\b.+\|\s*(bash|sh)\b",  # pipe curl direct în shell
    r"\bwget\b.+\|\s*(bash|sh)\b",  # pipe wget direct în shell
    r"(?:^|[;&|]\s*)(?:eval|exec)\s+",   # eval/exec ca și comandă shell
    r"\bbase64\s+(--decode|-d).*\|",  # decode base64 și pipe (ofuscare)
    # FIX: `.*-c` bloca și `python build.py -c 'cfg'` (-c e flag-ul scriptului).
    # Acum doar `-c` care aparține interpretorului (imediat după python + opțiuni).
    r"\bpython[\d.]*\s+(?:-[\w.]+\s+)*-\w*c\s+['\"]", # python -c "cod arbitrar"
    # FIX: înainte `\bsubprocess\b` bloca orice text cu cuvântul "subprocess";
    # acum doar apelurile efective.
    r"\bos\.system\s*\(|\bsubprocess\.(run|call|Popen|check_output|check_call)\b",
    # Adăugate: operații distructive neacoperite înainte
    r"(?<![\w-])--force(?:-with-lease)?\b",   # git push --force
    r"\bgit\s+reset\s+--hard\b",
    r"\bgit\s+clean\s+-\w*f",
    r"\bshred\b",
    # Adăugate: formele de mkfs/dd/interpretoare care ocoleau regulile de mai sus
    r"\bmkfs\b",                                   # mkfs fără punct (mkfs /dev/sdb1)
    r"\bdd\b[^\n]*\bof=/dev/",                      # dd of=/dev/... indiferent de ordinea argumentelor
    r"\b(node|nodejs|perl|ruby|php)\s+(?:-\w+\s+)*-[eE]\b",  # interpretor cu cod inline
    r"\bpython[\d.]*\s+(?:-[\w.]+\s+)*-\w*c\b",       # python -c, cu sau fără ghilimele
    r"\bfind\b.*\s-delete\b",
    r"\bfind\b.*-exec\s+rm\b",   # FIX: ocolea regula de mai sus
    # FIX: ocoliri ale regulilor de mai sus (--force, curl | bash, git reset --hard):
    r"\bgit\s+push\b[^\n]*\s-[a-z]*f[a-z]*(?:\s|$)",   # git push -f / -fu
    r"\bgit\s+push\b[^\n]*\s\+\S",                     # git push origin +main
    r"\b(?:curl|wget)\b.+\|\s*(?:sudo\s+(?:-\S+\s+)*)?(?:/\S*/)?(?:ba|z|da|k)?sh\b",  # | sudo bash, | /bin/sh
    r"\b(?:curl|wget)\b.+\|\s*(?:sudo\s+(?:-\S+\s+)*)?(?:/\S*/)?python[\d.]*\b",     # | python
    r"\bsudo\s+(?:-\S+\s+)*(?:/\S*/)?(?:ba|z|da|k)?sh\b",   # sudo bash / sudo -E sh
    r"\bsudo\s+(?:su|-[si])\b",                        # sudo su / sudo -s / sudo -i
    r"\bgit\s+branch\s+-[a-z]*(?-i:D)\b",              # git branch -D (nu și -d, cel sigur)
    r"\bgit\s+(?:checkout|restore)\s+(?:--\s+)?\.(?:\s|$)",   # git checkout . / git restore .
    # Adăugate: operații distructive care nu erau acoperite (scrie_text / unelte de developer)
    r"\bkill\b[^\n;&|]*\s-1(?:\s|$)",                  # kill -9 -1 (omoară toate procesele utilizatorului)
    r"\b(?:pkill|killall)\b",                           # oprire proces după nume (Xorg, sshd etc.)
    r"\btruncate\s",                                    # golește fișiere
    r">>?\s*(?:~|\$HOME|/home/[^\s/]+)/\.\w+",           # suprascriere/append în fișiere ascunse (~/.bashrc, ~/.ssh)
    r">>?\s*/(?:etc|boot|usr|bin|sbin|lib\w*)/",          # scriere în directoare de sistem
    r"\bsystemctl\s+(?!--user)(?:\w+\s+)*(?:stop|disable|mask)\b",  # oprire servicii de sistem (nu --user)
    r"\bmv\b[^\n;&|]*\s/dev/null\b",                    # mv ceva /dev/null (distruge fișierul)
    r"(?:^|[;&|]\s*)(?:/\S*/)?(?:ba|z|da|k)?sh\s+-c\b",   # sh -c / bash -c
    r"\benv\s+(?:\S+\s+)*(?:/\S*/)?(?:ba|z|da|k)?sh\b",   # env sh / env bash
    r"\bxargs\s+[^\n;&|]*\brm\b",                         # xargs rm
    r"\bawk\b[^\n;&|]*\bsystem\s*\(",                     # awk 'BEGIN{system(...)}'
    r"\bnc\b[^\n;&|]*\s-e\b",                             # nc -e (reverse shell)
    r"\bkill\b[^\n;&|]*\s(?:-9\s+)?1(?:\s|$)",            # kill -9 1 (init/PID 1)
    r"\b(?:mv|scp)\b[^\n;&|]*(?:~|\$HOME|/home/[^\s/]+)?/\.ssh\b",  # mutare/exfiltrare ~/.ssh
    r"\bgit\s+stash\s+(?:drop|clear)\b",                  # ștergere ireversibilă stash
]

_COMPILED = [re.compile(p, re.IGNORECASE) for p in BLACKLIST_PATTERNS]
_SHUTDOWN_AS_COMMAND = re.compile(_PATTERN_OPRIRE_CA_COMANDA, re.IGNORECASE)

# Parameters that carry free text (commit messages, file names, ...) rather than
# a command. They are not scanned, otherwise ``git commit -m "fix shutdown
# handler"`` or a file called ``halt.py`` would be blocked.
FREE_TEXT_PARAMS: dict[str, set[str]] = {
    "git_commit": {"message", "files", "repo_path"},
    "file_write": {"content", "path"},
    "apply_patch": {"patch", "path"},
}

# Tools that type free text: only block shutdown when the text looks like a command.
TYPED_TEXT_TOOLS: set[str] = {"scrie_text", "keyboard_type"}


def check_blacklist(
    tool_name: str, arguments: Mapping[str, Any]
) -> tuple[bool, str]:
    """Return ``(True, "")`` if the call is clean, else ``(False, reason)``."""
    skipped = FREE_TEXT_PARAMS.get(tool_name, set())
    text = " ".join(str(v) for k, v in arguments.items() if k not in skipped)
    for pattern in _COMPILED:
        if tool_name in TYPED_TEXT_TOOLS and pattern.pattern == _PATTERN_OPRIRE:
            pattern = _SHUTDOWN_AS_COMMAND
        if pattern.search(text):
            return False, (
                f"Apelul '{tool_name}' a fost blocat de securitate: "
                f"pattern periculos detectat ({pattern.pattern!r})."
            )
    return True, ""

