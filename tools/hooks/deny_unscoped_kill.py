"""Claude Code ``PreToolUse`` hook for the Bash tool: refuse ``pkill -f`` and ``killall``.

Several agents share the workstation, and a pattern kill takes down other
agents' JVMs and runs (2026-12-15: an unscoped ``pkill -KILL -f "java -Drl"``).
The hook reads the tool call as JSON on stdin and exits 2 with a message on
stderr (which Claude Code shows to the model) when a command of the call is
``killall`` or a ``pkill`` matching full command lines (``-f`` / ``--full``);
``kill <pid>`` and ``pkill`` by exact process name pass. The message names the
replacement: ``ws.py stop <label>`` (megamek_gym/workstation.py), or ``kill``
with the PIDs the agent started. Anything it cannot parse passes: the hook
never blocks by mistake.

Settings to add (the hook is not installed by this file; ``docs/training.md``
"Workstation jobs")::

    {"hooks": {"PreToolUse": [{"matcher": "Bash", "hooks": [{"type": "command",
      "command": "python3 \"$CLAUDE_PROJECT_DIR\"/tools/hooks/deny_unscoped_kill.py"}]}]}}
"""
import argparse
import json
import re
import shlex
import sys

MESSAGE = ("Blocked: {what} kills by pattern and can take down other agents' processes on this "
           "shared workstation. Stop your own job with `poetry run python ws.py stop <your label>` "
           "(`ws.py status` lists jobs), or `kill <pid>` with the PIDs you started.")

_PREFIXES = {"sudo", "env", "nohup", "exec", "command", "time", "nice", "ionice", "setsid", "timeout",
             "xargs", "then", "do", "else", "!", "{", "("}
_OPERATORS = {";", "&&", "||", "|", "&", "|&", "\n", "(", ")"}


def _commands(command):
    """The command of a shell line as lists of words, one per simple command."""
    lex = shlex.shlex(command, posix=True, punctuation_chars=";&|()")
    lex.whitespace = " \t\r"
    lex.whitespace_split = True
    lex.commenters = ""
    words, out = [], []
    for tok in lex:
        parts = tok.split("\n") if "\n" in tok else [tok]
        for i, part in enumerate(parts):
            if i:
                out.append(words)
                words = []
            if part in _OPERATORS or (part and set(part) <= set(";&|()")):
                out.append(words)
                words = []
            elif part:
                words.append(part)
    out.append(words)
    return [w for w in out if w]


def _head(words):
    """Index of the program name: after VAR=value words and wrappers such as ``timeout 5``."""
    i = 0
    while i < len(words):
        w = words[i]
        if re.fullmatch(r"[A-Za-z_]\w*=.*", w):
            i += 1
        elif w in _PREFIXES:
            i += 1
            while i < len(words) and (words[i].startswith("-") or re.fullmatch(r"[\d.]+[smhd]?", words[i])):
                i += 1
        else:
            break
    return i


def violation(command, depth=0):
    """``"killall"`` / ``"pkill -f"`` when a command of the line is one, else None."""
    try:
        commands = _commands(command)
    except ValueError:
        return None
    for words in commands:
        i = _head(words)
        if i >= len(words):
            continue
        prog = words[i].rsplit("/", 1)[-1]
        if prog == "killall":
            return "killall"
        if prog == "pkill":
            for a in words[i + 1:]:
                if a == "--":
                    break
                if a == "--full" or (re.fullmatch(r"-[0-9A-Za-z]+", a) and "f" in a):
                    return "pkill -f"
        if prog in ("bash", "sh", "zsh", "dash") and "-c" in words[i + 1:]:
            j = words.index("-c", i + 1)
            if j + 1 < len(words) and depth < 3:
                inner = violation(words[j + 1], depth + 1)
                if inner:
                    return inner
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 epilog="Reads the hook's JSON from stdin; exit 2 = blocked.")
    ap.parse_args(argv)
    try:
        data = json.load(sys.stdin)
        if data.get("tool_name") not in (None, "Bash"):
            return 0
        command = (data.get("tool_input") or {}).get("command") or ""
    except (ValueError, AttributeError):
        return 0
    what = violation(command) if isinstance(command, str) else None
    if what:
        print(MESSAGE.format(what=f"`{what}`"), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
