"""Claude Code ``PreToolUse`` hook for the Bash tool: refuse ``pkill -f`` and ``killall``.

Several agents share the workstation, and a pattern kill takes down other
agents' JVMs and runs (2026-12-15: an unscoped ``pkill -KILL -f "java -Drl"``).
The hook reads the tool call as JSON on stdin and exits 2 with a message on
stderr (which Claude Code shows to the model) when a command of the call is
``killall`` (``killall5``), a ``pkill`` matching full command lines (``-f`` /
``--full``) or the same kill by another route (``pgrep -f … | xargs kill``,
``kill $(pgrep -f …)``); ``kill <pid>``, ``pkill -P <pid>`` and ``pkill`` /
``pgrep`` by exact process name pass. The message names the replacement:
``ws.py stop <label>`` (megamek_gym/workstation.py), or ``kill`` with the PIDs
the agent started.

The line is read the way the shell reads it: quotes, comments, ``;`` ``&&``
``|`` and newlines, ``$(…)`` and backticks, wrappers (``sudo -u root``,
``timeout 5``, ``watch``, ``xargs`` …), ``bash -c`` / ``-lc`` strings, and
here-documents (their body is data unless a shell runs it or, unquoted, it
expands ``$(…)``). A line it cannot parse (an unterminated quote) gets a
conservative word scan that blocks a kill word anywhere in it; so does a line
beyond the caps that keep adversarial input fast (`MAX_LEN` characters,
`MAX_DEPTH` nested ``$(…)`` / ``bash -c`` levels). Known limit: a
kill inside another interpreter's string (``python -c 'os.system("pkill -f
x")'``) or on another machine (``ssh box 'pkill -f x'``) is not seen.

The hook **fails open**, deliberately: an internal error (any exception, input
that is not the hook's JSON, unknown arguments) allows the call with exit 0 and
a note on stderr, never exit 1 or 2, so a bug in the hook cannot block every
Bash call of every agent.

Settings to add (the hook is not installed by this file; ``docs/training.md``
"Workstation jobs")::

    {"hooks": {"PreToolUse": [{"matcher": "Bash", "hooks": [{"type": "command",
      "command": "python3 \"$CLAUDE_PROJECT_DIR\"/tools/hooks/deny_unscoped_kill.py"}]}]}}
"""
import argparse
import json
import re
import sys

MESSAGE = ("Blocked: {what} kills by pattern and can take down other agents' processes on this "
           "shared workstation. Stop your own job with `poetry run python ws.py stop <your label>` "
           "(`ws.py status` lists jobs), or `kill <pid>` with the PIDs you started.")

#: Words that run the command after them, with the options of each that take a value.
_WRAPPERS = {
    "sudo": {"-u", "-g", "-h", "-p", "-C", "-D", "-r", "-t", "-U", "-T"},
    "env": {"-u", "-C", "-S"}, "nice": {"-n"}, "ionice": {"-c", "-n", "-p"},
    "timeout": {"-s", "-k"}, "watch": {"-n", "-x"}, "stdbuf": {"-i", "-o", "-e"},
    "xargs": {"-n", "-I", "-P", "-L", "-s", "-d", "-E", "-a"}, "taskset": set(), "chrt": set(),
    "nohup": set(), "exec": set(), "command": set(), "builtin": set(), "time": set(),
    "setsid": set(), "then": set(), "do": set(), "else": set(), "elif": set(), "if": set(),
    "while": set(), "until": set(), "!": set(), "{": set(), "}": set(),
}
_SHELLS = {"bash", "sh", "zsh", "dash", "ksh"}
#: Beyond these the line gets the conservative word scan (`_scan`) instead of a
#: parse: each nesting level re-reads its text, so this bounds the work.
MAX_LEN = 32768
MAX_DEPTH = 6
_OPS = ";&|()"


class _Unparsable(ValueError):
    pass


class _Cmd:
    """One simple command: its words, the command texts its words substitute
    (``$(…)`` / backticks), its here-document bodies, and whether a ``|``
    joins it to the command before it."""

    def __init__(self, piped=False):
        self.words, self.subs, self.heredocs, self.piped = [], [], [], piped


def _read_until(text, i, close):
    """Index of the unescaped *close* character at or after *i*."""
    while i < len(text):
        if text[i] == "\\":
            i += 2
            continue
        if text[i] == close:
            return i
        i += 1
    raise _Unparsable(f"no closing {close}")


def _read_paren(text, i):
    """*text[i:]* follows ``$(``: the index of the matching ``)``."""
    depth = 1
    while i < len(text):
        c = text[i]
        if c == "\\":
            i += 2
            continue
        if c in "'\"":
            i = (_read_until(text, i + 1, "'") if c == "'" else _read_until(text, i + 1, '"')) + 1
            continue
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise _Unparsable("no closing )")


def _parse(text):
    """The simple commands of a shell line (`_Cmd`), in order."""
    cmds = [_Cmd()]
    word = None              # the word being read (None: between words)
    pending = []             # here-documents declared on the current line: (cmd, delimiter, quoted, strip)
    skip_target = False      # the next word is a redirection's target
    i, n = 0, len(text)

    def end_word():
        nonlocal word, skip_target
        if word is not None:
            if skip_target:
                skip_target = False
            else:
                cmds[-1].words.append(word)
        word = None

    def end_cmd(piped=False):
        end_word()
        cmds.append(_Cmd(piped))

    while i < n:
        c = text[i]
        if c in " \t\r":
            end_word()
        elif c == "\n":
            end_word()
            i += 1
            for cmd, delim, quoted, strip in pending:     # the bodies follow the line
                lines = []
                while i < n:
                    j = text.find("\n", i)
                    j = n if j < 0 else j
                    line = text[i:j]
                    i = j + 1
                    if (line.lstrip("\t") if strip else line) == delim:
                        break
                    lines.append(line)
                cmd.heredocs.append(("\n".join(lines), quoted))
            pending = []
            cmds.append(_Cmd())
            continue
        elif c == "#" and word is None:
            j = text.find("\n", i)
            i = n if j < 0 else j
            continue
        elif c == "\\":
            word = (word or "") + text[i + 1:i + 2]
            i += 2
            continue
        elif c == "'":
            j = _read_until(text, i + 1, "'")
            word = (word or "") + text[i + 1:j]
            i = j
        elif c == '"':
            j = i + 1
            chunk = []
            while True:
                if j >= n:
                    raise _Unparsable("no closing quote")
                d = text[j]
                if d == "\\":
                    chunk.append(text[j + 1:j + 2])
                    j += 2
                    continue
                if d == '"':
                    break
                if d == "`":
                    k = _read_until(text, j + 1, "`")
                    cmds[-1].subs.append(text[j + 1:k])
                    chunk.append(text[j:k + 1])
                    j = k + 1
                    continue
                if text.startswith("$(", j) and not text.startswith("$((", j):
                    k = _read_paren(text, j + 2)
                    cmds[-1].subs.append(text[j + 2:k])
                    chunk.append(text[j:k + 1])
                    j = k + 1
                    continue
                chunk.append(d)
                j += 1
            word = (word or "") + "".join(chunk)
            i = j
        elif c == "`":
            j = _read_until(text, i + 1, "`")
            cmds[-1].subs.append(text[i + 1:j])
            word = (word or "") + text[i:j + 1]
            i = j
        elif text.startswith("$(", i) and not text.startswith("$((", i):
            j = _read_paren(text, i + 2)
            cmds[-1].subs.append(text[i + 2:j])
            word = (word or "") + text[i:j + 1]
            i = j
        elif text.startswith("<<", i) and not text.startswith("<<<", i):
            end_word()
            i += 2
            strip = i < n and text[i] == "-"
            i += strip
            while i < n and text[i] in " \t":
                i += 1
            j = i
            delim, quoted = [], False
            while j < n and text[j] not in " \t\n;&|()<>":
                if text[j] in "'\"":
                    k = _read_until(text, j + 1, text[j])
                    delim.append(text[j + 1:k])
                    quoted = True
                    j = k + 1
                    continue
                if text[j] == "\\":
                    quoted = True
                    delim.append(text[j + 1:j + 2])
                    j += 2
                    continue
                delim.append(text[j])
                j += 1
            pending.append((cmds[-1], "".join(delim), quoted, strip))
            i = j
            continue
        elif c in "<>":
            end_word()
            while i + 1 < n and text[i + 1] in "<>&|":
                i += 1
            skip_target = True
        elif c in _OPS:
            piped = c == "|" and not text.startswith("||", i) and not (i and text[i - 1] == "|")
            if c == "|" and i + 1 < n and text[i + 1] == "&":
                i += 1
            end_cmd(piped=piped)
        else:
            word = (word or "") + c
        i += 1
    end_word()
    return [cmd for cmd in cmds if cmd.words or cmd.subs or cmd.heredocs]


def _head(words):
    """Index of the program name: after ``VAR=value`` words and wrappers with
    their options (``sudo -u root``, ``timeout 5``, ``nice -n 5``)."""
    i = 0
    while i < len(words):
        w = words[i]
        if re.fullmatch(r"[A-Za-z_]\w*=.*", w):
            i += 1
        elif w.rsplit("/", 1)[-1] in _WRAPPERS:
            takes = _WRAPPERS[w.rsplit("/", 1)[-1]]
            i += 1
            while i < len(words):
                a = words[i]
                if a in takes:
                    i += 2
                elif a.startswith("-") or re.fullmatch(r"[\d.]+[smhd]?|0x[0-9a-fA-F]+|[\d,-]+", a):
                    i += 1
                else:
                    break
        else:
            break
    return i


def _pkill_full(args):
    for a in args:
        if a == "--":
            break
        if a == "--full" or a.startswith("--full=") or (re.fullmatch(r"-[0-9A-Za-z]+", a) and "f" in a):
            return True
    return False


def _prog(cmd):
    i = _head(cmd.words)
    if i >= len(cmd.words):
        return None, []
    return cmd.words[i].rsplit("/", 1)[-1], cmd.words[i + 1:]


def _check(text, depth):
    cmds = _parse(text)
    pgrep_f_upstream = False
    for cmd in cmds:
        if not cmd.piped:
            pgrep_f_upstream = False
        for sub in cmd.subs:                   # $(…) and backticks run first
            inner = violation(sub, depth + 1)
            if inner:
                return inner
        prog, args = _prog(cmd)
        if prog in ("killall", "killall5"):
            return "killall"
        if prog == "pkill" and _pkill_full(args):
            return "pkill -f"
        if prog == "kill":
            if pgrep_f_upstream or any(_feeds_pgrep_f(s) for s in cmd.subs):
                return "pgrep -f | kill"
        if prog == "pgrep" and _pkill_full(args):
            pgrep_f_upstream = True
        if prog in _SHELLS:
            opts = [a for a in args if a.startswith("-") and not a.startswith("--")]
            if any("c" in a for a in opts):
                rest = [a for a in args if not a.startswith("-")]
                if rest and depth < 4:
                    inner = violation(rest[0], depth + 1)
                    if inner:
                        return inner
        watch = any(w.rsplit("/", 1)[-1] == "watch" for w in cmd.words[:_head(cmd.words)])
        if watch and prog and " " in prog and depth < 4:      # watch 'pkill -f x' runs it with sh -c
            inner = violation(" ".join(cmd.words[_head(cmd.words):]), depth + 1)
            if inner:
                return inner
        for body, quoted in cmd.heredocs:
            if prog in _SHELLS and depth < 4:              # the body is the shell's script
                inner = violation(body, depth + 1)
                if inner:
                    return inner
            elif not quoted:                                 # data, but $(…) in it runs
                for m in _expansions(body):
                    inner = violation(m, depth + 1)
                    if inner:
                        return inner
    return None


def _feeds_pgrep_f(text):
    try:
        return any(_prog(c)[0] == "pgrep" and _pkill_full(_prog(c)[1]) for c in _parse(text))
    except _Unparsable:
        return bool(re.search(r"\bpgrep\b[^|;&]*\s-\w*f", text))


def _expansions(body):
    """The command texts of ``$(…)`` and backticks in an unquoted here-document."""
    out, i = [], 0
    while i < len(body):
        if body.startswith("$(", i) and not body.startswith("$((", i):
            try:
                j = _read_paren(body, i + 2)
            except _Unparsable:
                out.append(body[i + 2:])
                break
            out.append(body[i + 2:j])
            i = j
        elif body[i] == "`":
            j = body.find("`", i + 1)
            out.append(body[i + 1:] if j < 0 else body[i + 1:j])
            if j < 0:
                break
            i = j
        i += 1
    return out


def _scan(text):
    """The conservative scan for a line that does not parse: a kill word
    anywhere, quotes and positions ignored."""
    for seg in re.split(r"[;&|()\n`]|\$\(", text.replace("'", " ").replace('"', " ")):
        words = seg.split()
        for k, w in enumerate(words):
            w = w.rsplit("/", 1)[-1]
            if w in ("killall", "killall5"):
                return "killall"
            if w == "pkill" and _pkill_full(words[k + 1:]):
                return "pkill -f"
    if re.search(r"\bpgrep\b[^|;&\n]*\s-\w*f", text) and re.search(r"\bkill\b", text):
        return "pgrep -f | kill"
    return None


def violation(command, depth=0):
    """``"killall"`` / ``"pkill -f"`` / ``"pgrep -f | kill"`` when a command of
    the line is one, else None."""
    if len(command) > MAX_LEN or depth > MAX_DEPTH:
        return _scan(command)
    try:
        return _check(command, depth)
    except _Unparsable:
        return _scan(command)
    except RecursionError:
        return _scan(command)


def main(argv=None):
    """Exit status for Claude Code: 2 = blocked, 0 = allowed, also on any
    internal error (fails open, with a note on stderr)."""
    try:
        return _main(argv)
    except Exception as exc:   # noqa: BLE001 -- a hook bug must not block every Bash call
        print(f"deny_unscoped_kill: internal error, the call is allowed: {exc!r}", file=sys.stderr)
        return 0


def _main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 epilog="Reads the hook's JSON from stdin; exit 2 = blocked.")
    ap.parse_known_args(argv)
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
