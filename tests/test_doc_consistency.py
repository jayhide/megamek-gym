"""Doc consistency: what the reference docs name exists in the tree.

The ``CLAUDE.md`` files and ``docs/*.md`` (not the experiment log
``docs/experiments/``, a dated record, nor the architecture-trim assessment,
which names what it removed) are read as instructions.  Checked here:

* every repo path they name (``tools/``, ``tests/``, ``configs/``,
  ``megamek_gym/``, ``docs/`` and root scripts ``*.py``) exists;
* every ``--flag`` written after one of the repo's own scripts, in a command
  line of a code block or in one inline code span (``eval.py --seed N``), is an
  option of that script's argparse (the script's file and the sibling modules
  it imports);
* the base feature count they state is ``observation.OBS_SIZE``.

A name that is meant not to exist (a removed tool mentioned as removed, an
example file name, a planned file, the megamek repo's files) is listed below
with its reason.  No JVM, ~1 s.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

from tests.repo_files import repo_py_files

ROOT = Path(__file__).resolve().parent.parent

DOCS = [ROOT / "CLAUDE.md", ROOT / "megamek_gym" / "sim" / "CLAUDE.md",
        ROOT / "tests" / "README.md", ROOT / "tools" / "README.md"] + [
    p for p in sorted((ROOT / "docs").glob("*.md"))
    if p.name not in ("architecture-trim-assessment.md",   # names what the trim removed
                      "rl-python-side.md",                 # original task spec (megamek_env.py, train.py ...)
                      "self-play-plan.md",                 # plan: files to create (selfplay_env.py ...)
                      "hybrid-compute-plan.md",            # plan, not implemented (local_worker.py)
                      "TODO.md")                           # to-do list: names files still to be written
]

#: Paths named as examples, never meant to exist.
EXAMPLE_PATHS = {
    "configs/a.yaml", "configs/b.yaml", "configs/queue_x.yaml", "configs/queue_next.yaml",
    "configs/one_run.yaml", "configs/lr_high.yaml", "configs/lr_low.yaml",
    "configs/ent_sweep.yaml", "configs/my_experiment.yaml",
    "configs/feature_on_s1.yaml", "configs/feature_off_s1.yaml",
}

#: Paths outside this repo's tracked tree.
EXTERNAL_PATHS = {
    "smoke_test_agent.py": "megamek repo, client/bot/rl/ (Java-side table)",
    "verbose_smoke_test.py": "megamek repo, client/bot/rl/ (Java-side table)",
    "docs/private/box.md": "gitignored private notes (docs/remote-compute.md)",
    "docs/private": "gitignored private notes (docs/remote-compute.md)",
}

#: Removed files and flags: allowed only on a line that says they were removed.
REMOVED = {"train_bc.py", "megamek_gym/bc.py", "oracle_replay.py", "--save-obs",
           "--sim-leg-end", "--sim-order", "--sim-fire"}
_REMOVED_WORDS = re.compile(r"\bremoved\b|\bare gone\b|~~")

_PATH = re.compile(r"(?<![\w./-])((?:tools|tests|configs|megamek_gym|docs)/[\w./*{}<>-]+|[A-Za-z_]\w*\.py)\b")
_TOKEN = re.compile(r"(?<![\w-])(--[A-Za-z][\w-]*)|([\w./-]+\.py)\b")


def _scripts(root: Path = ROOT) -> dict[str, Path]:
    """Root ``*.py`` and ``tools/**/*.py`` of the repo's own files (git's tracked
    files: no scratch script, no worktree under ``.claude/worktrees/``)."""
    out = {}
    for p in repo_py_files(root):
        rel = p.relative_to(root)
        if len(rel.parts) == 1 or rel.parts[0] == "tools":
            out[rel.as_posix()] = p
    return out


SCRIPTS = _scripts()
_BY_NAME: dict[str, list[str]] = {}
for _rel, _p in SCRIPTS.items():
    _BY_NAME.setdefault(_p.name, []).append(_rel)


def _repo_file_names(root: Path = ROOT) -> set[str]:
    return {p.name for p in repo_py_files(root)}


def missing_paths(text: str) -> list[tuple[int, str]]:
    names = _repo_file_names()
    out = []
    for n, line in enumerate(text.splitlines(), 1):
        for m in _PATH.finditer(line):
            p = m.group(1).rstrip(".")
            if any(c in p for c in "*{}<>"):
                continue
            exists = (ROOT / p).exists() if "/" in p else p in names
            if exists or p in EXAMPLE_PATHS or p in EXTERNAL_PATHS:
                continue
            if p in REMOVED and _REMOVED_WORDS.search(line):
                continue
            out.append((n, p))
    return out


_FLAGS: dict[str, set[str]] = {}


def script_flags(rel: str) -> set[str]:
    """Option strings of a script's ``add_argument`` calls, in its file and in
    the sibling modules it imports (``outcome_parity.py gate`` is parity_gate's)."""
    if rel not in _FLAGS:
        path = SCRIPTS[rel]
        files = [path]
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                for mod in mods:
                    sib = path.parent / (mod.rsplit(".", 1)[-1] + ".py")
                    if sib.exists() and sib != path:
                        files.append(sib)
        flags = set()
        for f in files:
            for node in ast.walk(ast.parse(f.read_text())):
                if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument":
                    flags.update(a.value for a in node.args
                                 if isinstance(a, ast.Constant) and isinstance(a.value, str)
                                 and a.value.startswith("-"))
        _FLAGS[rel] = flags
    return _FLAGS[rel]


def _segments(text: str):
    """(line, text) of command lines in code blocks (split at |, ;, &&; the
    comment after `` #`` left out) and of inline code spans."""
    in_block = False
    for n, line in enumerate(text.splitlines(), 1):
        if line.strip().startswith("```"):
            in_block = not in_block
            continue
        if in_block and re.search(r"\bpython3?\s", line):
            for part in re.split(r"\||;|&&", line.split(" #")[0]):
                yield n, line, part
        for m in re.finditer(r"`([^`]+)`", line):
            yield n, line, m.group(1)


def unknown_flags(text: str) -> list[tuple[int, str, str]]:
    out = []
    for n, line, seg in _segments(text):
        script = None
        for m in _TOKEN.finditer(seg):
            if m.group(2):
                s = m.group(2).removeprefix("./")
                if s in SCRIPTS:
                    script = s
                elif "/" not in s and len(_BY_NAME.get(s, [])) == 1:
                    script = _BY_NAME[s][0]
                else:
                    script = None
            elif script is not None:
                flag = m.group(1)
                if flag == "--help" or flag in script_flags(script):
                    continue
                if flag in REMOVED and _REMOVED_WORDS.search(line):
                    continue
                out.append((n, script, flag))
    return out


def test_docs_name_existing_paths():
    found = [f"{d.relative_to(ROOT)}:{n}: {p}" for d in DOCS for n, p in missing_paths(d.read_text())]
    assert not found, "named in the docs, not in the tree:\n" + "\n".join(found)


def test_docs_name_existing_flags():
    found = [f"{d.relative_to(ROOT)}:{n}: {s} {f}" for d in DOCS for n, s, f in unknown_flags(d.read_text())]
    assert not found, "flags named in the docs that the script does not take:\n" + "\n".join(found)


def test_docs_base_feature_count():
    """``OBS_SIZE = N`` and "N base features" in the docs are ``observation.OBS_SIZE``
    (the docs said 121 for months after it became 187)."""
    from megamek_gym.observation import OBS_SIZE
    pat = re.compile(r"OBS_SIZE = (\d+)|(?<![\"\d])(\d+) base features")   # a quoted "N base features" is a quotation
    found = [f"{d.relative_to(ROOT)}:{n}: {m.group(0)}"
             for d in DOCS for n, line in enumerate(d.read_text().splitlines(), 1)
             for m in pat.finditer(line) if int(m.group(1) or m.group(2)) != OBS_SIZE]
    assert not found, f"OBS_SIZE is {OBS_SIZE}:\n" + "\n".join(found)


def test_doc_list_and_allow_lists_are_current():
    assert len(DOCS) >= 10
    for p in EXAMPLE_PATHS:
        assert not (ROOT / p).exists(), f"{p} exists: no longer an example name"
    names = _repo_file_names()
    for p in REMOVED:
        if not p.startswith("--"):
            assert Path(p).name not in names, f"{p} exists again"


# --- the scan itself ------------------------------------------------------

def test_scan_catches_a_missing_path_and_flag():
    text = ("Run `poetry run python eval.py --checkpoint x --no-such-flag`.\n"
            "```bash\npoetry run python tools/analysis/survey_table.py --bogus\n```\n"
            "See tools/analysis/no_such_tool.py and configs/no_such.yaml.\n"
            "`eval.py --seed 3` and `train_ppo.py --config c.yaml`.\n"
            "train_bc.py is still here.\n"
            "`search_oracle.py --save-obs` was removed.\n")
    assert missing_paths(text) == [(5, "tools/analysis/no_such_tool.py"), (5, "configs/no_such.yaml"),
                                   (7, "train_bc.py")]
    assert unknown_flags(text) == [(1, "eval.py", "--no-such-flag"),
                                   (3, "tools/analysis/survey_table.py", "--bogus")]


def test_flags_attach_to_the_last_script_of_a_segment():
    text = "`box_status.py --brief`; `experiments.py status --brief`\n"
    assert unknown_flags(text) == [(1, "experiments.py", "--brief")]


def test_scan_reads_tracked_files_only(tmp_path):
    """A scratch script in the root and a worktree under ``.claude/worktrees/``
    holding the removed ``train_bc.py`` are not the repo's files."""
    from tests.repo_files import planted_tree
    root = planted_tree(tmp_path)
    assert set(_scripts(root)) == {"eval.py", "tools/analysis/probe.py"}
    assert _repo_file_names(root) == {"eval.py", "probe.py"}


def test_scan_without_git_skips_worktrees(tmp_path):
    from tests.repo_files import planted_tree
    root = planted_tree(tmp_path, git=False)
    assert set(_scripts(root)) == {"eval.py", "stray.py", "tools/analysis/probe.py"}   # no index to tell
    assert "train_bc.py" not in _repo_file_names(root)
