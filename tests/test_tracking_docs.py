"""The work-tracking files stay lean (CLAUDE.md "Work tracking").

`docs/TODO.md` (engineering, T-nnn), `docs/experiments/DIRECTIONS.md`
(experiment directions, D-nnn) and `docs/STATE.md` replaced the 525 KB
`docs/experiments/BACKLOG.md` on 2026-12-14.  These checks hold the shape that
keeps them from growing back into it: one short line per item, unique IDs,
capped "do next" tiers, a state note that is overwritten, a frozen archive, and
IDs cited elsewhere that still exist.  A budget is raised only with a reason in
the commit, not to make a long line pass.
"""
import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TODO = ROOT / "docs" / "TODO.md"
DIRECTIONS = ROOT / "docs" / "experiments" / "DIRECTIONS.md"
STATE = ROOT / "docs" / "STATE.md"
ARCHIVE = ROOT / "docs" / "experiments" / "BACKLOG-archive.md"

TODO_LINE_MAX = 500          # characters per T- item
DIRECTION_LINE_MAX = 600     # characters per D- item
TIER_MAX = 10                # items under "## Now" / "## Ready"
STATE_LINES_MAX = 50
ARCHIVE_SHA256 = "41f3717f80f362f8bf41db2f041df3d5d0bf3448fc794da1f708a47a53f6d6dc"

ITEM = re.compile(r"^- \*\*([TD]-\d{3})\*\* ")


def items(path):
    """(id, section, line) of every item line; section = the last '## ' heading."""
    out, section = [], None
    for line in path.read_text().splitlines():
        if line.startswith("## "):
            section = line[3:].strip()
        m = ITEM.match(line)
        if m:
            out.append((m.group(1), section, line))
    return out


def test_backlog_file_is_gone():
    assert not (ROOT / "docs" / "experiments" / "BACKLOG.md").exists(), \
        "BACKLOG.md was retired: add a line to docs/TODO.md or docs/experiments/DIRECTIONS.md"


def test_every_list_line_is_an_item():
    for path, prefix in ((TODO, "T"), (DIRECTIONS, "D")):
        bad = [l for l in path.read_text().splitlines()
               if l.startswith(("- ", "* ", "|")) and not re.match(rf"^- \*\*{prefix}-\d{{3}}\*\* ", l)]
        assert not bad, f"{path.name}: list / table lines that are not '- **{prefix}-nnn** ...' items:\n" + "\n".join(bad)


def test_ids_unique():
    for path in (TODO, DIRECTIONS):
        ids = [i for i, _, _ in items(path)]
        dup = sorted({i for i in ids if ids.count(i) > 1})
        assert not dup, f"{path.name}: duplicate ids {dup}"
        assert ids, path


def test_item_lines_within_budget():
    for path, cap in ((TODO, TODO_LINE_MAX), (DIRECTIONS, DIRECTION_LINE_MAX)):
        long = [f"{i} ({len(l)})" for i, _, l in items(path) if len(l) > cap]
        assert not long, (f"{path.name}: items over {cap} characters (move the detail to the linked entry): "
                          + ", ".join(long))


def test_next_up_tiers_are_capped():
    for path, tier in ((TODO, "Now"), (DIRECTIONS, "Ready")):
        n = sum(1 for _, s, _ in items(path) if s == tier)
        assert n <= TIER_MAX, f"{path.name}: {n} items under '## {tier}' (cap {TIER_MAX}): demote or finish some"


def test_state_note_is_short():
    n = len(STATE.read_text().splitlines())
    assert n <= STATE_LINES_MAX, f"docs/STATE.md has {n} lines (cap {STATE_LINES_MAX}): overwrite, do not append"


def test_archive_is_frozen_and_links_resolve():
    text = ARCHIVE.read_bytes()
    assert hashlib.sha256(text).hexdigest() == ARCHIVE_SHA256, "BACKLOG-archive.md is frozen: never edit or add to it"
    anchors = set(re.findall(r'<a id="(b-\d+)"></a>', text.decode()))
    for path in (TODO, DIRECTIONS):
        used = set(re.findall(r"BACKLOG-archive\.md#(b-\d+)", path.read_text()))
        assert used <= anchors, f"{path.name}: archive anchors that do not exist: {sorted(used - anchors)}"


def test_cited_ids_exist():
    """A `T-nnn` / `D-nnn` cited in code, tests or docs is still on its list: the
    commit that finishes an item (and deletes its line) also updates what cites it."""
    known = {i for p in (TODO, DIRECTIONS) for i, _, _ in items(p)}
    files = [ROOT / "CLAUDE.md", STATE, ROOT / "docs" / "sim-status.md", ROOT / "megamek_gym" / "sim" / "CLAUDE.md"]
    for sub, pat in (("tests", "*.py"), ("tools", "*.py"), ("megamek_gym", "*.py"), ("configs", "*.yaml")):
        files += sorted((ROOT / sub).rglob(pat))
    missing = []
    for f in files:
        if f.name == Path(__file__).name:
            continue
        for n, line in enumerate(f.read_text(errors="replace").splitlines(), 1):
            for i in re.findall(r"(?<![\w-])([TD]-\d{3})(?![\w-])", line):
                if "TODO.md" not in line and "DIRECTIONS.md" not in line and not re.search(r"T-\d{3} to T-\d{3}", line):
                    continue          # only citations that name the list (unit / file names can look alike)
                if i not in known:
                    missing.append(f"{f.relative_to(ROOT)}:{n}: {i}")
    assert not missing, "cited ids not in docs/TODO.md / DIRECTIONS.md:\n" + "\n".join(missing)
