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

ITEM = re.compile(r"^- \*\*([TD]-\d{3,4})\*\* ")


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
               if l.startswith(("- ", "* ", "|")) and not re.match(rf"^- \*\*{prefix}-\d{{3,4}}\*\* ", l)]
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
            for i in re.findall(r"(?<![\w-])([TD]-\d{3,4})(?![\w-])", line):
                if "TODO.md" not in line and "DIRECTIONS.md" not in line and not re.search(r"T-\d{3} to T-\d{3}", line):
                    continue          # only citations that name the list (unit / file names can look alike)
                if i not in known:
                    missing.append(f"{f.relative_to(ROOT)}:{n}: {i}")
    assert not missing, "cited ids not in docs/TODO.md / DIRECTIONS.md:\n" + "\n".join(missing)


# --- experiment log: generated index, bounded summary (pass 2, 2026-12-14) ---

SUMMARY = ROOT / "docs" / "experiments" / "SUMMARY.md"
SUMMARY_LINES_MAX, SUMMARY_BYTES_MAX, SUMMARY_LINE_MAX = 300, 30_000, 500


def _index_tool():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "experiment_index", ROOT / "tools" / "analysis" / "experiment_index.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_every_entry_has_a_bottom_line_and_the_index_is_generated():
    """Each entry's three-line Bottom line block is within its caps and README.md's
    table is exactly what the generator writes from them (never edited by hand)."""
    errors = _index_tool().check()
    assert not errors, "\n".join(errors)


def test_index_tool_rejects_a_long_or_missing_bottom_line(tmp_path):
    tool = _index_tool()
    good = ("# T\n\n> **Bottom line** — *Short* · kind `experiment` · verdict `rejected`\n"
            "> **Q:** Why?\n> **A:** Because.\n\nbody\n")
    assert tool.bottom_line(good) == (dict(title="Short", kind="experiment", verdict="rejected",
                                           question="Why?", answer="Because."), None)
    assert tool.bottom_line("# T\n\nbody\n")[1].startswith("no Bottom line")
    assert "cap 220" in tool.bottom_line(good.replace("Because.", "x" * 221))[1]
    assert "kind" in tool.bottom_line(good.replace("`experiment`", "`essay`"))[1]
    assert "verdict" in tool.bottom_line(good.replace("`rejected`", "`fine`"))[1]
    (tmp_path / "2026-01-02-a.md").write_text(good)
    (tmp_path / "2026-01-03-b.md").write_text(good.replace("Short", "Later"))
    (tmp_path / "README.md").write_text(f"x\n{tool.BEGIN}\nold\n{tool.END}\ny\n")
    assert tool.check(tmp_path) and "stale" in tool.check(tmp_path)[0]
    tab, errors = tool.table(tmp_path)
    assert not errors and tab.splitlines()[2].startswith("| 2026-01-03 | [Later](2026-01-03-b.md)")   # newest first
    (tmp_path / "README.md").write_text(tool.render((tmp_path / "README.md").read_text(), tab))
    assert tool.check(tmp_path) == []


def test_summary_is_bounded():
    text = SUMMARY.read_text()
    lines = text.splitlines()
    assert len(lines) <= SUMMARY_LINES_MAX, f"SUMMARY.md has {len(lines)} lines (cap {SUMMARY_LINES_MAX}): edit claims, do not append"
    assert len(text.encode()) <= SUMMARY_BYTES_MAX, f"SUMMARY.md is {len(text.encode())} bytes (cap {SUMMARY_BYTES_MAX})"
    long = [n for n, l in enumerate(lines, 1) if len(l) > SUMMARY_LINE_MAX]
    assert not long, f"SUMMARY.md lines over {SUMMARY_LINE_MAX} characters: {long}"
    missing = [t for t in re.findall(r"\]\(([^)#\s]+\.md)", text) if not (SUMMARY.parent / t).exists()]
    assert not missing, f"SUMMARY.md links to missing files: {missing}"


# --- status documents state the present (pass 3, 2026-12-14) ---

CLAUDE_BYTES_MAX = 48_000
SIM_STATUS = ROOT / "docs" / "sim-status.md"
NOTES_MAX, VALIDATION_MAX = 350, 220


def test_root_claude_md_is_lean():
    """CLAUDE.md is loaded into every session; per-file listings live in
    tests/README.md and tools/README.md, history in the experiment entries."""
    n = len((ROOT / "CLAUDE.md").read_bytes())
    assert n <= CLAUDE_BYTES_MAX, f"CLAUDE.md is {n} bytes (cap {CLAUDE_BYTES_MAX}): move detail to the topic doc"
    for readme in ("tests/README.md", "tools/README.md"):
        assert (ROOT / readme).exists(), readme


def test_sim_status_cells_are_short_and_undated():
    """sim-status.md is a status matrix: short present-tense notes, test names in
    Validation, no dated history (that is in the port's experiment entry)."""
    bad = []
    for n, line in enumerate(SIM_STATUS.read_text().splitlines(), 1):
        if not line.startswith("|") or set(line) <= set("|-: "):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split(" | ")]
        if len(cells) != 4 or cells[0] in ("Feature", "Status"):
            continue
        if len(cells[3]) > NOTES_MAX:
            bad.append(f"line {n}: Notes {len(cells[3])} characters (cap {NOTES_MAX}): {cells[0][:40]}")
        if len(cells[2]) > VALIDATION_MAX:
            bad.append(f"line {n}: Validation {len(cells[2])} characters (cap {VALIDATION_MAX}): {cells[0][:40]}")
        if re.search(r"20\d\d-\d\d-\d\d", re.sub(r"\(experiments/[^)]*\)", "", line)):
            bad.append(f"line {n}: a date in the row (history belongs in the entry): {cells[0][:40]}")
    assert not bad, "docs/sim-status.md:\n" + "\n".join(bad)


# --- residue owners and the tools listing (P4 review, 2026-12-16) ---

def _ported_labels() -> set[str]:
    """Ported causes kept as labels of test_princess_rank_terms' separability
    table (its ``PORTED`` keys): finished items whose lines are deleted."""
    import ast
    tree = ast.parse((ROOT / "tests" / "test_princess_rank_terms.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "PORTED" for t in node.targets):
            return {k.value for k in node.value.keys}
    raise AssertionError("test_princess_rank_terms.PORTED not found")


def test_residue_owners_are_on_the_list():
    """Every ``"T-nnn"`` a test names as a string of its own (an owner in a
    known-residue table: ``KNOWN``, ``PIN``, ``CHOICE_KNOWN``, ...) has a line
    in docs/TODO.md, but for the ported causes labelled in the rank-term
    separability table."""
    import ast
    known = {i for i, _, _ in items(TODO)} | _ported_labels()
    missing = []
    for f in sorted((ROOT / "tests").rglob("*.py")):
        for node in ast.walk(ast.parse(f.read_text())):
            if (isinstance(node, ast.Constant) and isinstance(node.value, str)
                    and re.fullmatch(r"T-\d{3,4}", node.value) and node.value not in known):
                missing.append(f"{f.relative_to(ROOT)}:{node.lineno}: {node.value}")
    assert not missing, "residue owners not in docs/TODO.md:\n" + "\n".join(missing)


def test_every_tool_script_is_listed():
    """tools/README.md has a line for every script under tools/ (CLAUDE.md
    "Project Structure": a new script gets its line there)."""
    listed = (ROOT / "tools" / "README.md").read_text()
    missing = [str(p.relative_to(ROOT)) for p in sorted((ROOT / "tools").rglob("*.py"))
               if "__pycache__" not in p.parts and p.name != "__init__.py"
               and f"`{p.relative_to(ROOT)}`" not in listed]
    assert not missing, "scripts without a line in tools/README.md:\n" + "\n".join(missing)
