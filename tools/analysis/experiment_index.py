"""Generate the experiment index (docs/experiments/README.md) from the entries.

Every entry ``docs/experiments/YYYY-MM-DD-<slug>.md`` carries a three-line
"Bottom line" block right under its title::

    > **Bottom line** — *Short title* · kind `experiment` · verdict `rejected`
    > **Q:** the question, one sentence
    > **A:** what was found, with the key number and the decision it led to

The index table between the ``<!-- index:begin -->`` / ``<!-- index:end -->``
markers of README.md is built from those blocks, newest first, one row per
entry.  The block is the only place the summary of an entry is written; the
index is never edited by hand.

    poetry run python tools/analysis/experiment_index.py build   # rewrite the table
    poetry run python tools/analysis/experiment_index.py check   # exit 1 if stale / over budget

``check`` is also run by tests/test_tracking_docs.py.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "docs" / "experiments"
README = LOG / "README.md"
BEGIN, END = "<!-- index:begin -->", "<!-- index:end -->"

KINDS = ("experiment", "diagnostic", "sim-port", "validation", "scope", "infra")
VERDICTS = ("confirmed", "rejected", "inconclusive", "mixed", "measured", "ported",
            "decided", "prepared", "superseded", "in-progress")
TITLE_MAX, QUESTION_MAX, ANSWER_MAX = 70, 160, 220

HEAD = re.compile(r"^> \*\*Bottom line\*\* — \*(.+?)\* · kind `([\w-]+)` · verdict `([\w-]+)`\s*$")
ENTRY = re.compile(r"^\d{4}-\d{2}-\d{2}-.+\.md$")


def entries(log: Path = LOG) -> list[Path]:
    return sorted((p for p in log.glob("*.md") if ENTRY.match(p.name)), reverse=True)


def bottom_line(text: str) -> tuple[dict | None, str | None]:
    """(fields, error) of an entry's block: the three lines after the title."""
    lines = text.splitlines()
    for n, line in enumerate(lines[:12]):
        m = HEAD.match(line)
        if not m:
            continue
        q = lines[n + 1] if n + 1 < len(lines) else ""
        a = lines[n + 2] if n + 2 < len(lines) else ""
        if not q.startswith("> **Q:** ") or not a.startswith("> **A:** "):
            return None, "the Bottom line head is not followed by '> **Q:** ' and '> **A:** ' lines"
        f = dict(title=m.group(1), kind=m.group(2), verdict=m.group(3),
                 question=q[len("> **Q:** "):].strip(), answer=a[len("> **A:** "):].strip())
        for key, cap in (("title", TITLE_MAX), ("question", QUESTION_MAX), ("answer", ANSWER_MAX)):
            if len(f[key]) > cap:
                return None, f"{key} is {len(f[key])} characters (cap {cap}): the detail belongs in the entry"
            if "|" in f[key]:
                return None, f"{key} contains '|'"
        if f["kind"] not in KINDS:
            return None, f"kind `{f['kind']}` not one of {', '.join(KINDS)}"
        if f["verdict"] not in VERDICTS:
            return None, f"verdict `{f['verdict']}` not one of {', '.join(VERDICTS)}"
        return f, None
    return None, "no Bottom line block in the first 12 lines (see TEMPLATE.md)"


def table(log: Path = LOG) -> tuple[str, list[str]]:
    rows, errors = ["| Date | Entry | Kind | Verdict | Bottom line |", "|---|---|---|---|---|"], []
    for p in entries(log):
        f, err = bottom_line(p.read_text())
        if err:
            errors.append(f"{p.name}: {err}")
            continue
        rows.append(f"| {p.name[:10]} | [{f['title']}]({p.name}) | {f['kind']} | {f['verdict']} | {f['answer']} |")
    return "\n".join(rows), errors


def render(readme_text: str, tab: str) -> str:
    if BEGIN not in readme_text or END not in readme_text:
        raise SystemExit(f"{README}: index markers {BEGIN} / {END} not found")
    head, rest = readme_text.split(BEGIN, 1)
    _, tail = rest.split(END, 1)
    return f"{head}{BEGIN}\n{tab}\n{END}{tail}"


def check(log: Path = LOG) -> list[str]:
    tab, errors = table(log)
    readme = log / "README.md"
    if not errors and render(readme.read_text(), tab) != readme.read_text():
        errors.append("README.md index is stale: run `poetry run python tools/analysis/experiment_index.py build`")
    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=("build", "check"))
    args = ap.parse_args()
    if args.command == "check":
        errors = check()
        print("\n".join(errors) if errors else "index up to date")
        return 1 if errors else 0
    tab, errors = table()
    if errors:
        print("\n".join(errors))
        return 1
    README.write_text(render(README.read_text(), tab))
    print(f"{README.relative_to(ROOT)}: {len(tab.splitlines()) - 2} entries")
    return 0


if __name__ == "__main__":
    sys.exit(main())
