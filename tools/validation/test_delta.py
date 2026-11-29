"""Test delta between two git refs: what a branch did to the tests.

A read-only report for a reviewer (validation-gap audit, plan item 1b,
``docs/experiments/2026-11-28-validation-gap-audit.md``). It reads both trees
with ``git show <ref>:<path>`` (nothing is checked out), parses every
``tests/**/*.py`` with ``ast`` and reports, grouped by file:

- test IDs (``file::Class::function``) removed, added and renamed-looking
  (a removed and an added test with the same body or the same name elsewhere,
  or a close body in the same file);
- tests shadowed on the head: a test function or test class defined twice in
  one scope, so the earlier definition is never collected (the ``4b836e3``
  defect, see ``tests/test_suite_integrity.py``);
- for every function present in both trees (tests and their helpers): the
  ``assert`` statements removed, added and changed, each change tagged when a
  comparison operator changed (``==`` -> ``>=``), a numeric literal changed, a
  ``%`` appeared, a division's denominator changed, or ``and`` / ``if`` clauses
  were added (a narrowed condition); ``range(...)`` literals changed (seed
  ranges); a body that changed with its asserts unchanged;
- for added tests: how many of their asserts are floors (``>=`` / ``>`` with
  a literal, rather than an exact pin);
- module- and class-level UPPER_CASE constants changed, added or removed
  (``KNOWN_*``, ``*_GAP``, seed sets: the pins).

Plain text, exit 0 always: it is a report, not a gate.

Usage
-----
    poetry run python tools/validation/test_delta.py <base-ref> [<head-ref>]   # head defaults to HEAD
    poetry run python tools/validation/test_delta.py master skid-rule --repo /path/to/checkout
"""

from __future__ import annotations

import argparse
import ast
import difflib
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass, field

TESTS_ROOT = "tests"
MAX_BODY_LINES = 8   # changed statement lines shown for a body whose asserts did not change

# ---------------------------------------------------------------------------
# git access (read-only)


def _git(repo: str, *args: str) -> str | None:
    r = subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True)
    if r.returncode != 0:
        return None
    return r.stdout


def list_py_files(repo: str, ref: str, root: str = TESTS_ROOT) -> list[str]:
    out = _git(repo, "ls-tree", "-r", "--name-only", ref, "--", root)
    if out is None:
        raise SystemExit(f"test_delta: cannot list {root}/ at {ref!r}")
    return sorted(p for p in out.splitlines() if p.endswith(".py"))


def read_file(repo: str, ref: str, path: str) -> str | None:
    return _git(repo, "show", f"{ref}:{path}")


# ---------------------------------------------------------------------------
# AST scan


def is_test_func(name: str) -> bool:
    return name.startswith("test")


def is_test_class(name: str) -> bool:
    return name.startswith("Test")


def duplicate_defs(tree: ast.Module) -> list[tuple[str, str, int, int]]:
    """Test functions / test classes defined twice in one scope.

    Scopes are the module body and every class body (recursively); only the
    direct statements of a scope count, as pytest collects them. Returns
    ``(scope, name, earlier_lineno, later_lineno)``: the later definition
    replaces the earlier one in the namespace, so the earlier is never run.
    """
    found: list[tuple[str, str, int, int]] = []

    def scan(body: list[ast.stmt], scope: str) -> None:
        seen: dict[str, int] = {}
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if not is_test_func(node.name):
                    continue
            elif isinstance(node, ast.ClassDef):
                scan(node.body, f"{scope}::{node.name}" if scope else node.name)
                if not is_test_class(node.name):
                    continue
            else:
                continue
            if node.name in seen:
                found.append((scope or "<module>", node.name, seen[node.name], node.lineno))
            seen[node.name] = node.lineno

    scan(tree.body, "")
    return found


def duplicate_defs_in_source(src: str, filename: str = "<src>") -> list[tuple[str, str, int, int]]:
    return duplicate_defs(ast.parse(src, filename=filename))


@dataclass
class FuncInfo:
    qualname: str           # Class::func or func
    is_test: bool
    lineno: int
    body: str               # unparsed body without docstring
    asserts: list[str]      # unparsed assert tests, in order
    assert_nodes: list[ast.expr]
    ranges: list[str]       # range(...) calls with literal args


@dataclass
class ModuleInfo:
    funcs: dict[str, FuncInfo] = field(default_factory=dict)
    consts: dict[str, str] = field(default_factory=dict)
    dups: list[tuple[str, str, int, int]] = field(default_factory=list)
    error: str | None = None


def _strip_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
            and isinstance(body[0].value.value, str):
        return body[1:]
    return body


def _literal_args(call: ast.Call) -> bool:
    def lit(n: ast.AST) -> bool:
        if isinstance(n, ast.Constant):
            return True
        if isinstance(n, ast.UnaryOp):
            return lit(n.operand)
        if isinstance(n, ast.BinOp):
            return lit(n.left) and lit(n.right)
        return False
    return bool(call.args) and all(lit(a) for a in call.args)


def _func_info(node: ast.FunctionDef | ast.AsyncFunctionDef, qualname: str, in_test_class: bool) -> FuncInfo:
    body = _strip_docstring(node.body)
    asserts: list[str] = []
    nodes: list[ast.expr] = []
    ranges: list[str] = []
    for stmt in body:
        for sub in ast.walk(stmt):
            if isinstance(sub, ast.Assert):
                asserts.append(ast.unparse(sub.test))
                nodes.append(sub.test)
            elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) \
                    and sub.func.id == "range" and _literal_args(sub):
                ranges.append(ast.unparse(sub))
    is_test = is_test_func(node.name) and (in_test_class or "::" not in qualname)
    return FuncInfo(qualname, is_test, node.lineno,
                    "\n".join(ast.unparse(s) for s in body), asserts, nodes, ranges)


def _is_const_name(name: str) -> bool:
    return name.isupper()


def parse_module(src: str, filename: str = "<src>") -> ModuleInfo:
    info = ModuleInfo()
    try:
        tree = ast.parse(src, filename=filename)
    except SyntaxError as e:
        info.error = f"syntax error: {e}"
        return info
    info.dups = duplicate_defs(tree)

    def walk(body: list[ast.stmt], prefix: str, in_test_class: bool) -> None:
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                q = f"{prefix}::{node.name}" if prefix else node.name
                info.funcs[q] = _func_info(node, q, in_test_class)   # the last definition wins
            elif isinstance(node, ast.ClassDef):
                q = f"{prefix}::{node.name}" if prefix else node.name
                walk(node.body, q, is_test_class(node.name))
            elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for t in targets:
                    if isinstance(t, ast.Name) and _is_const_name(t.id):
                        key = f"{prefix}.{t.id}" if prefix else t.id
                        info.consts[key] = ast.unparse(node.value)

    walk(tree.body, "", False)
    return info


def is_test_module(path: str) -> bool:
    base = path.rsplit("/", 1)[-1]
    return base.startswith("test_") or base.endswith("_test.py")


# ---------------------------------------------------------------------------
# assert comparison

_OPS = {ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">",
        ast.GtE: ">=", ast.Is: "is", ast.IsNot: "is not", ast.In: "in", ast.NotIn: "not in"}


def _ops(e: ast.AST) -> list[str]:
    cmps = sorted((n for n in ast.walk(e) if isinstance(n, ast.Compare)),
                  key=lambda n: (getattr(n, "lineno", 0), getattr(n, "col_offset", 0)))
    return [_OPS.get(type(op), type(op).__name__) for n in cmps for op in n.ops]


def _numbers(e: ast.AST) -> list[str]:
    """Numeric literals in source order (``ast.walk`` is breadth-first)."""
    nums = [n for n in ast.walk(e)
            if isinstance(n, ast.Constant) and isinstance(n.value, (int, float, complex))
            and not isinstance(n.value, bool)]
    nums.sort(key=lambda n: (getattr(n, "lineno", 0), getattr(n, "col_offset", 0)))
    return [repr(n.value) for n in nums]


def _mods(e: ast.AST) -> int:
    return sum(1 for n in ast.walk(e) if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mod)
               and not (isinstance(n.left, ast.Constant) and isinstance(n.left.value, str)))  # not "%s" % x


def _denominators(e: ast.AST) -> list[str]:
    return [ast.unparse(n.right) for n in ast.walk(e)
            if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Div, ast.FloorDiv))]


def _clauses(e: ast.AST) -> int:
    k = 0
    for n in ast.walk(e):
        if isinstance(n, ast.BoolOp) and isinstance(n.op, ast.And):
            k += len(n.values) - 1
        elif isinstance(n, ast.comprehension):
            k += len(n.ifs)
    return k


def is_floor(e: ast.AST) -> bool:
    """``x >= c`` / ``x > c`` (or ``c <= x`` / ``c < x``) with a numeric literal c."""
    for n in ast.walk(e):
        if isinstance(n, ast.Compare) and len(n.ops) == 1:
            op, left, right = n.ops[0], n.left, n.comparators[0]
            if isinstance(op, (ast.GtE, ast.Gt)) and _is_num(right):
                return True
            if isinstance(op, (ast.LtE, ast.Lt)) and _is_num(left):
                return True
    return False


def _is_num(n: ast.AST) -> bool:
    if isinstance(n, ast.UnaryOp):
        n = n.operand
    return isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) \
        and not isinstance(n.value, bool)


def assert_flags(old: ast.expr, new: ast.expr) -> list[str]:
    flags = []
    o, n = _ops(old), _ops(new)
    if o != n:
        flags.append(f"comparison {' '.join(o) or '-'} -> {' '.join(n) or '-'}")
        if "==" in o and any(x in n for x in (">=", "<=", ">", "<")) and n.count("==") < o.count("=="):
            flags.append("LOOSENED: exact -> bound")
    if not is_floor(old) and is_floor(new):
        flags.append("now a floor")
    on, nn = _numbers(old), _numbers(new)
    if on != nn:
        flags.append(f"numbers [{', '.join(on)}] -> [{', '.join(nn)}]")
    if _mods(new) > _mods(old):
        flags.append("`%` added")
    od, nd = _denominators(old), _denominators(new)
    if od != nd:
        flags.append(f"denominator {', '.join(od) or '-'} -> {', '.join(nd) or '-'}")
    oc, nc = _clauses(old), _clauses(new)
    if nc > oc:
        flags.append(f"condition narrowed (+{nc - oc} and / if clause{'s' if nc - oc > 1 else ''})")
    elif nc < oc:
        flags.append(f"{oc - nc} and / if clause{'s' if oc - nc > 1 else ''} dropped")
    return flags


def _multiset_diff(a: list[str], b: list[str]) -> list[str]:
    c = Counter(b)
    out = []
    for x in a:
        if c[x]:
            c[x] -= 1
        else:
            out.append(x)
    return out


def pair_changes(removed: list[str], added: list[str], threshold: float = 0.5
                 ) -> tuple[list[tuple[str, str]], list[str], list[str]]:
    """Pair removed with added lines by similarity (greedy, best first)."""
    cands = []
    for i, r in enumerate(removed):
        for j, a in enumerate(added):
            ratio = difflib.SequenceMatcher(None, r, a).ratio()
            if r in a or a in r:      # a clause added to / dropped from the same assert
                ratio = max(ratio, 0.99)
            if ratio >= threshold:
                cands.append((ratio, i, j))
    cands.sort(reverse=True)
    used_r, used_a, pairs = set(), set(), []
    for _, i, j in cands:
        if i in used_r or j in used_a:
            continue
        used_r.add(i)
        used_a.add(j)
        pairs.append((i, j))
    pairs.sort()
    return ([(removed[i], added[j]) for i, j in pairs],
            [r for i, r in enumerate(removed) if i not in used_r],
            [a for j, a in enumerate(added) if j not in used_a])


def _first_node(f: FuncInfo, text: str) -> ast.expr:
    return f.assert_nodes[f.asserts.index(text)]


def compare_function(old: FuncInfo, new: FuncInfo) -> list[str]:
    if old.body == new.body:
        return []
    lines: list[str] = []
    removed = _multiset_diff(old.asserts, new.asserts)
    added = _multiset_diff(new.asserts, old.asserts)
    pairs, gone, fresh = pair_changes(removed, added)
    for r, a in pairs:
        flags = assert_flags(_first_node(old, r), _first_node(new, a))
        lines.append(f"  ~ assert {_short(r)}")
        lines.append(f"    -> {_short(a)}" + (f"   [{'; '.join(flags)}]" if flags else ""))
    for r in gone:
        lines.append(f"  - assert {_short(r)}   [REMOVED]")
    for a in fresh:
        tag = "   [floor]" if is_floor(_first_node(new, a)) else ""
        lines.append(f"  + assert {_short(a)}{tag}")
    rr, ra = _multiset_diff(old.ranges, new.ranges), _multiset_diff(new.ranges, old.ranges)
    rp, rg, rf = pair_changes(rr, ra, threshold=0.0)
    for r, a in rp:
        lines.append(f"  ~ {r} -> {a}   [literal range changed]")
    for r in rg:
        lines.append(f"  - {r}   [literal range removed]")
    for a in rf:
        lines.append(f"  + {a}   [literal range added]")
    if not lines:
        ol, nl = old.body.splitlines(), new.body.splitlines()
        sm = difflib.SequenceMatcher(None, ol, nl)
        dm = sum(i2 - i1 for t, i1, i2, _, _ in sm.get_opcodes() if t in ("replace", "delete"))
        dp = sum(j2 - j1 for t, _, _, j1, j2 in sm.get_opcodes() if t in ("replace", "insert"))
        lines.append(f"  body changed (-{dm} / +{dp} statement lines), asserts unchanged:")
        shown = 0
        for t, i1, i2, j1, j2 in sm.get_opcodes():
            if t == "equal":
                continue
            for ln in ol[i1:i2]:
                if shown < MAX_BODY_LINES:
                    lines.append(f"    - {_short(ln.strip())}")
                shown += 1
            for ln in nl[j1:j2]:
                if shown < MAX_BODY_LINES:
                    lines.append(f"    + {_short(ln.strip())}")
                shown += 1
        if shown > MAX_BODY_LINES:
            lines.append(f"    ... {shown - MAX_BODY_LINES} more")
    if len(new.asserts) != len(old.asserts):
        lines.append(f"  asserts {len(old.asserts)} -> {len(new.asserts)}")
    return lines


def _weak_asserts(f: FuncInfo) -> list[str]:
    """The asserts of a new test / helper that are floors or take a ``%``."""
    out = []
    for text, node in zip(f.asserts, f.assert_nodes):
        tags = (["floor"] if is_floor(node) else []) + (["`%`"] if _mods(node) else [])
        if tags:
            out.append(f"      {'/'.join(tags)}: assert {_short(text)}")
    return out


def _short(s: str, n: int = 160) -> str:
    s = " ".join(s.split())
    return s if len(s) <= n else s[: n - 3] + "..."


# ---------------------------------------------------------------------------
# report


def _body_ratio(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def match_renames(removed: list[tuple[str, FuncInfo]], added: list[tuple[str, FuncInfo]]
                  ) -> list[tuple[str, str, str]]:
    """(removed_id, added_id, why) for renamed-looking pairs."""
    out, used_a = [], set()
    for rid, rf in removed:
        best = None
        for j, (aid, af) in enumerate(added):
            if j in used_a:
                continue
            if rf.body == af.body and rf.body:
                best = (j, "same body")
                break
            rname, aname = rid.rsplit("::", 1)[-1], aid.rsplit("::", 1)[-1]
            rfile, afile = rid.split("::", 1)[0], aid.split("::", 1)[0]
            if rname == aname and rid != aid:
                cand = (j, "same name, moved")
            elif rfile == afile and len(rf.body) < 20000 and len(af.body) < 20000 \
                    and _body_ratio(rf.body, af.body) >= 0.85:
                cand = (j, "similar body")
            else:
                continue
            if best is None:
                best = cand
        if best is not None:
            used_a.add(best[0])
            out.append((rid, added[best[0]][0], best[1]))
    return out


def build_report(repo: str, base: str, head: str) -> str:
    base_files = set(list_py_files(repo, base))
    head_files = set(list_py_files(repo, head))
    mods: dict[str, tuple[ModuleInfo | None, ModuleInfo | None]] = {}
    for path in sorted(base_files | head_files):
        bs = read_file(repo, base, path) if path in base_files else None
        hs = read_file(repo, head, path) if path in head_files else None
        if bs == hs:
            continue
        mods[path] = (parse_module(bs, path) if bs is not None else None,
                      parse_module(hs, path) if hs is not None else None)

    def tests_of(path: str, m: ModuleInfo | None) -> dict[str, FuncInfo]:
        if m is None or not is_test_module(path):
            return {}
        return {f"{path}::{q}": f for q, f in m.funcs.items() if f.is_test}

    all_removed, all_added = [], []
    for path, (b, h) in mods.items():
        bt, ht = tests_of(path, b), tests_of(path, h)
        all_removed += [(i, bt[i]) for i in bt if i not in ht]
        all_added += [(i, ht[i]) for i in ht if i not in bt]
    renames = match_renames(all_removed, all_added)
    renamed_from = {r: (a, why) for r, a, why in renames}
    renamed_to = {a for _, a, _ in renames}

    out: list[str] = [f"test delta {base} -> {head}  ({len(mods)} test file(s) changed under {TESTS_ROOT}/)"]
    totals = Counter()
    # head-wide shadow scan, also on files the branch did not touch
    for path in sorted(head_files):
        if path in mods:
            continue
        src = read_file(repo, head, path)
        try:
            dups = duplicate_defs_in_source(src or "", path)
        except SyntaxError:
            continue
        if dups:
            mods[path] = (None, None)  # placeholder so it is printed
    for path in sorted(mods):
        b, h = mods[path]
        sec: list[str] = []
        if b is None and h is None:
            src = read_file(repo, head, path) or ""
            for scope, name, l1, l2 in duplicate_defs_in_source(src, path):
                sec.append(f"  !! SHADOWED (unchanged file) {scope}::{name}: line {l1} replaced by line {l2}")
                totals["shadowed"] += 1
            out += ["", f"== {path}", *sec]
            continue
        if h is None:
            sec.append("  file REMOVED")
        elif b is None:
            sec.append("  file added")
            helpers = [f for f in h.funcs.values() if not f.is_test and f.asserts]
            if helpers:
                k = sum(len(f.asserts) for f in helpers)
                fl = sum(is_floor(n) for f in helpers for n in f.assert_nodes)
                sec.append(f"  helpers with asserts: {', '.join(f.qualname for f in helpers)}"
                           f"  ({k} asserts" + (f", {fl} floor{'s' if fl > 1 else ''})" if fl else ")"))
                totals["new_floors"] += fl
                for f in helpers:
                    sec += _weak_asserts(f)
        for m in (b, h):
            if m is not None and m.error:
                sec.append(f"  ({'base' if m is b else 'head'}: {m.error})")
        if h is not None:
            base_dups = {(s, n) for s, n, _, _ in (b.dups if b else [])}
            for scope, name, l1, l2 in h.dups:
                new = "" if (scope, name) in base_dups else " NEW"
                sec.append(f"  !! SHADOWED{new} {scope}::{name}: line {l1} replaced by line {l2}"
                           " (the earlier one is never collected)")
                totals["shadowed"] += 1
        bt, ht = tests_of(path, b), tests_of(path, h)
        for tid in sorted(bt):
            if tid in ht:
                continue
            if tid in renamed_from:
                a, why = renamed_from[tid]
                sec.append(f"  ~ test renamed-looking: {tid.split('::', 1)[1]} -> {a} ({why})")
                totals["renamed"] += 1
            else:
                sec.append(f"  - test REMOVED: {tid.split('::', 1)[1]}  ({len(bt[tid].asserts)} asserts)")
                totals["removed"] += 1
        for tid in sorted(ht):
            if tid in bt:
                continue
            f = ht[tid]
            floors = sum(1 for n in f.assert_nodes if is_floor(n))
            tag = "renamed-looking target" if tid in renamed_to else "added"
            sec.append(f"  + test {tag}: {tid.split('::', 1)[1]}  ({len(f.asserts)} asserts"
                       + (f", {floors} floor{'s' if floors > 1 else ''}" if floors else "") + ")")
            totals["added"] += tid not in renamed_to
            totals["new_floors"] += floors
            sec += _weak_asserts(f)
        if b is not None and h is not None:
            for q in sorted(set(b.funcs) & set(h.funcs)):
                lines = compare_function(b.funcs[q], h.funcs[q])
                if lines:
                    kind = "test" if h.funcs[q].is_test else "helper"
                    sec.append(f"  * {kind} {q} (line {h.funcs[q].lineno})")
                    sec += ["  " + ln for ln in lines]
                    totals["changed_funcs"] += 1
                    totals["flagged"] += sum("   [" in ln for ln in lines)
        bc = b.consts if b else {}
        hc = h.consts if h else {}
        for k in sorted(set(bc) | set(hc)):
            if bc.get(k) == hc.get(k):
                continue
            if k not in hc:
                sec.append(f"  - pin {k} REMOVED (was {_short(bc[k], 120)})")
            elif k not in bc:
                if b is not None:
                    sec.append(f"  + pin {k} = {_short(hc[k], 120)}")
            else:
                sec.append(f"  ~ pin {k}: {_short(bc[k], 120)}")
                sec.append(f"      -> {_short(hc[k], 120)}")
            totals["pins"] += 1
        if sec:
            out += ["", f"== {path}", *sec]
    out += ["", "summary: " + ", ".join(f"{k} {totals[k]}" for k in
                                         ("removed", "added", "renamed", "shadowed", "changed_funcs",
                                          "flagged", "new_floors", "pins"))]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("base")
    ap.add_argument("head", nargs="?", default="HEAD")
    ap.add_argument("--repo", default=".", help="git checkout to read (default: cwd)")
    ap.add_argument("--exact", action="store_true",
                    help="compare <base> itself, not its merge base with <head> (default: as git diff base...head)")
    args = ap.parse_args(argv)
    base = args.base
    if not args.exact:
        mb = _git(args.repo, "merge-base", args.base, args.head)
        if mb and mb.strip() != (_git(args.repo, "rev-parse", args.base) or "").strip():
            base = mb.strip()[:10]
            print(f"(base = merge-base of {args.base} and {args.head}: {base}; --exact to compare {args.base} itself)")
    try:
        print(build_report(args.repo, base, args.head))
    except SystemExit as e:  # unknown ref: still a report, still exit 0
        print(e, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
