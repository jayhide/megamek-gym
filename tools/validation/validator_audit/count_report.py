"""Aggregate count_plugin counts (T-933): per function of tests/sim_validation + tests/test_val_*,
the hits of its entry, its loops, its continue / return / skip lines and its
comparison lines, and the executable lines never reached.

    python tools/validation/validator_audit/count_report.py <root> <out_dir>... [--per-test FUNC_SUBSTR] [--zero]
"""
from __future__ import annotations

import argparse
import ast
import glob
import json
import os
from collections import Counter, defaultdict


def load(out_dirs):
    tot = Counter()
    per_test = defaultdict(Counter)
    outcomes = {}
    for d in out_dirs:
        for p in glob.glob(os.path.join(d, "*.json")):
            data = json.load(open(p))
            for t, rows in data.items():
                if t == "__outcome__":
                    for nid, oc, _ in rows:
                        outcomes[nid] = oc
                    continue
                for f, ln, n in rows:
                    tot[(f, ln)] += n
                    per_test[t][(f, ln)] += n
    return tot, per_test, outcomes


def exec_lines(code):
    out = set()
    stack = [code]
    while stack:
        c = stack.pop()
        for _, _, ln in c.co_lines():
            if ln is not None:
                out.add(ln)
        stack.extend(k for k in c.co_consts if hasattr(k, "co_lines"))
    return out


CMP_WORDS = ("errors.append", "mismatches.append", "mismatch", "failures.append", "diffs.append",
             "problems.append", "bad.append")


def body_line(node):
    b = node.body
    if len(b) > 1 and isinstance(b[0], ast.Expr) and isinstance(getattr(b[0], "value", None), ast.Constant) \
            and isinstance(b[0].value.value, str):
        return b[1].lineno
    return b[0].lineno


class Fn:
    def __init__(self, path, node, src_lines):
        self.path = path
        self.name = node.name
        self.start = node.lineno
        self.end = node.end_lineno
        self.node = node
        self.src = src_lines
        self.skips = []      # (line, kind)
        self.loops = []      # (line, first body line)
        self.cmps = []       # lines of If tests whose body appends an error / asserts
        for n in ast.walk(node):
            if isinstance(n, ast.Continue):
                self.skips.append((n.lineno, "continue"))
            elif isinstance(n, ast.Return) and n is not None:
                self.skips.append((n.lineno, "return"))
            elif isinstance(n, (ast.For, ast.While)):
                self.loops.append((n.lineno, n.body[0].lineno))
            elif isinstance(n, ast.Assert):
                self.cmps.append(n.lineno)
            elif isinstance(n, ast.If):
                body_src = " ".join(src_lines[b.lineno - 1] for b in n.body)
                if any(w in body_src for w in CMP_WORDS) or "pytest.fail" in body_src:
                    self.cmps.append(n.lineno)
            elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) \
                    and n.func.attr in ("skip", "xfail") and getattr(n.func.value, "id", "") == "pytest":
                self.skips.append((n.lineno, "pytest.skip"))


def functions(path):
    src = open(path).read()
    lines = src.splitlines()
    tree = ast.parse(src)
    out = []
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.append(Fn(path, n, lines))
    return out, lines, exec_lines(compile(src, path, "exec"))


def main(root, dirs):
    tot, per_test, outcomes = load(dirs)
    files = sorted(glob.glob(os.path.join(root, "tests/sim_validation/*.py"))
                   + glob.glob(os.path.join(root, "tests/test_val_*.py")))
    for path in files:
        fns, lines, ex = functions(path)
        print(f"\n######## {os.path.relpath(path, root)}")
        for fn in sorted(fns, key=lambda f: f.start):
            # hits of the def line body: first executable line after def
            body_first = body_line(fn.node)
            if fn.name.startswith("__"):
                continue
            hdr = f"{fn.name} L{fn.start}: calls~{tot[(path, body_first)]}"
            parts = []
            for lo, b in fn.loops:
                parts.append(f"loop L{lo} body={tot[(path, b)]}")
            for ln, kind in sorted(set(fn.skips)):
                parts.append(f"{kind} L{ln}={tot[(path, ln)]}")
            for ln in sorted(set(fn.cmps)):
                parts.append(f"cmp L{ln}={tot[(path, ln)]}")
            zero = [ln for ln in range(fn.start + 1, fn.end + 1)
                    if ln in ex and tot[(path, ln)] == 0]
            if tot[(path, body_first)] == 0:
                print(f"  NEVER CALLED {fn.name} L{fn.start}-{fn.end}")
                continue
            print("  " + hdr)
            if parts:
                print("     " + "; ".join(parts))
            if zero:
                print(f"     zero-hit lines: {compress(zero)}")


def compress(lns):
    out = []
    s = p = lns[0]
    for x in lns[1:]:
        if x == p + 1:
            p = x
            continue
        out.append(f"{s}" if s == p else f"{s}-{p}")
        s = p = x
    out.append(f"{s}" if s == p else f"{s}-{p}")
    return ",".join(out)




def per_test(root, dirs, fname):
    """Per test: calls, loops, skips, cmps of every function named *fname*."""
    tot, pt, outcomes = load(dirs)
    files = sorted(glob.glob(os.path.join(root, "tests/sim_validation/*.py"))
                   + glob.glob(os.path.join(root, "tests/test_val_*.py"))
                   + glob.glob(os.path.join(root, "tests/test_*.py")))
    for path in files:
        try:
            fns, lines, ex = functions(path)
        except SyntaxError:
            continue
        for fn in fns:
            if fn.name != fname:
                continue
            print(f"== {os.path.relpath(path, root)}:{fn.name} L{fn.start}")
            b = body_line(fn.node)
            keys = [("call", b)] + [(f"loop{lo}", bl) for lo, bl in fn.loops] \
                + [(f"{k}{ln}", ln) for ln, k in sorted(set(fn.skips))] \
                + [(f"cmp{ln}", ln) for ln in sorted(set(fn.cmps))]
            print("   " + " ".join(k for k, _ in keys))
            for t, c in sorted(pt.items()):
                if c[(path, b)] == 0:
                    continue
                print(f"   {t.split('::', 1)[-1][:70]:70s} [{outcomes.get(t, '?')}] "
                      + " ".join(str(c[(path, ln)]) for _, ln in keys))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="repo root the counts were taken in")
    ap.add_argument("out_dirs", nargs="+", help="count_plugin.py output directories")
    ap.add_argument("--fn", help="per-test counts of this one function")
    a = ap.parse_args()
    if a.fn:
        per_test(a.root, a.out_dirs, a.fn)
    else:
        main(a.root, a.out_dirs)
