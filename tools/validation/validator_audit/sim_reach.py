"""Static (T-933): which validator functions reach megamek_gym.sim code (names imported from
megamek_gym, followed through same-module helpers and tests.sim_validation imports).

    python tools/validation/validator_audit/sim_reach.py <repo root>
"""
import argparse
import ast
import glob
import os

_ap = argparse.ArgumentParser(description=__doc__)
_ap.add_argument("root", help="repo root to scan")
root = _ap.parse_args().root
mods = {}
for p in glob.glob(os.path.join(root, "tests/sim_validation/*.py")):
    name = "tests.sim_validation." + os.path.basename(p)[:-3]
    tree = ast.parse(open(p).read())
    mods[name] = tree
def imported(tree_or_fn):
    sim, local = set(), {}
    for n in ast.walk(tree_or_fn):
        if isinstance(n, ast.ImportFrom) and n.module:
            for a in n.names:
                nm = a.asname or a.name
                if n.module.startswith("megamek_gym"):
                    sim.add(nm)
                elif n.module.startswith("tests.sim_validation"):
                    local[nm] = n.module
        if isinstance(n, ast.Import):
            for a in n.names:
                if a.name.startswith("megamek_gym"):
                    sim.add((a.asname or a.name).split(".")[0])
    return sim, local
fns = {}
modsim = {}
for m, tree in mods.items():
    sim, local = imported(tree)
    # only module-level imports
    msim, mloc = set(), {}
    for n in tree.body:
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            s, l = imported(n); msim |= s; mloc.update(l)
    modsim[m] = (msim, mloc)
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef,)):
            fns[(m, n.name)] = n
seen = {}
def reaches(m, fname, stack=()):
    key = (m, fname)
    if key in seen: return seen[key]
    if key in stack or key not in fns: return False
    fn = fns[key]
    msim, mloc = modsim[m]
    lsim, lloc = imported(fn)
    names = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)} | \
            {n.value.id for n in ast.walk(fn) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)}
    r = bool(names & (msim | lsim))
    if not r:
        for nm in names:
            if (m, nm) in fns and reaches(m, nm, stack + (key,)): r = True; break
            tgt = lloc.get(nm) or mloc.get(nm)
            if tgt and (tgt, nm) in fns and reaches(tgt, nm, stack + (key,)): r = True; break
    seen[key] = r
    return r
for (m, f) in sorted(fns):
    if f.startswith(("validate_", "compare_", "check_game")):
        print(("SIM  " if reaches(m, f) else "NOSIM"), m.split(".")[-1], f)
