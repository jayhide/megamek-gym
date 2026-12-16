"""``princess_path_states.py`` as the sprint fixture was collected on the
merged Java (docs/experiments/2026-12-16-recollect-p2-hazard-sprint.md): on a
leased workstation port block (the tool's own default is a fixed port), with
Java's combat posture per decision (``[rl-rank-posture]``,
``princess_hazard_states.parse_hazard_lines``) kept in the collected rows
and, with ``--compact``, in the fixture records
(tests/data/princess_sprint_states.json.gz, tests/test_princess_sprint.py).
Takes ``princess_path_states.py``'s arguments, e.g.::

    princess_sprint_states.py --megamek-dir=../megamek --tacops-sprint \
        --board "Map Set 6/16x17 Woodland" --rl-start 8 1 --opp-start 8 16 \
        --seed0 0 --games 3 --max-rounds 8 --policy park:8,1 --cell c1_wood_park \
        --units "Hunchback HBK-4G" ... --lanes 4 --out RAW/c1_wood_park.json.gz
    princess_sprint_states.py --compact RAW/*.json.gz --no-heatmap \
        --out tests/data/princess_sprint_states.json.gz

(the entry lists the 17 cells)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.validation import princess_hazard_states as hs
from tools.validation import princess_path_states as ps

_parse, _attach, _compact = ps.parse_log, ps.attach_states, ps.compact


def parse_log(log):
    decisions = _parse(log)
    post = hs.parse_hazard_lines(log)
    assert len(post) == len(decisions), (len(post), len(decisions), log)
    for d, h in zip(decisions, post):
        d["_posture"] = h["posture"] if h else None
    return decisions


def attach_states(tr, decisions):
    rows, missed = _attach(tr, decisions)
    seen, by = {}, {}
    for d in decisions:
        k = seen.get(d["round"], 0)
        seen[d["round"]] = k + 1
        by[(d["round"], k)] = d["_posture"]
    for r in rows:
        r["posture"] = by[(r["round"], r["k"])]
    return rows, missed


def compact(rows, *a, **kw):
    out = _compact(rows, *a, **kw)
    by = {(r.get("cell"), r["unit"], r["seed"], r["round"], r["k"]): r.get("posture") for r in rows}
    for rec in out:
        rec["posture"] = by[(rec.get("cell"), rec["unit"], rec["seed"], rec["round"], rec["k"])]
    return out


def main(argv: list[str]) -> int:
    """``princess_path_states.main`` (its argparse parser reads *argv*) with
    the posture-keeping hooks and, for a collection, a leased port block."""
    ps.parse_log, ps.attach_states, ps.compact = parse_log, attach_states, compact
    if not {"--compact", "--port", "-h", "--help"} & set(argv):
        from megamek_gym import workstation
        port = workstation.lease_port_blocks()
        assert port, "no port block leased"
        argv = argv + ["--port", str(port)]
    return ps.main(argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
