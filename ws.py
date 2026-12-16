"""Workstation jobs: ``ws.py run -- <command>`` / ``ws.py status`` / ``ws.py stop <label>``.

Runs a command under a memory cap after waiting for room in the machine's
budget, shows every job with its memory, JVMs and ports, and stops the jobs of
one label and nothing else (instead of ``pkill``). The code is
``megamek_gym/workstation.py``, loaded here by path so that this command
starts without importing the package (gymnasium, torch).
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path


def load():
    path = Path(__file__).resolve().parent / "megamek_gym" / "workstation.py"
    spec = importlib.util.spec_from_file_location("megamek_gym_workstation", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_parser():
    ap = argparse.ArgumentParser(
        prog="ws.py", description="Workstation jobs: run a command under a memory cap, see what "
                                  "runs, stop your own (docs/workstation-resource-plan.md).")
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="run a command as a job: waits for room in the budget, then runs "
                                   "it in its own memory-capped scope")
    r.add_argument("--mem", default=None, help="memory cap, e.g. 6G (default: by --kind, 4G)")
    r.add_argument("--label", default=None, help="owner of the job, a task id (default: $MEGAMEK_WS_LABEL)")
    r.add_argument("--kind", default="job", help="what it is, for status (default: job)")
    r.add_argument("--wait", type=float, default=None,
                   help="seconds to wait for admission before giving up with exit 75 "
                        "(default: $MEGAMEK_WS_ADMIT_WAIT or 600)")
    r.add_argument("cmd", nargs=argparse.REMAINDER, help="-- command and its arguments")
    s = sub.add_parser("status", help="jobs, memory against the budget, JVM slots, port blocks, "
                                      "heavy processes outside any job")
    s.add_argument("--json", action="store_true")
    k = sub.add_parser("stop", help="stop the jobs with this label (or one unit): only those")
    k.add_argument("target", help="a label or a unit name from status")
    k.add_argument("--kill", action="store_true", help="SIGKILL at once instead of systemd's stop")
    return ap


def main(argv=None):
    ws = load()
    args = build_parser().parse_args(argv)
    if args.command == "run":
        cmd = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
        if not cmd:
            print("ws.py run: no command given", file=sys.stderr)
            return 2
        return ws.run_job(cmd, cap=ws.parse_size(args.mem) if args.mem else None,
                          label=args.label, kind=args.kind, wait=args.wait)
    if args.command == "status":
        st = ws.status()
        print(json.dumps(st, indent=1) if args.json else ws.format_status(st))
        return 0
    units = ws.stop(args.target, kill=args.kill)
    print("\n".join(f"stopped {u}" for u in units) or f"no live job with label or unit {args.target!r}")
    return 0 if units else 1


if __name__ == "__main__":
    sys.exit(main())
