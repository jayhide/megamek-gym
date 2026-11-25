"""After a unit loses a leg (and both legs) in Java: how long does the game last, how does it end."""
import json, sys, glob, statistics as st
from collections import Counter
# trace row: [r, hpA, hpB, heatA, heatB, proneA, proneB, shutA, shutB, ax, ay, bx, by, ammoA, ammoB, cripA, cripB, legsA, legsB, pilotA, pilotB, range]
def dist(ax, ay, bx, by):
    def cube(x, y):
        z = y - (x - (x & 1)) // 2
        return x, z, -x - z
    a, b = cube(ax, ay), cube(bx, by)
    return max(abs(a[i] - b[i]) for i in range(3))
def analyse(path, cap=40):
    recs = [json.loads(l) for l in open(path)]
    out = {}
    for side, hp_i, leg_i, prone_i in (("rl", 1, 17, 5), ("opp", 2, 18, 6)):
        for nlegs in (1, 2):
            rows = []
            for g in recs:
                tr = g["trace"]
                k = next((i for i, row in enumerate(tr) if row[leg_i] >= nlegs), None)
                if k is None or k >= len(tr) - 1:
                    continue
                r0 = tr[k][0]
                last = tr[-1]
                after = tr[k:]
                rounds_after = g["rounds"] - r0 + 1 if r0 <= g["rounds"] else 0
                lost_after = after[0][hp_i] - last[hp_i]
                # rounds (after the loss) in which the victim took damage
                hit_rounds = sum(1 for a, b in zip(after, after[1:]) if b[hp_i] < a[hp_i])
                dists = [dist(row[9], row[10], row[11], row[12]) for row in after[:-1] if row[9] >= 0 and row[11] >= 0]
                victim_cause = g["end"][side]
                other = "opp" if side == "rl" else "rl"
                rows.append(dict(r0=r0, rounds_after=rounds_after, hit_rounds=hit_rounds, n_after=len(after) - 1,
                                 lost_after=lost_after, cause=victim_cause, other_cause=g["end"][other],
                                 outcome=g["outcome"], trunc=g["truncated"],
                                 prone_share=(sum(row[prone_i] for row in after[:-1]) / max(len(after) - 1, 1)),
                                 dist_mean=(sum(dists) / len(dists)) if dists else None,
                                 legs_final=last[leg_i]))
            out[(side, nlegs)] = rows
    return len(recs), out
def q(xs, p):
    xs = sorted(xs); return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else None
for path in sys.argv[1:]:
    n, out = analyse(path)
    print(f"\n{path.split('/')[-1]}  ({n} games)")
    for (side, nlegs), rows in out.items():
        if not rows:
            print(f"  {side} lost >= {nlegs} leg(s): 0 games"); continue
        ra = [r["rounds_after"] for r in rows]
        victim_out = sum(r["cause"] != "alive" for r in rows)
        other_out = sum(r["other_cause"] != "alive" and r["cause"] == "alive" for r in rows)
        capped = sum(r["trunc"] for r in rows)
        hit_share = sum(r["hit_rounds"] for r in rows) / max(sum(r["n_after"] for r in rows), 1)
        dm = [r["dist_mean"] for r in rows if r["dist_mean"] is not None]
        print(f"  {side} lost >= {nlegs} leg(s): {len(rows)} games ({100*len(rows)/n:.0f} %) | rounds after: median {q(ra,.5)} p75 {q(ra,.75)} p90 {q(ra,.9)} max {max(ra)} | "
              f"victim out {100*victim_out/len(rows):.0f} % | victim wins (other out) {100*other_out/len(rows):.0f} % | cap {100*capped/len(rows):.0f} % | "
              f"victim damaged in {100*hit_share:.0f} % of rounds after | prone {100*st.mean(r['prone_share'] for r in rows):.0f} % | dist {st.mean(dm) if dm else float('nan'):.1f} | "
              f"causes {dict(Counter(r['cause'] for r in rows))}")
