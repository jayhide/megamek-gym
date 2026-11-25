# Every sim unit template against Java; leg / head heat sinks; stand-up heat

Date: 2026-11-25 · Status: in-progress
Git: megamek-gym `e1be5e9`, megamek `2d7238c7be` (at start)

## Hypothesis

Two targeted Java comparisons on 2026-11-24 each found an outcome-changing sim rule error
([preta double heat sinks](2026-11-24-preta-double-heat-sinks.md),
[empty-bin cross-validation](2026-11-24-empty-bin-crossval.md)); both noted that
`validate_unit_template` runs on the Trebuchet only. Question: does every sim unit template agree
with Java on everything the bridge reports for a pristine unit, and are the three gaps named in the
BACKLOG row real (Trebuchet leg heat sinks, the UrbanMech's head heat sink, 1 heat per stand-up
attempt)?

Written before any Java unit dict was collected for the five non-Trebuchet units.

Predictions:

1. **Existing comparison (BV, walk / run / jump MP, per-location armor / internal, weapon count,
   damage, ranges) on all six units: 0–1 mismatches.** These are the fields people look at, and
   five of the six units have trained to plausible win rates.
2. **Fields the validator does not compare today but the bridge reports (tonnage, weapon heat,
   ammo bins and shots, critical-slot tables, heat sinks per location, pilot skills): at least one
   mismatch beyond the named gaps.** The two errors found yesterday were both of this class.
3. **The three named gaps are real**: Java cools a Trebuchet standing in depth-1 water by 4 more
   than the sim; the UrbanMech's head has a heat-sink critical slot the sim lacks; Java adds 1 heat
   per stand-up attempt.
4. **Effect on recorded results: small** (≤ 2 win points on any replayed checkpoint) for the named
   gaps: depth-1 water is rare on the training boards, a head slot changes one crit roll in
   hundreds, and standing up is rare for a unit that is still fighting.

Decision rule:

- Every mismatch is confirmed against a Java trace (the unit dict or a scripted game), then the sim
  changes to match Java; assertions exact. The validator is extended to every unit and to every
  pristine-unit field the bridge reports, so the next wrong template fails a test.
- Each rule change is sized by replaying existing checkpoints of the affected unit: 200 greedy
  games, same seeds, clean worktrees at the commit before and after. A cell moves by more than its
  binomial noise (about ±7 points at n = 200, 95 %) → the recorded cell is flagged superseded;
  otherwise the record stands.
- Anything found and not fixed is listed with the units it affects.

## Setup

- Workstation only; JVM tests on `--port 17000`.
- No training.

## Runs

## Results

## Conclusion

## Next steps
