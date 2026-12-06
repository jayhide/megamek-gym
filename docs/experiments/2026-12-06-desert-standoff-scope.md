# Desert standoff: what makes a trained policy go and fight (scope + prepared box experiment)

Date: 2026-12-06 · Status: **design committed** (scoping readings below run after this commit; box experiment prepared
in a later commit of this entry, not dispatched)
Git: megamek-gym: this design committed before any quoted measurement; quoted games from a clean worktree at `255e9d2`
(sim = last commit under `megamek_gym/`: `9c85b3c`, games identical to the checkpoints' sim `39f3d84` by the game-hash
gate of the [budget 6M](2026-12-04-budget-6m.md) close-out, carried over), compiled pathfinder built for it, main
checkout's venv interpreter, ≤ 4 processes, one torch thread each. megamek: not used (no JVM). No training on the
workstation; no change to sim / trainer / agent / reward code, defaults, recipe or BASELINES.

## Question

User, 2026-12-06: "we need to figure out a real solution. Just because a scripted engagement fails doesn't mean all
approaches would fail. But we can't have the model sit in a corner and do nothing, that's not a success."

On Desert Mountain 2 the slow units' policies (UrbanMech, Hunchback; Preta partly) end ~20–35 % of greedy games as
round-cap draws with no line of sight: Princess parks in the bowl at (4,3) / (4,7) behind the ridge, Java's Princess
does the same ([parking](2026-12-04-desert-princess-parking.md)), and the policy stands north of the ridge. Scripted
go-round arms from the policy's own standoff states lose more than they win
([engage value](2026-12-04-desert-engage-value.md): Δ(W − L) −9.9 / −12.8), which bounds *scripted* engagement only.
Standing in a corner until the cap is from now on a **failure of the policy**. The question is what makes a trained
policy go and fight well from those states, and how to measure "solved" so that trading parked draws for losses or
walking into her guns does not pass.

## Scoping readings (cheap, workstation, record-only or eval-only)

- **R1. Success measure on current checkpoints.** From `loss_anatomy.py run --arm base` records (env seeds 1–1,000,
  greedy, cap 40; the [pred follow-ups](2026-12-05-pred-reply-followups.md) protocol): per checkpoint W, L, W − L,
  and the *standoff share* s = cap draws with line of sight in ≤ 20 % of the last 10 rounds (`loss_anatomy.cap_class`
  P + E; opponent-agnostic: it reads line of sight and the round cap, not Princess's state), and the never-in-sight
  share. Existing records: the six Desert `sb1202` cells (`runs/analysis/loss_anatomy_1204/rec/`), the UrbanMech
  Desert reply-informed checkpoints (pred follow-ups scratch records). New here: Hunchback Desert `b6m` × 2 and Locust
  Desert `b6m` × 3 (6M steps).
- **R2. Standoff-state probe** (scratch script, `engage_value.Driver`'s standoff definition: enemy in one hex for 3
  decisions and no line of sight): UrbanMech and Hunchback Desert `sb1202`, both seeds, 200 greedy games each (env
  seeds 1–200). Per decision: the critic's V(s), the realised discounted return-to-go G at the checkpoint's γ 0.9, the
  destination distribution's mass on the current hex, on street-closer hexes, and on hexes with line of sight to the
  enemy's current hex (a one-move "peek"), entropy. Read on standoff decisions vs the rest.
- **R3. Training curves** (event files, no games): training draw share of the UrbanMech / Hunchback / Preta Desert
  `sb1202` runs and the Hunchback `b6m` runs in 20 windows — does the sampling policy ever leave the plateau.

### Predictions (before any quoted reading)

1. R1: `b6m` Hunchback s within 5 points of `sb1202` (27 %) on at least one seed (the budget entry's 9402 kept its
   draws); Locust `b6m` s ≤ 5 % on all three (its draws are 1.6–3.9 %). 70 %.
2. R2: at standoff decisions V(s) ≈ G ≈ 0 (|mean| ≤ 0.1: nothing is paid out of sight, the draw's −0.5 is discounted
   away), the policy's mass on peek hexes < 10 % per decision, so under sampling a two- or three-turn approach from the
   stand is rare (< 1 % per decision). 60 %.
3. R3: UrbanMech / Hunchback training draws plateau and stay ≥ 20 % to the end; no window shows an exit like Locust's.
   65 %.
