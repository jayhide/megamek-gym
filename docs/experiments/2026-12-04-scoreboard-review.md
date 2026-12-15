# Scoreboard review after all retraining: where the agent wins, where not, and what that says about direction

> **Bottom line** — *Scoreboard review after all retraining* · kind `diagnostic` · verdict `measured`
> **Q:** Where does the recipe win and lose on the one-sim scoreboard, what kind of headroom is left, and what does it say about the roadmap order?
> **A:** W/L/D 75.3 / 18.7 / 6.0 over 30 cells; the gap is mostly losses, with Princess's melee in 58-98 % of light units' losses. Desert draws are her parking. Supports melee first; firing control's slot questioned.

Date: 2026-12-04 · Status: **review (concluded 2026-12-04)** — no hypothesis test; a reading of the scoreboard on sim
`39f3d84` and of this week's diagnostics, with two new cuts of stored game records (loss composition, initiative).
Git: megamek-gym master `175a438` (docs only; no code, sim, recipe or BASELINES change). No training, no new games: the
cuts below re-read stored per-seed game records (`runs/analysis/cap80_1204/rec`, `runs/analysis/arm_loss_1204`).

BACKLOG row "Scoreboard review after all retraining" (user decision 2026-12-01 (10)): "a thorough review of the
scoreboard results (where the agent does well and where not) to set future direction."

**Marking.** **[C]** = carried over, with the entry it comes from; **[M]** = measured for this review (computed here
from stored records, script and outputs under `runs/analysis/review_1204/`, gitignored: `losses.py`,
`losses_contact.tsv`, `losses_prhb.tsv`, `initiative_allrounds.txt`). Aggregates of BASELINES cells (board / unit means)
are computed here from the [C] cell values. "Undiagnosed" means no entry has looked; nothing is guessed in its place.

## Summary (read this first)

**The scoreboard on one sim.** Every open-board and BattleForce 2 cell, both asymmetric pairings, sim `39f3d84`, two
training seeds per cell, 2 × 1,000 greedy games per run ([BASELINES](BASELINES.md) top sections). Over the 30 mirror
cells the agent wins **75.3 %, loses 18.7 %, draws 6.0 %** against Princess. Downtown is not on this sim (its cells are
a `632bfc5` record awaiting the buildings port).

1. **The remaining gap is mostly losses, not draws.** Three quarters of what is not won is lost (18.7 of 24.7 points).
   Off Desert Mountain 2 the draw share is 2.9 %; the draws are concentrated in four Desert cells and the UrbanMech's
   Grasslands cells. This week's diagnostics (cap, parking, engage value) were all about draws; the losses had no
   diagnosis of their own until the cut in section 1.3.
2. **What the losses are, where measured.** On Woodland and Grasslands Princess's kicks and punches dealt damage in
   **58–98 % of the Locust's, Jenner's, UrbanMech's and Preta's losses**, 18–37 % of all damage the RL unit took in
   them, and the RL unit lay prone at some point in half to four fifths of them [M]; two thirds of all scoreboard losses
   sit in cells where her melee is in at least half the losses [M]. In the Hunchback's and Trebuchet's losses her melee
   is less present (34–62 %, 8–18 % of damage) and the games are short (median round 6–11) [M]. On Desert her melee is
   nearly absent from the losses (≤ 16 %). A frozen-policy
   probe put her melee's cost at +4.0 win points over 24 mirror cells (up to +14.8), and the RL unit using her physical
   rule at +1.8 (+3.5 on the seven melee cells, current sim) [C].
3. **The draws, cell by cell, are diagnosed.** Desert UrbanMech / Hunchback / Preta: no-contact standoffs no cap ends,
   two thirds Princess parked behind one ridge (Java's Princess does the same, decision for decision), and from the
   policies' own standoff states going round to her **loses** more than it wins (W − L −10 / −13) [C]. Preta open boards
   and Preta vs Hunchback: the 40-round cap (outcome-neutral on the mirrors, +4.4 wins on Preta vs Hunchback) [C].
   UrbanMech Grasslands: half cap, half a disarmed standoff [C]. Locust Desert: training variance (two of four runs land
   in a low mode, 52 vs 70) [C].
4. **Princess-specific share of the gap is small on average, large in a few cells.** Draws with Princess parked out of
   sight are **2.0 % of all scoreboard games** (9.4 % of Desert games; 25.8 / 16.7 / 10.3 % of the UrbanMech / Hunchback
   / Preta Desert cells) [M from C records]. The opponent-specific oracle's margin over the generalizable predictor is
   2.4 points on the one pairing measured [C]. What is **not** measured anywhere is the opposite question: how much of the
   75 % win rate itself rests on Princess's quirks (the BattleForce 2 Jenner lost 18 points when her rules were made
   Java's; the UrbanMech Desert policy stands on exactly the two hexes that make her park) [C]. Only a second opponent
   answers that.
5. **For the roadmap order (melee → firing control → sprint → self-play).** Melee is supported by the loss composition:
   her melee is in most flat-board losses, it is a rules action any opponent takes (not Princess-specific), and the
   automatic rule already gains where the RL unit can kick. It cannot touch the Desert draws, the Preta's losses to the
   Hunchback (no adjacency), or the cap. **Firing control in 1v1 has one measured lever** (the Jenner's heat rule,
   +3.1–3.7; flat for the other five units; no firing decision at all for the Preta, Locust, UrbanMech on heat) [C]. All of
   these are frozen-mover or scripted-arm bounds on a bolt-on change, not on a co-trained policy (user, 2026-12-03).
   Unknown and important: movement headroom on the mirrors on this sim (the oracle-gap probe is running on the box) and
   opponent dependence of the win rate.

The recommendation section (clearly separated, end of section 3) and the user's decisions (section 4.2) follow.

## 1. The scoreboard as it stands

### 1.1 Per cell, W / L / D % (two-seed means, sim `39f3d84`)

[C] [BASELINES](BASELINES.md) "sim `39f3d84`" sections; open boards from
[2026-12-02-open-board-retrain-1202.md](2026-12-02-open-board-retrain-1202.md) "Results", BattleForce 2 from
[2026-11-30-bf2-retrain.md](2026-11-30-bf2-retrain.md). Seed noise: one run's SD s = 1.51; a two-seed mean moves by
< 4.0 between retrains (T) [C].

| Unit \ Board | Woodland | Desert Mtn 2 | Grasslands N/S | Grasslands E/W | BattleForce 2 | Mean of 5 |
|---|---|---|---|---|---|---|
| Locust | 76.6 / 23.0 / 0.4 | **52.3 / 69.6 (seeds; no single value)** | 80.7 / 18.5 / 0.8 | 79.3 / 19.9 / 0.8 | 77.0 / 21.5 / 1.5 | 74.9 / 20.2 / 4.9 |
| Jenner | 77.3 / 20.5 / 2.1 | **62.3 / 35.7 / 2.0** | **66.5 / 31.8 / 1.7** | **64.3 / 33.8 / 1.9** | 72.4 / 25.8 / 1.8 | 68.6 / 29.5 / 1.9 |
| Preta | 81.0 / 14.6 / 4.5 | **64.0 / 15.2 / 20.8** | 81.0 / 15.5 / 3.5 | 81.2 / 15.1 / 3.8 | 88.3 / 10.3 / 1.3 | 79.1 / 14.1 / 6.8 |
| Trebuchet | 86.7 / 11.6 / 1.7 | 75.5 / 18.4 / 6.0 | 81.0 / 16.4 / 2.7 | 84.7 / 12.9 / 2.4 | 87.8 / 10.6 / 1.6 | 83.1 / 14.0 / 2.9 |
| Hunchback | 78.4 / 19.2 / 2.4 | **56.6 / 15.4 / 28.0** | 78.8 / 19.2 / 2.0 | 80.3 / 18.2 / 1.5 | 81.0 / 17.0 / 2.0 | 75.0 / 17.8 / 7.2 |
| UrbanMech | 77.5 / 17.3 / 5.2 | **54.1 / 12.7 / 33.2** | **70.2 / 18.6 / 11.2** | 74.2 / 16.1 / 9.7 | 79.2 / 17.9 / 3.0 | 71.0 / 16.5 / 12.5 |
| **Mean** | 79.6 / 17.7 / 2.7 | 62.2 / 19.3 / 18.5 | 76.4 / 20.0 / 3.6 | 77.3 / 19.3 / 3.3 | 81.0 / 17.2 / 1.9 | **75.3 / 18.7 / 6.0** |

Bold = the weak cells read in 1.2 (W < 72, or no single value). Locust Desert's W / L / D in the means is its two-seed
mean (61.0 / 18.2 / 20.9), used for the averages only. Open-board mean (24 cells) 73.9 / 19.1 / 7.0; the 24 cells off
Desert 78.6 / 18.6 / 2.9.

**Asymmetric pairings** (Woodland, three seeds) [C]: Preta vs Hunchback reach 82.2 / 9.3 / 8.6 (predicted reply 88.8,
Princess-reply oracle 91.2, [2026-12-01-pred-reply-arm.md](2026-12-01-pred-reply-arm.md)); Hunchback vs Preta (reverse)
96.8 / 2.7 / 0.5.

**Downtown (held, sim `632bfc5`, not this sim)** [C] (BASELINES `632bfc5` section, seed 9401 W / L / D from its counts):
Locust 25.3 / 5.6 / 69.2, Jenner 90.5 / 7.9 / 1.7, Preta 62.8 / 18.4 / 18.9, Trebuchet 81.4 / 14.9 / 3.8, Hunchback 50.5
two-seed mean (seed-sensitive: 38.4 / 62.5), UrbanMech 32.8 / 20.3 / 46.9. A record of a sim without herding, the skid
rule, `MoveToContact`, the 2026-12-01 batch and the buildings port; four cells flagged "sim gap: no skid rule" at the
time. Not read further here: nothing about Downtown on the current sim is measured.

**By unit** (mean of 5): Trebuchet 83.1, Preta 79.1, Hunchback 75.0, Locust 74.9, UrbanMech 71.0, Jenner 68.6. The Jenner
is the only unit whose non-wins are almost all losses on every board (29.5 % lost, 1.9 % drawn). **By board**:
BattleForce 2 81.0, Woodland 79.6, Grasslands E/W 77.3, N/S 76.4, **Desert 62.2** (the only board with a large draw
share, 18.5 %).

### 1.2 What the non-wins are, per weak cell

| Cell | Losses: what they are | Draws: what they are | Source |
|---|---|---|---|
| UrbanMech Desert (54.1 / 12.7 / 33.2) | Few (12.7 %). In 73 % of them the RL unit dealt at least as much weapon + physical damage as it received [M]; Princess's melee in 1.5 % [M]. Otherwise **undiagnosed** | **Princess parked out of sight** (P 515 of 647 cap draws at the cap [M from C records]); Java's Princess parks on the same states (32 / 32 games; the sim picks her move on 1,246 / 1,246 Java decisions); the policy stands on the two hexes that make her park from any start; engaging from the policy's standoff states: best arm Δ(W − L) **−9.9 ± 2.0**; Δ80 +0.6 | [C] [cap-80](2026-12-04-scoreboard-cap80.md), [parking](2026-12-04-desert-princess-parking.md), [engage](2026-12-04-desert-engage-value.md) |
| Hunchback Desert (56.6 / 15.4 / 28.0) | 57 % over by round 8; 61 % with the RL unit dealing ≥ what it received [M]. **Undiagnosed** beyond that | P 334 / E 205 of 541 [M from C]; Java parks too; engaging best arm **−12.8 ± 2.1**; the agent keeps moving in its P games (how it keeps her parked is not established) | [C] same three |
| Preta Desert (64.0 / 15.2 / 20.8) | **Undiagnosed** (7.6 % with her melee [M]) | Standoff no cap ends: P 206 / E 187 / S-fight 17; Δ80 +1.1. Engage value **not measured** (secondary cells stopped unread) | [C] cap-80, engage "Runs" |
| Locust Desert (52.3 / 69.6 by seed) | **Undiagnosed** | **Training variance**: two of four runs (two retrains) land low; the low run's draws are half a slow win the cap cuts off (+15.1 win points at cap 80, S-fight 92 % decided by 80), half the agent evading a searching Princess (E) | [C] [open-board retrain](2026-12-02-open-board-retrain-1202.md), cap-80 |
| Jenner Desert (62.3 / 35.7 / 2.0) | Losses: the RL unit is out-damaged in 80 % of them; her melee in 45 % (10 % of damage received); prone in 56 % [M]. Frozen-mover arms (older movers): RL melee on her rule +2.0 ± 1.1, her melee off +2.4, cooler heat rule +4.2 ± 3.0. Mostly **undiagnosed** | ≈ 1 % (few) | [C] [fire / melee scope](2026-12-01-fire-and-melee-scope.md) §3 |
| Jenner Grasslands N/S, E/W (66.5, 64.3) | Her melee in 65 / 71 % of losses, 18 / 20 % of damage received; prone in 61 / 65 %; out-damaged in 79 / 77 % [M]. Frozen arms (older movers): RL melee +5.8 / +4.2, her melee off +4.0 / +9.2, cool heat +5.6 / +2.6 | few | [C] scope §3; [heat tolerance](2026-11-28-heat-tolerance-all-units.md) |
| Jenner BattleForce 2 (72.4) | 25.8 % losses: the 2026-12-02 drop from 90.6 is a correction toward Java (water cover +12, herding +8 on the old checkpoint) [C]; her melee in 50 % of losses [M]. Otherwise **undiagnosed** | few (Jenner BF2 is a small *standoff* cell: 25 cap draws) | [C] [BF2 retrain](2026-11-30-bf2-retrain.md) |
| UrbanMech Grasslands N/S, E/W (70.2, 74.2) | Her melee in 58 / 70 % of losses, 30 / 37 % of damage received [M]; RL melee on her rule +5.6 / +5.6 (older movers) [C] | **Half the cap** (61 / 60 % decided by 80, Δ80 +4.7 / +3.2, mixed outcome), **half a disarmed standoff in sight** (AC/10 dry or destroyed, Small Lasers out of range) | [C] cap-80, scope §3 |
| Preta vs Hunchback (82.2 / 9.3 / 8.6) | The Preta's right arm (Snub-Nose PPC) to one AC/20 hit, dice on the exposure the policy takes; the information arms are hit less because they stand further and move more | **Mostly the cap** (61 % decided by 80, 92 % of those wins; reach 88.3 at cap 80) | [C] [arm loss and cap](2026-12-03-preta-arm-loss-and-cap.md), [cap draws](2026-12-03-preta-hb-cap-draws.md) |
| Downtown (four cells < 65) | **Undiagnosed on the current sim** | `632bfc5` record: Locust met-and-dancing stall, UrbanMech never-met standoff, Hunchback seed-sensitive; the Downtown parking mechanism is Desert's (end-state-only score; Java-confirmed on the cul-de-sac and (0,16) starts) | [C] BASELINES `632bfc5`, parking Q4 |

The strong cells (≥ 75 with ≤ 5 % draws: Woodland and Grasslands for Locust, Preta, Trebuchet, Hunchback; every
BattleForce 2 cell but the Jenner) lose 10–23 % and draw ≤ 5 %; their losses are read in 1.3.

### 1.3 Losses across every cell (new cut) [M]

Input: the cap-80 entry's run-1 records — 63 checkpoints (both seeds of every `sb1202` / `sb1130` mirror cell, the reverse
pairing's three) × env seeds 1–1,000 played greedily; rounds 1–40 of these games are the checkpoints' own cap-40 games
(that entry's gate) [C]. Read at cap 40 (a game longer than 40 rounds is a draw). Their win shares agree with the eval
records within 2.4 points in 30 of 31 cells [C]. Columns over the cell's **losses**: median end round; share over by
round 8; share in which Princess dealt any kick / punch damage; physical share of all weapon + physical damage the RL
unit received; share in which the RL unit dealt at least as much weapon + physical damage as it received ("not
out-damaged"; damage from falls and ammunition explosions is in neither total, so this over-counts); share with the RL
unit prone at some firing phase. For comparison, "not out-damaged" in the wins is 94–100 % in every cell.

| Cell (seeds pooled, 2,000 games) | L % | median round | by round 8 | her melee in the loss | melee share of damage received | not out-damaged | prone at fire time |
|---|---|---|---|---|---|---|---|
| Locust Woodland | 24.4 | 12 | 20 % | **98 %** | 29 % | 20 % | 62 % |
| Locust Grasslands N/S / E/W | 18.4 / 20.4 | 16 / 16 | 11 / 11 % | **86 / 91 %** | 25 / 27 % | 14 / 13 % | 79 / 77 % |
| Locust BattleForce 2 | 22.1 | 18 | 10 % | **82 %** | 26 % | 17 % | 82 % |
| Locust Desert | 19.3 | 20 | 5 % | 16 % | 3 % | 30 % | 56 % |
| Jenner Woodland | 23.0 | 8 | 52 % | **80 %** | 24 % | 32 % | 51 % |
| Jenner Grasslands N/S / E/W | 33.0 / 32.8 | 12 / 12 | 30 / 20 % | **65 / 71 %** | 18 / 20 % | 21 / 23 % | 61 / 65 % |
| Jenner BattleForce 2 | 26.6 | 12 | 26 % | 50 % | 13 % | 30 % | 63 % |
| Jenner Desert | 33.9 | 11 | 30 % | 45 % | 10 % | 20 % | 56 % |
| UrbanMech Woodland | 17.4 | 12 | 23 % | **74 %** | 33 % | 38 % | 57 % |
| UrbanMech Grasslands N/S / E/W | 18.5 / 18.1 | 14 / 17 | 17 / 6 % | 58 / 70 % | **30 / 37 %** | 42 / 44 % | 54 / 64 % |
| UrbanMech BattleForce 2 | 18.4 | 12 | 21 % | 70 % | **38 %** | 46 % | 61 % |
| UrbanMech Desert | 13.4 | 10 | 32 % | 2 % | 1 % | **73 %** | 19 % |
| Preta Woodland / Grasslands N/S / E/W | 13.8 / 14.0 / 14.8 | 19 / 18 / 20 | 10–13 % | **70–80 %** | 18–23 % | 31–34 % | 48–62 % |
| Preta BattleForce 2 | 9.4 | 14 | 23 % | 2 % | 0 % | 53 % | 37 % |
| Preta Desert | 17.8 | 12 | 18 % | 8 % | 2 % | 39 % | 40 % |
| Hunchback Woodland | 17.6 | 7 | **72 %** | 34 % | 8 % | 46 % | 32 % |
| Hunchback Grasslands N/S / E/W | 19.1 / 17.3 | 9 / 11 | 46 / 15 % | 62 / 58 % | 18 % | 46 % | 38 / 41 % |
| Hunchback BattleForce 2 | 16.9 | 7 | 65 % | 39 % | 12 % | 40 % | 34 % |
| Hunchback Desert | 14.5 | 7 | 57 % | 2 % | 1 % | **61 %** | 14 % |
| Trebuchet Woodland / Grasslands N/S / E/W | 12.5 / 16.1 / 11.2 | 6 / 7 / 9 | **89 / 72 / 34 %** | 49 / 60 / 62 % | 13–17 % | 44–53 % | 34–44 % |
| Trebuchet BattleForce 2 / Desert | 10.2 / 17.1 | 7 / 7 | 61 / 68 % | 46 / 11 % | 13 / 3 % | 46 / 56 % | 45 / 25 % |
| Hunchback vs Preta (reverse) | 2.2 | 4 | 84 % | 79 % | 38 % | 57 % | 22 % |
| Preta vs Hunchback reach / pred / oracle (`arm_loss_1204` records) | 8.1 / 6.4 / 5.2 | 14 / 13 / 11 | 25–33 % | 20–28 % | 6–7 % | 49–61 % | 46–55 % |

Reading (descriptive; no rule was set for this cut):

- **Two loss regimes.** The fast / light units (Locust, Jenner, UrbanMech, and the Preta on Woodland / Grasslands) lose
  long games in which Princess kicks: her melee is in 58–98 % of their Woodland / Grasslands losses (BattleForce 2:
  Locust 82, UrbanMech 70, Jenner 50, Preta 2 %) and they are prone at some fire phase in about half to four fifths.
  The Hunchback and Trebuchet lose short games (median round 6–11, up to 89 % by round 8) in which her melee is a
  smaller part (8–18 % of damage).
- **Weight.** Cells in which her melee is in at least half the losses hold 67 % of all losses summed over the 30 mirror
  cells (379 of 562 loss points).
- **A large share of losses is not lost on damage volume.** In 38–73 % of the Hunchback's, Trebuchet's and UrbanMech's
  losses the RL unit dealt as much as it received; the Locust, Jenner and Preta (flat boards) are out-damaged in most
  of theirs (not out-damaged 13–34 %). Where damage *lands* (a critical hit, a head hit,
  an ammunition explosion, a leg) decides those games; the records do not say which (**undiagnosed**: the cause of
  destruction is not recorded).
- **Desert losses are melee-free** for every unit (≤ 16 % with her melee, ≤ 3 % of damage).

**Initiative (descriptive)** [M]: per round (rounds 1–40 with both units placed), the RL unit's net damage (dealt −
received) when it moved second vs first. Initiative is rolled each round independently of the state, so the difference
is the within-round value of moving second for these policies against Princess. Largest for the Preta on the flat boards
(+0.7–0.8 moving first vs +5.2–5.6 moving second per round), Jenner and Locust +1.4–2.0, Trebuchet up to +1.7,
Hunchback and UrbanMech ≈ 0–0.9, Hunchback Desert −1.0 (`initiative_allrounds.txt`). It does **not** predict where
opponent information pays: Preta vs Hunchback reach shows only +1.4 (contact rounds 6.9 vs 8.4, `losses_prhb.tsv`),
yet predicted reply gains +6.6 there [C]. Reported, not used for any sizing below.

## 2. Where the headroom is, by kind

Sizes in scoreboard win points. "Bolt-on" = a frozen-policy or scripted-arm measurement: it bounds what that change adds
to a policy trained without it, not what a policy co-trained with it would learn (user, 2026-12-03, on the melee ceiling
probe; it applies equally to the scripted engage arms and the firing variants).

| Kind | Where | Size, as far as measured | Basis | Survives an opponent swap? |
|---|---|---|---|---|
| **Melee (a decision the agent lacks)** | Flat-board cells of the Locust, Jenner, UrbanMech, Preta; less Hunchback / Trebuchet; none on Desert, none in Preta vs Hunchback | Bolt-on, the RL unit kicking on Princess's rule: **+1.8 ± 0.3** over 24 mirror cells (older movers, sim `4365e0f`), **+3.5 ± 0.8** on 7 melee cells (sim `39f3d84`), per cell up to +7.5 (UrbanMech Woodland). Per-state choice over the rule, bolt-on: −1.1 ± 0.5 (search cannot beat the rule). Her melee's cost to the RL side: +4.0 over 24 cells, up to +14.8 (Locust Woodland) — not an arm the agent can choose. **Co-trained: unmeasured** | [C] scope §3, [melee ceiling](2026-12-02-learned-melee-ceiling.md); loss cut [M] | Mostly yes: kicking is a rules action every opponent has. How Princess sets kicks up (her path score prices both units' kicks) is hers |
| **Firing control in 1v1 (a decision the agent lacks)** | Jenner only, on heat | Bolt-on cooler heat rule: Jenner **+3.1 ± 1.4 / +3.7 ± 1.2** (two mover sets); every other unit flat; Preta, Locust, UrbanMech have no heat decision (< 1.5 % of phases); Hunchback / Trebuchet decisions exist, no fixed rule gains. Per-state firing search: underpowered (open). Averaged over six units ≈ +0.6. Preta vs Hunchback: nothing to choose in the drawn games; torso twist does not change the hit table | [C] [firing headroom](2026-11-25-firing-headroom.md), [heat tolerance](2026-11-28-heat-tolerance-all-units.md), arm-loss entry | Yes (the agent's own fire) |
| **Opponent information** | Preta vs Hunchback measured; mirrors unmeasured on this sim | Predicted reply (generalizable form) **+6.6**, oracle +9.0 over reach (82.2 → 88.8 / 91.2); at cap 80 the reach → oracle gap is 5.2 instead of 7.3. Mirrors: the oracle-gap probe (Jenner Desert, UrbanMech Desert, Hunchback Woodland) is **running on the box** (queue `runs/queue__20261204_080929`, 0 / 39 done at the last sync); on an older sim the reach planes already matched the oracle on the Trebuchet Woodland mirror | [C] pred-reply entry, arm-loss entry, [SUMMARY](SUMMARY.md) §6 | The predictor form yes (retrained per opponent); the oracle's margin over it (2.4) no |
| **Movement / positioning** | Everywhere; specifically the Preta's exposure to the AC/20, the Desert evasion mode (E) | **Not sized on this sim.** The information arms' gain on Preta vs Hunchback is a movement change (hit less: further away, more hexes moved). The last search-oracle measurement of movement headroom on a mirror is from 2026-09 on a much older sim (5–20 points, stale) | [C] arm-loss entry, SUMMARY §2 | Unknown |
| **Training variance** | Locust Desert | 17.3 points between the two seeds (52.3 / 69.6; four runs 56.1 / 39.7 / 52.3 / 69.6); elsewhere s = 1.51 per run | [C] open-board retrain | n/a |
| **Opponent-specific artefact (Princess)** | Desert (UrbanMech, Hunchback, Preta); Downtown parking starts | Princess parked out of sight: **2.0 % of all 63,000 per-seed scoreboard games** (1,275), 9.4 % of Desert games, 25.8 / 16.7 / 10.3 % of the UrbanMech / Hunchback / Preta Desert cells [M from C records]. Against her these draws are not headroom (engaging loses W − L) [C]. Against an opponent that comes round they become fights of unknown outcome; the scripted go-round arms win 41–61 % of the fights they decide there [C] | [C] parking, engage, cap-80 | No: they exist because her score reads only end states |
| **Measurement (round cap)** | UrbanMech Grasslands, Locust Desert low seed, Preta vs Hunchback; Preta mirrors outcome-neutral | Cap 80 vs 40: mean **+1.19** win points over 24 mirror cells (losses rise alongside; Preta mirrors net W − L −0.1 to +0.6); ≥ 3 in Locust Desert (+8.9 pooled; 9401 +15.1), UrbanMech Grasslands N/S +4.7 / E/W +3.2; Preta vs Hunchback reach +4.4 | [C] cap-80, arm-loss entry | n/a |
| **Measurement (Downtown)** | Six Downtown cells | Not on the current sim; the column is a `632bfc5` record | [C] BASELINES | n/a |
| **Dice / where damage lands** | Hunchback, Trebuchet, UrbanMech losses | 38–73 % of their losses are not lost on damage volume [M]; no entry says how much of that a policy could change (exposure, the side presented) or whether it is the dice floor. **Undiagnosed** | [M] loss cut | Yes (rules) |

**What the sizes add up to, and what they do not.** Of the ~24.7 non-win points per cell (30-cell mean), the measured
and attributable parts are: Princess parking ≈ 2.0 points (draws, Desert-concentrated, not winnable against her by
going round); the cap ≈ 1.2 win points on the mirrors (most of it in three cells); melee as a bolt-on ≈ 1.8 (24 cells) —
with her melee present in the majority of flat-board losses; firing as a bolt-on ≈ 0.6 (one unit). That leaves most of
the gap — the losses of mirror exchanges between two units with the same weapons — **without an attribution to a
lever**. The two measurements that could attribute it are not on this sim: a movement-headroom (oracle / search)
measurement on the mirrors (the oracle-gap probe will give three cells) and a co-trained melee / fire arm.

## 3. What this implies for the roadmap order

The order is the user's (2026-11-28, melee moved ahead of firing 2026-12-01, learned melee step 2026-12-03): learned
melee step → firing control → sprint → self-play → 1 vs N → lance → generalist → fog of war.

### 3.1 Evidence that supports it

- **Melee first.** The losses are three quarters of the gap, and on Woodland, Grasslands and (but for the Preta)
  BattleForce 2 Princess's kicks are in most of the light units' losses (Locust 82–98 %, Jenner 50–80 %, UrbanMech
  58–74 %, Preta 70–80 %); two thirds of all losses are in such cells [M].
  Melee is the one missing decision whose measured bolt-on value is positive on several units (Jenner +3.5, UrbanMech
  +4.0 pooled; +3.5 on the seven melee cells on this sim) and whose cost to the agent today is visible (+4.0 over 24
  cells when nobody kicks) [C]. Kicking is a rules action any opponent has, so a gain survives an opponent swap.
- **A learned step rather than the rule.** The per-state search could not beat the rule on frozen movers (−1.1 ± 0.5)
  [C]; that bounds a bolt-on choice only. The asymmetry the scope entry found — she can attack in ~0.5 of adjacent
  rounds, the frozen RL unit in 0.21–0.42, because it was never trained to face for a kick — is a movement × melee
  interaction that only co-training can work on [C]. That is the user's argument for the learned step, and nothing here
  contradicts it.
- **Self-play after the agent controls its own actions** keeps the self-play opponent from being a movement-only agent
  with Princess's fire rule bolted on.

### 3.2 Evidence that cuts against it, or is missing

- **Firing control's measured 1v1 headroom is one unit's heat rule.** +3.1–3.7 on the Jenner, flat elsewhere, no
  decision at all for three units on heat, nothing for the Preta vs Hunchback losses (their mechanism is movement
  exposure, and the twist does not change the table) [C]. Weapon-level choice and a per-state fire choice are not
  measured (the firing search was underpowered). On this evidence firing control in 1v1 is the smallest measured lever
  on the roadmap before self-play; target choice, its first step (`agent_target`), is a fire / hold bit in 1v1 and
  becomes a real choice only with several opponents (item 5) — that is a reading of the action space, not a measurement.
- **Where melee cannot help.** Desert: adjacency is rare, `rlphys` ≈ 0 on every Desert cell, Desert losses have
  almost no melee in them [C, M]; the Desert standoff is lost in the exchange round the ridge, not in melee [C]. Preta
  vs Hunchback: 0.03 adjacent rounds a game [C]. The cap draws. The Hunchback's and Trebuchet's short losses (melee
  ≤ 18 % of the damage) [M]. Her melee being *present* in a loss does not say it *decided* it (except the Jenner
  Woodland probe: about half its losses [C, scope §2]), and how much of those losses a co-trained step turns into wins
  is not measured.
- **How much of the gap is Princess-specific.** On the gap side, little on average: the parking draws are 2.0 % of all
  games, the oracle's margin over the generalizable predictor 2.4 points on one pairing, and the largest loss mechanism
  (her melee) is a rules action. On these numbers the scoreboard's *gap* is not the argument for a second opponent
  sooner. The argument is on the *win* side and is unmeasured: several results show the policies exploiting how this
  opponent plays — the BattleForce 2 Jenner's 90.6 rested on parking in water against a Princess that closed nearer than
  Java's (−18 when corrected); the UrbanMech Desert policy stands on the two hexes that make her park from all 32
  starts; the reverse pairing wins 97 % from the Hunchback's seat and 82 % from the Preta's, "what separates the two
  directions is how she plays each unit" [C]. Under the Project Goal's design rule, how much of 75 % survives an opponent
  swap is the number that matters, and nothing measures it before self-play (item 4).
- **What the scripted arms do not bound.** The Desert engage arms say standing is right *for a policy trained without
  going round, with a walker or the frozen policy doing the fighting*; `hybrid` beat `latch` on every checkpoint, so the
  fighter matters, and a policy trained to make that approach could fight it better [C]. Likewise every melee / fire
  number above is bolt-on.

### 3.3 Unknowns that would change the reading

1. Movement headroom on the mirrors on this sim (oracle-gap probe, running; three cells).
2. A co-trained melee result (the learned step; or the automatic rule co-trained as a comparison arm).
3. How much of each cell's win rate survives an opponent other than Princess.
4. What destroys the RL unit in the losses it does not lose on damage volume (critical hits, head, ammunition, legs).
5. Downtown on the current sim.

### 3.4 Recommendation (reviewer's; the order and every item here are the user's decision)

1. **Keep the learned melee step first.** It is the lever the loss composition points at, it is opponent-general, and
   it is already in design. Give its evaluation the scoreboard's own baselines first (measurement 1 below) and read it
   on the flat-board cells where her melee is in the losses, with Desert and Preta vs Hunchback as controls.
2. **Reconsider firing control's slot before self-play.** The 1v1 evidence is one unit's heat rule. Options for the
   user: (a) keep it, scoped to heat tolerance / candidate plans per the scope entry; (b) move self-play ahead of it and
   bring firing back with 1 vs N, where target choice exists; (c) take the Jenner's heat rule as a co-trained per-unit
   arm (existing BACKLOG row) instead of a firing action before self-play.
3. **Get a second opponent into the evaluation earlier than self-play training**, even a crude one: the opponent-swap
   question (3.3 item 3) is the Project Goal's own test and nothing on the roadmap before item 4 measures it. A frozen
   checkpoint playing the opponent's side in the sim is also self-play's first piece.
4. **Scoreboard reading**: report W − L beside W, label the Desert parked-Princess draw share, add the cap-80 reading
   beside cap 40 (eval-only; the cap-80 entry's rule recommends it), keep Locust Desert as two seeds. No incentive
   change for the Desert cells (the engage measurement predicts it trades W − L for wins).

## 4. Next measurements and the user's decisions

### 4.1 Cheapest next measurements, ranked

| # | Measurement | Venue, cost | Prediction (stated now) | What it decides |
|---|---|---|---|---|
| 1 | `melee_variants.py` arms `base,rlphys,nophys` on the 30 `sb1202` / `sb1130` mirror checkpoints (seed 9401), 500 paired games a cell | Workstation, eval-only, ~2–3 h at 4 processes | `rlphys` +1.5 to +2.5 pooled over the 24 open cells (+1.8 on the older movers), `nophys` +3 to +5; BattleForce 2 like the flat boards; Desert ≈ 0 | The learned melee step's baselines on the scoreboard's own checkpoints and sim (the scope numbers are older movers, older sim) |
| 2 | Oracle-gap probe (Jenner Desert, UrbanMech Desert, Hunchback Woodland) | Box, **already running** (~110 lane-h; the Jenner oracle runs at ~22 SPS, ETA ~1.5 days) | G < 5 in at least two of the three cells | Whether opponent information is headroom on the mirrors; the predicted-reply default question |
| 3 | Locust Desert training curves of the four runs side by side (existing row "Locust Desert bimodality") | Workstation, offline, minutes | The low runs split before update ~200 and stay split | Whether two more seeds are worth box time |
| 4 | UrbanMech disarmed standoff replays (existing row) | Workstation, eval-only, ~1 h | The row's: the agent holds the distance in the Small-Laser games; the adjacent ones are prone / legged units | A control for the melee step (a melee-capable agent should end them) |
| 5 | Desert engage value, Preta and Locust (secondary cells, `runs/analysis/desert_engage_1204/run.sh`) | Workstation, eval-only, ~25 min | Preta: best arm Δ(W − L) ≤ +5 (even or standing right); Locust: few standoff games (< 15 %) | Whether the Desert reading extends past the slow units |
| 6 | Cause of destruction in the losses (a record field in `weapon_loss.py run`: the location / event that ends the RL unit, then the 63 checkpoints' losses) | Workstation, small tool change + ~1 h of games | In the Hunchback / Trebuchet / UrbanMech losses not lost on damage volume, center-torso / head hits and ammunition explosions dominate | How much of the loss share is the dice floor vs exposure |
| 7 | Locust `hold_ammo` (existing row) | Workstation, eval-only, ~20 min | Within ±3 on every open cell | Closes the last untested 1v1 fire variant on a unit |
| 8 | Opponent-swap probe: the `sb1202` checkpoints against a second opponent (a frozen checkpoint of another seed or recipe on the opponent's side, or a scripted engage policy) | Needs sim implementation (days; the self-play plan in `docs/self-play-plan.md` is Java-era) | Desert UrbanMech / Hunchback draws fall sharply; flat-board win rates fall by more than seed noise | How much of the scoreboard is Princess-specific (3.3 item 3) |
| 9 | Jenner co-trained with the cooler heat rule (existing row) | Box, ~30 lane-h, needs a config switch | Above the frozen +3.7 | The firing-control slot (3.4 item 2 c) |

### 4.2 Decisions that are the user's

1. Roadmap: keep firing control between melee and self-play, or move self-play (or an opponent-swap evaluation) ahead
   of it and bring firing back with 1 vs N (3.4 items 2–3).
2. Scoreboard reading: W − L beside W; a "Princess parked" label on the Desert draw share (BACKLOG "Scoreboard reading
   of Princess-blind-spot draws"); a cap-80 reading beside cap 40 (cap-80 entry); Locust Desert as two seeds.
3. Desert incentive: no recipe change (recommended by the parking and engage entries), or a `time_cost` / `draw_penalty`
   arm (predicted to trade W − L for wins).
4. Predicted-reply as default (open since 2026-12-02; waits on measurement 2).
5. Downtown: when it is retrained (after the buildings port), and whether Downtown stays out of recipe comparisons until
   then (open since 2026-11-28); the (0,16) start-zone question (BACKLOG "Downtown (0,16)").
6. The melee step's open design questions (`docs/melee-step-design.md` section 10), including whether the automatic
   rule is trained as a comparison arm (S2) and RL physical attacks in the Java bridge.
7. Whether to build the opponent-swap probe (measurement 8) now.

## Notes on the entries read

Statements in checked-in files that later entries contradict (not edited here; none is a broken link):

- [SUMMARY.md](SUMMARY.md) "Where this leaves the project": "The headroom is draws, not losses" (from the 2026-11
  survey) — on the current scoreboard 76 % of non-wins are losses; off Desert the draw share is 2.9 %.
- SUMMARY section 6, last bullet: "what is left there [Preta vs Hunchback] is damage rate, which is firing control" —
  the firing-headroom entry found no firing decision for the Preta, and the arm-loss entry puts the remaining gap in
  movement exposure plus the cap ("neither firing control nor melee addresses it").
- [BASELINES.md](BASELINES.md) `39f3d84` section and the open-board retrain entry: "Whether Java's Princess parks there
  too is unchecked" — answered by the parking entry (Java parks too, 32 / 32).
- The fire / melee scope entry recommends automatic RL melee as the first melee step; superseded by the user's
  2026-12-03 decision (the rule is a comparison arm only) — a decision, not a contradiction of evidence.

## Could not establish

- Movement / positioning headroom on the mirror cells on this sim (no search-oracle or oracle-arm result yet).
- How much of the win rate depends on Princess's specific play (no second opponent exists in the sim).
- What a co-trained melee step or firing action adds (every number is bolt-on).
- The cause of destruction in losses (not in the stored records).
- Anything about Downtown on the current sim.
- Engage value for the Preta and Locust Desert cells (not run).
