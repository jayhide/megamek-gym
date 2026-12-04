# Preta vs Hunchback: how the Preta loses its right arm, and what the 40-round cap costs

Date: 2026-12-03 · Status: **design committed, not run**.
Git: megamek-gym: entry and tool committed before any quoted game; games played in a clean worktree at
that commit (sim = last commit under `megamek_gym/`: `39f3d84`, the `pr1201` runs' own sim). megamek
unchanged (no JVM). Eval-only, workstation, 6 processes; no training.

## Question

Follow-ups of [the cap-draw entry](2026-12-03-preta-hb-cap-draws.md) (BACKLOG rows "How does the Preta lose its
right arm?" and "Preta vs Hunchback draws: round-cap sensitivity"). In the forward pairing (Preta C-PRT-O vs
Hunchback HBK-4G, Woodland, 40-round cap, reach recipe) the Preta loses its right arm, and with it the Snub-Nose
PPC, in 12.1 / 9.5 / 7.1 % of greedy games (reach / pred / oracle `pr1201`; carried over), and about half of those
games end at the cap.

- **A.** How does it lose the arm: which attack, in what situation (range, who moved first, cover, the Preta's
  facing and the hit table, the weapon), and what distinguishes the three arms' policies in those rounds?
- **B.** How much of the cap-draw share is the 40-round cap itself: the same seeds and checkpoints played
  longer, and how the extra rounds end.

The scoreboard review needs to know whether this pairing's remaining gap is an exposure / positioning
behaviour, a consequence of the round cap, or something a later decision type (melee, firing control) would
address. The previous entry's reading ("exposure early in the fight", "part of the draw share is the cap") was
a guess; nothing here assumes it.

Facts from the rules (not measurements): the Preta's right arm has 13 armor + 7 internal structure = 20 points,
exactly one AC/20 hit. The hit table is chosen from the target's **leg facing** (Java `Entity.sideTable(src,
usePrior)` passes `facing`, Entity.java:12073-12075; the sim's `firing.determine_hit_side` reads `target.facing`),
so a torso twist does not change which table the Hunchback rolls on; the side presented is the Preta's end
facing, a movement choice.

## Design

Checkpoints (`latest.pt`, the same files as the cap-draw entry, sha256 prefixes there): reach
`cnn-preta-hb-reach-pr1201__{9501,9502,9503}`, pred `cnn-preta-hb-pred-pr1201__{9501,9502,9503}`, oracle
`cnn-preta-hb-reachreply-pr1201__{9501,9502,9503}`. Env seeds 1–1000 each (the same games as the cap-draw entry).

Instrument: `tools/analysis/weapon_loss.py` (new, `tests/test_weapon_loss.py`). Tool-level hooks that only record
(every `apply_damage` call on the Preta, every volley, the state as each firing phase starts); the per-round
series is `mirror_draw_diagnosis.round_series`, so the games can be compared to the stored records.

**Run 1 (A and B)**: every checkpoint, seeds 1–1000, played to **160 rounds** with `--round-feature train`: the
observation's round feature stays `round / 40` (the checkpoint's own cap). Up to round 40 the observation is
bit-identical to the checkpoint's own games, so every game that ended by round 40 is the same game and every cap
draw continues from the same state. Past round 40 the feature exceeds 1.0 (41/40 … 4.0), a value the policy never
saw in training.

**Run 2 (bound on the round feature)**: the run-1 cap-40 draw seeds of every checkpoint again to 160 rounds with
`--round-feature clamp`: the feature held at 1.0 (its last training value) past round 40. Identical to run 1 up
to round 40.

**Gate before any reading**: every run-1 game equals the stored `runs/analysis/cap_draws_1203/` game of the
same checkpoint and seed over rounds 1–40 (round series: distance, line of sight, shots / hits / damage, heat,
positions, usable weapons) and, for games that ended by round 40, in outcome and length. A mismatch stops the
reading.

Reading B at any cap C ≤ 160 from the same games: a game longer than C, or a draw at C, is a cap draw at C
(`weapon_loss.outcome_at`).

### Measures (A, rounds 1–40, the Snub-Nose loss = weapon destroyed, its location destroyed or breached)

- **A1 cause**: per arm, losses by source (weapon fire by weapon / physical / fall / other) and mechanism (`arm`:
  damage to the right arm destroys it; `transfer`; `critical`: the weapon's slots hit, arm intact; `other`).
- **A2 situation of the taking attack**: round, range, to-hit number, table side, partial cover, the arm's armor /
  structure before; against **all AC/20 shots at the Preta while the Snub-Nose was intact** (the at-risk shots).
  Early-round situation (rounds 1–15, Snub-Nose intact): distance, line of sight, share of rounds inside AC/20 range
  (≤ 9) seen by a Hunchback with AC/20 ammunition, Preta hexes moved / movement type, who moved first, tables and
  cover when shot at.
- **A3 decomposition** of losses to AC/20 fire per game: `L = S × h × q × k` — S = AC/20 shots at the Preta per game
  while the Snub-Nose is intact, h = their hit rate, q = share of hits on the right arm, k = losses per right-arm AC/20
  hit (exact by construction). Between reach and each information arm, the share of `log(L_reach / L_arm)` each
  factor carries.
- **A4 dice check**: expected AC/20 losses from the at-risk shots, Σ P(hit | to-hit number) × P(right arm | table) ×
  k, against the observed count, per arm.

### Measures (B)

Per arm (pooled over its three seeds, each seed also reported): of the cap-40 draws, W / L / still drawn at caps
60, 80, 120, 160 under `train`, and at 80 / 160 under `clamp`; split by Snub-Nose lost / kept; the whole-arm
W / L / D at cap 80 (the 1,000 games re-read at 80).

## Predictions (before any quoted game)

A smoke run of the tool (reach 9501, 5 seeds, main checkout, not quoted) showed two Snub-Nose losses before these
were written: an AC/20 hit at range 6, to-hit 10, right table; and one at range 9, to-hit 12, front table, both on a
pristine arm.

- **A1**: ≥ 2/3 of the losses are a single AC/20 hit on the right arm (`arm` mechanism) (80 %).
- **A2**: the taking shots are mostly long shots: more than half at to-hit ≥ 10 (55 %); their table-side mix differs
  from the at-risk shots' by less than 15 points on the right table (55 %).
- **A3**: S (exposure count) carries ≥ 50 % of `log(L_reach / L_oracle)` (55 %); q (side presented) carries < 25 %
  (60 %).
- **A4**: observed within ±20 % of expected in every arm (70 %).
- **B**: of the reach cap-40 draws, ≥ 50 % are decided by round 80 under `train` (55 %), wins ≥ 2/3 of the decided
  (65 %); ≥ 75 % decided by 160 (55 %); `train` and `clamp` within 10 points on decided-by-80 (60 %).

## Decision rule

Pooled over the three `pr1201` seeds per arm; each seed reported.

**A.**
1. **Cause**: AC/20 single-hit `arm` losses ≥ 2/3 of losses → **"the arm is one AC/20 hit"**; otherwise the mix is
   named by its largest classes.
2. **What distinguishes the arms** (reach vs oracle; reach vs pred reported the same way): the factor of A3 with the
   largest share of the log ratio, if that share is ≥ 50 %:
   - S → **exposure**: how often the Preta stands where the Hunchback fires its AC/20 at it while it still has
     ammunition (movement / positioning);
   - h → **to-hit of those shots**: range bracket, the Preta's movement modifier, cover (movement, finer grain);
   - q → **side presented**: the Preta's end facing (movement; not torso twist, see the rules note);
   - k → **prior damage** (the arm already damaged when hit);
   - no factor ≥ 50 % → **mixed**, the shares reported.
3. **Dice check**: A4 observed / expected within 0.8–1.25 in every arm → the losses are dice on the measured exposure
   (nothing beyond the shots' to-hit number and table explains them); outside → named.
4. **Which decision type it points at**: S / h / q → movement (the agent's current decision); a loss share from
   physical attacks ≥ 1/3 → melee; neither → said so. Firing control is implicated only if the taking shots depend on
   the Preta's own fire (heat, twist), which the rules note rules out for the table; any such reading is a new
   measurement, not this entry's.

**B.** Under `train`, of the arm's cap-40 draws:
- decided (W + L) by round 80 ≥ 60 % → **mostly the cap**; with W ≥ 2/3 of the decided → the cap costs wins;
- ≤ 30 % → **not the cap**: a standoff the policy holds past the cap;
- between → **partial**, the numbers reported.
- Round-feature bound: if `train` and `clamp` differ by ≤ 10 points on decided-by-80, the verdict stands for both;
  otherwise it is reported as the range between them and named **bounded by the round feature**.

Every prediction scored.

## Runs

(to be filled)

## Results

(to be filled)

## Conclusion

(to be filled)
