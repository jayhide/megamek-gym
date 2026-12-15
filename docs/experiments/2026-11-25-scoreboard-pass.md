# Eval-only scoreboard pass on the corrected sim

> **Bottom line** — *Eval-only scoreboard pass on the corrected sim* · kind `diagnostic` · verdict `mixed`
> **Q:** After the frozen-drop attribution: does the wave-B gate fire, what is the Downtown zone change worth, does the time cost survive, how stale are checkpoints?
> **A:** Gate fired (reach draws 17.2 %); zone cut gave Hunchback +6 to +9 wins, below the predicted band; time-cost draws 2.7-4.9 % narrowly miss the 3 % bar; frozen checkpoints 13-55 points stale. Scoreboard unchanged.

Date: 2026-11-25 · Status: **concluded 2026-11-26** (86 / 86 entries ok, queue `queue__20261126_194749`, ~6 h 49 wall; records of sim `1d3cb02`, **not** of the retrain sim `632bfc5`; see "Conclusion"); was: running (dispatched 2026-11-26 on the box at sim `1d3cb02`); was: prepared, not dispatched; **reduced 2026-11-25** after the frozen-drop attribution (see "Revision"; 86 entries, ~31 lane-h); waits for the leg-rule removal to be merged and reviewed
Git: prepared at megamek-gym `372ee0a`; **pass commit: `1d3cb02`** ← the dispatcher fills this one field
with the master commit that contains the leg-rule removal (the sim the pass measures; `git diff
PASS_COMMIT..<deployed> -- megamek_gym/` must be empty).

Covered six BACKLOG rows in one queue (the revision hands three of them, the BASELINES-cell rows, to the retrain): "Scoreboard on the sim as of `054ebdd`", "Preta cells: eval-only
pass on the corrected sim", "Time-cost checkpoints and scripted floors on the corrected sim
(eval-only)", "Frozen-policy evals of the BASELINES cells whose opponent zone changed", "Replay
BASELINES cells on the corrected firing phase" and "Re-measure the Hunchback mirror on Desert Mountain
2". Step (3) of the agreed order (BACKLOG, last row): one `git push box master` and this pass; step (4)
retrains only the cells that moved.

## Note at dispatch (2026-11-26)

Read against what happened since the entry was written; the design is unchanged. The sim deployed
is current master (`1d3cb02`; validation 151 passed on it, unit suite 1506 passed at `e612fa1` (same code outside `tests/conftest.py`), 2026-11-26), which besides the leg-rule removal has: Princess on Java's
tie-break, physical path terms, hexes moved and physical-attack choice; the opponent-melee reward
term as plain P(hit) × damage; the passive start zones re-measured with more tie streams, cut lists
unchanged (`c08a9ad`). Final whole-game reading before the retrain (addendum at the end of
[princess tie-break](2026-11-25-princess-tie-break.md)): five Woodland mirror cells within 2.6 win
points of Java; **Preta −5.9**, attributed to Princess's longer paths in the sim
([Preta cell split](2026-11-26-preta-cell-split.md); BACKLOG "Princess's candidate paths: one per
Java node, not the RL move set") — the Preta groups of this pass (Preta vs Hunchback, Preta
Woodland staleness and Downtown zone arms) are read with that **Princess movement residual** in
mind. Pilot damage / consciousness is not in the sim (BACKLOG row "Pilot damage and consciousness
are not in the sim"). Every checkpoint the queue names (and the predicted-reply predictor
`cnn-preta-hb-auxc05__9503`) was checked present on the box at dispatch.

## Revision (2026-11-25, after the frozen-drop attribution)

The [frozen-drop attribution](2026-11-25-frozen-drop-attribution.md) answered what the BASELINES
group of this pass was for: frozen checkpoints lose 10–40 points between the box sim and master
through three Java-pinned rules they were fitted around (observation order `f6983d3`, the hit-table
fix in `8525c46`, fire control `054ebdd`), no sim error, and for the Locust and Hunchback Downtown
cells the recorded level was partly the old rear-arc error. Almost every cell would come out
"moved", and a "holds" cell would be a stale policy that happens to score the same. The director's
decision: the column is retrained as a whole on the pass commit
([scoreboard retrain](2026-11-25-scoreboard-retrain.md), `configs/queue_scoreboard_retrain.yaml`,
queued right behind this file), and this pass keeps only what a retrain does not answer.

| Group (table below) | Kept? | Why |
|---|---|---|
| Preta vs Hunchback: wave A reach, frozen reach / oracle reply / predicted reply | **kept** (18 entries) | The wave-B gate on frozen checkpoints and frozen oracle − frozen reach; a retrain of reach alone does not give the reply arms' side. |
| BASELINES main cells | **Downtown cells only, both zone arms** (Locust, Jenner, Trebuchet, Hunchback reach); the 32 open-board entries removed | Open-board cells: answered by the attribution, replaced by the retrain. Downtown: the zone-change worth on the same checkpoints. |
| BASELINES Grasslands E/W | removed | Retrained. |
| Preta wave A mirror | **Downtown both zone arms kept, Woodland kept as staleness**; the other 7 entries removed | Retrained; Downtown = zone worth for the Preta. |
| Downtown `cover_requires_los` (Trebuchet, Hunchback both zone arms) | **kept**; UrbanMech removed | Zone worth on the current-recipe checkpoints; the UrbanMech zone did not change. |
| Hunchback Downtown time cost (8 checkpoints × 2 zone arms) | **kept** (32 entries) | Does the go-round *behaviour* survive the sim change and the zone change; no retrain of the time-cost arms is queued. |
| UrbanMech finite ammo, UrbanMech pre-ammo Woodland | removed | Retrained in any case; the frozen numbers would size cells nobody reads. |
| **New: staleness record** — own config, 2 × 1000: Trebuchet Woodland, Hunchback Woodland, Locust Grasslands (reach), Preta Woodland (`dhs`) | **added** (8 entries, ~2.7 lane-h) | Frozen-on-the-pass-commit level of the attribution's checkpoints at full eval size (it has 200 games at `9b3b5e3`, before the leg-rule removal): the retrain's pathology guard (retrained ≥ frozen on the same sim) and the leg-rule step on top of the attribution's table. Hunchback Downtown reach and `tc02`, the attribution's other two, are in the zone and time-cost groups. |

New size: **86 entries, ~31 lane-hours (band 22–44), ~4 h wall on 8 lanes (band 3–6 h)**; the
wall is set by the three oracle-reply entries (~2.6 h each, first in the file). Queue regenerated
from a revision of the scratch generator (`<scratchpad>/sb/gen_pass_reduced.py`, same rates and
box factor as the original); dry run read 2026-11-25: 86 commands, 30 with `--config`; every
checkpoint exists in the synced `runs/` and was trained on the box. The time-cost scripted floors
(workstation part) are unchanged.

The original design below is kept as committed. Parts that no longer apply are marked
*[removed in the revision]*; the decision rule's committed text is unchanged, with the branches
that have nothing left to rule on marked.

## Question

Every recorded cell was trained and measured on a sim that has since changed against Java: fire-plan
selection (`054ebdd`), simultaneous weapon fire, six damage-resolution rules, edge-line LOS, critical
transfer (`9681c36`), observation order (`f6983d3`), the get-up roll, the opponent start zones
(`exclude_passive_opponent_starts`) and, last, the removal of the two leg game-end rules. Which cells
still stand with their frozen checkpoints, which have to be retrained, what is the opponent-zone change
worth on the Downtown cells, and does the wave-B gate (Preta vs Hunchback) still fire?

## Design

- **Eval only.** No training. `eval.py --deterministic --num-episodes 1000` per entry, eval seeds 1
  and 2 (the seeds of every recorded cell, so the episode streams are those of the records), on the
  frozen `checkpoints/latest.pt` of each run. Single seed (1 × 1000) for the frozen reply /
  predicted-reply checkpoints and the UrbanMech finite-ammo checkpoints (information, not a
  scoreboard cell; three checkpoints per reply arm keep the arm's SE near 0.8).
- **Zones, two arms on the cells whose opponent zone changed.** A checkpoint's own config has no
  `exclude_passive_opponent_starts` key and loads it **off** (`MegaMekConfig.from_saved` /
  `LEGACY_DEFAULTS`): the old zones, i.e. the arm that isolates the sim change. The **new-zone** arm
  passes `--config runs/<run>/config.yaml`: `MegaMekConfig.load` gives missing keys the current
  defaults, and for every checkpoint in this pass the only field that then differs from the
  checkpoint's config is that one key (checked 2026-11-25 on all 19 Downtown checkpoints; the
  resulting zones cut 6 / 5 / 4 / 2 / 2 south starts for Hunchback / Trebuchet / Preta / Jenner /
  Locust and nothing for the UrbanMech, as recorded in the passive-starts entry). New-zone arms run
  on the Downtown cells of the Locust, Jenner, Trebuchet, Hunchback (reach and `cover_requires_los`
  checkpoints), the Preta wave A Downtown cell and all eight time-cost checkpoints. Every eval record
  carries `deploy_zones` (cut hexes, hash), so the arm is identifiable without the label.
- **Labelling with the sim commit.** Every entry's label starts `scoreboard pass 2026-11 | <group> |
  zones <own config (old) | new (default on)>`; the commit is not in the queue file because every
  eval record stores `git.megamek_gym.commit` (and `dirty`). Close-out check: every record with that
  label prefix has commit = deployed commit and `dirty: false`, and `git diff PASS_COMMIT..<that
  commit> -- megamek_gym/` is empty. A record that fails the check is not used.
- Queue: `configs/queue_scoreboard_pass.yaml`, 136 `kind: eval` entries, longest first, dry run read
  2026-11-25 (`train_queue.py configs/queue_scoreboard_pass.yaml --parallel 8 --dry-run`: 136
  commands, 30 with `--config runs/<run>/config.yaml`). Every checkpoint it names exists in the
  synced `runs/` and every one was trained on the box (`run.json` host), so it exists there too; the
  predicted-reply checkpoints' predictor (`cnn-preta-hb-auxc05__9503__20261110_182605`) as well.

### What is in it

*(The original 136-entry design; see "Revision" for what is kept.)*

| Group | Checkpoints | Entries | Est. lane-h |
|---|---|---|---|
| Preta vs Hunchback, wave A reach arm (`cnn-preta-hb-reach-dhs__950{1,2,3}`) — the wave-B gate | 3 | 6 | 2.1 |
| Preta vs Hunchback, frozen reach (`cnn-preta-hb-reach__950*`) | 3 | 6 | 3.0 |
| Preta vs Hunchback, frozen oracle reply (`cnn-preta-hb-reachreply__950*`), 1 seed | 3 | 3 | 7.8 |
| Preta vs Hunchback, frozen predicted reply (`cnn-preta-hb-pred__950*`), 1 seed | 3 | 3 | 4.6 |
| BASELINES main cells, Locust / Jenner / Trebuchet / Hunchback × five boards (`cnn-mir-<u>-<b>-reach__9401`) + new-zone arm on their Downtown cells | 20 | 48 | 15.3 |
| BASELINES Grasslands E/W, same four units | 4 | 8 | 5.6 |
| Preta wave A mirror cells (`cnn-mir-preta-<b>-dhs__9401`) + new-zone arm on Downtown | 5 | 12 | 6.7 |
| Downtown `cover_requires_los` specialists (Trebuchet, Hunchback, UrbanMech) + new-zone arm (Trebuchet, Hunchback) | 3 | 10 | 2.7 |
| Hunchback Downtown time cost (`cnn-hbk-downtown-tc{00,02,03,05}__940{1,2}`), both zone arms | 8 | 32 | 2.3 |
| UrbanMech finite-ammo cells (`cnn-mir-urbie-<b>-ammo__9401`), 1 seed | 6 | 6 | 5.3 |
| UrbanMech pre-ammo Woodland policy (`cnn-mir-urbie-woodland-reach__9401`; the UrbanMech retrain row asks for both Woodland policies) | 1 | 2 | 0.7 |
| **Total** | **59** | **136** | **56** |

Left out on purpose: the old Preta mirror cells (`cnn-mir-preta-*-reach`, single heat capacity; the
wave A cells replace the Preta row whatever they score, per the Preta entry) and the old UrbanMech
cells other than Woodland (the column is retrained in any case; BASELINES says so); the `board_pool`
policies (a pooled column is deferred, user decision 2026-11-20); the Preta Grasslands E/W and
UrbanMech E/W cells of the old recipe (superseded units).

### Workstation part: the time-cost scripted floors

`engage_value.py` is not a queue job kind, so the floors of the time-cost row run on the workstation,
from a clean worktree at `PASS_COMMIT`, 4 workers (~30–60 min for the nine checkpoints: time-cost games
are 6–8 rounds, the controls ~21). The tool loads the checkpoint's own config, so `--opp-starts all`
is the old zones, comparable with the entry's table; the six cul-de-sac starts are pinned either way.

```bash
git worktree add --detach <scratch>/wt-pass PASS_COMMIT && ln -s $PWD/runs <scratch>/wt-pass/runs
ln -s ~/projects/megamek <scratch>/megamek   # the configs' megamek_dir ../megamek, seen from the worktree
cd <scratch>/wt-pass        # run with the project venv's python so megamek_gym imports from the worktree
PY=$(cd ~/projects/megamek-gym && poetry env info -p)/bin/python
for CK in runs/cnn-hbk-downtown-tc*__940*/checkpoints/latest.pt \
          runs/cnn-mir-hbk-downtown-coverlos__9401__20261116_233823/checkpoints/latest.pt; do
  R=$(basename $(dirname $(dirname $CK)))
  $PY tools/analysis/engage_value.py --checkpoint $CK --opp-starts culdesac --games-per-start 200 \
      --arms policy hybrid walk:2 --workers 4 --out runs/engage_value/$R.pass.six.json
  $PY tools/analysis/engage_value.py --checkpoint $CK --opp-starts all --games-per-start 1000 \
      --arms policy hybrid walk --workers 4 --out runs/engage_value/$R.pass.all.json
done
```

(`engage_value.py` has no `--megamek-dir`; it uses the config's `../megamek`, hence the symlink.)

## Time estimate

*[Original design; the reduced pass is ~31 lane-h, ~4 h wall, see "Revision".]* **56 lane-hours on the box (band 39–78), about 7 h wall on 8 lanes (band 5–10 h)**; the six reply /
predicted-reply entries, the longest (~1.5–2.6 h each), are first in the file, so they do not form the
tail. Plus 0.5–1 h on the workstation for the floors.

How it was built: workstation seconds per game round measured at `9bb8f5a` from clean worktrees
(200-game evals, 50 for the reply layouts, 2 processes, startup subtracted): reach layout Preta vs
Hunchback 0.008, Preta mirror 0.015, Trebuchet 0.012, Hunchback 0.0035, Jenner 0.017, 32×17 boards
0.033 (Locust); oracle reply 0.043 and predicted reply 0.025. Against the box's commit `56d3c70`
the reach layout steps at the same speed (0.0080 vs 0.0081 s per round) and the oracle-reply layout
**1.43× slower per round** (0.030 → 0.043): the `054ebdd` plan search per candidate hex. Rounds per
game from each run's last two eval records + 1 (the leg-rule removal lets some games run on). The box
factor, box lane seconds per workstation second, is 6.5 from the eval-only box queues of 2026-11-13
and 2026-11-20 (Locust Grasslands 1.95 s per game on the box vs 0.40 here; oracle reply 4.8 vs 0.73);
evals that shared the box with training lanes ran up to 14× (wave A reach evals, 2.5 s per game), so
the band is wide. Unexplained, see friction below.

## Hypothesis and predictions

Indicative numbers measured while preparing (`9bb8f5a`, before the leg-rule change; 200 greedy games,
eval seed 1, the first 200 episodes of the recorded seed-1 stream; 50 for the reply layouts):

| Checkpoint | Recorded (seed 1, W %) | `9bb8f5a`, 200 games W / L / D % |
|---|---|---|
| `cnn-mir-treb-woodland-reach` | 83.6 | 71.5 / 22.0 / 6.5 |
| `cnn-mir-locust-grass-reach` | 82.1 | 69.0 / 27.5 / 3.5 |
| `cnn-mir-hbk-downtown-reach` (old zones) | 35.5 | 22.5 / 35.0 / 42.5 |
| `cnn-hbk-downtown-tc02__9401` (old zones) | 76.4 / 22.6 / 1.0 | 38.5 / 56.0 / 5.5 |
| `cnn-mir-preta-woodland-dhs` | 79.3 | 73.5 / 25.0 / 1.5 |
| `cnn-preta-hb-reach-dhs__9501` | 74.5 / 12.8 / 12.7 | 78.5 / 7.5 / 14.0 |
| `cnn-preta-hb-pred__9501` (50) | — | 86 / 0 / 14 |
| `cnn-preta-hb-reachreply__9501` (50) | — | 90 / 2 / 8 |

Predictions for the pass commit (these numbers are not results; the pass replaces them):

1. *[not measured: group removed in the revision; the attribution answers it]* **Most non-Preta cells move by more than 5 points, downward**: open-board Locust / Jenner /
   Trebuchet / Hunchback cells −8 to −20; at least 14 of the 20 main cells "moved" by the rule below.
   The frozen policies were trained on the old observation order and fire plan (each alone cost
   −4 to −14 on Woodland mirrors).
2. **Hunchback Downtown, time cost**: draws stay low (≤ 6 %) but wins fall far (38.5 above): the
   go-round survives, the level does not; losses become the large share. The margin over the scripted
   override may vanish because the fight itself changed. New zones lift the controls and the
   cover-off checkpoint most (+10 to +25 wins from fewer never-met draws, the zone row's prediction),
   the time-cost checkpoints little (≤ 3).
3. *[not measured except Woodland (staleness) and Downtown (zones): group reduced in the revision]* **Preta wave A mirror cells hold or move little** (within ±6 on the flat boards): trained on
   `367da2a`, closer to the pass sim than any other checkpoint.
4. **Wave-B gate still fires**: the wave A reach arm's three-seed draw share D ≥ 10 % (14 above);
   frozen oracle reply − frozen reach ≥ +5 wins.
5. The leg-rule removal itself moves cells by a few points either way (it removes losses and wins by
   a prone legged unit on both sides).

If prediction 1 holds, step (4) is close to a full retrain of the four units' columns; what the pass
then buys is the frozen-policy record per sim, the gate, the zone sizing and the time-cost reading —
see "Open decision" below.

## Decision rule

For each cell the **reference R** is the mean of the run's two most recent own-config eval records
written before the pass (for the Downtown cells that is the connected-deployment re-measure of
2026-11-16/20, e.g. Hunchback 35.5, not the 31.2 in the main table); the **measurement M** is the mean
of the pass's records under the **current protocol**: the new-zone arm where the zone changed, the
own-config arm everywhere else (they are the same zones there). Own-config minus R is the sim effect;
new-zone minus own-config is the zone effect; both are reported per cell.

*[Revision: the holds / moved branches below have nothing left to rule on; every BASELINES cell is
retrained. The staleness group is reported (sim effect = own-config − R) for the record and used by
the retrain's pathology guard, not ruled on here.]*

- **holds**: |M − R| ≤ 5 win points and |draw share change| ≤ 5 → no retrain on account of the sim;
  the cell is re-labelled with `PASS_COMMIT` (frozen, re-measured).
- **moved**: anything else → retrained in step (4) under the current defaults.
- Which checkpoint stands for a cell: the Preta row uses the wave A `dhs` checkpoints; Trebuchet and
  Hunchback Downtown use the `cover_requires_los` specialists (the current-recipe ones; their reach
  checkpoints are measured for continuity only); UrbanMech is **retrained in any case** (the cells
  were trained on rules known to differ; M is reported for sizing, against the finite-ammo records).
- **Wave-B gate** (Preta entry's rule, re-anchored): D = three-seed mean draw share of the wave A
  reach arm on the pass commit. D ≥ 10 % → wave B, both arms; D ≤ 6 % → the pairing is closed for
  the opponent-information line; in between → wave B's oracle arm only. Frozen oracle − frozen reach
  ≤ +3 wins is reported as evidence against wave B whatever D says (the director decides).
- **Time cost** (row "Time-cost checkpoints … (eval-only)"): the go-round holds if every time-cost
  checkpoint keeps draws ≤ 3 % (own zones) on both seeds; the margin over the override holds if the
  override's paired gain stays ≤ +3 on every time-cost checkpoint and the whole-cell win rate stays
  above the old specialist's `hybrid` floor re-measured on the same commit. The 74 % level is
  reported, not ruled on (predicted to move).
- **Zone change worth** (row "Frozen-policy evals … opponent zone changed"): new-zone − own-config
  per Downtown cell, 2 × 1000 each; confirmed for the Hunchback if +10 to +25 on the cover-off and
  `tc00` controls, light units within ±3.

## Dispatch (for the next agent, ~5 minutes)

1. Preconditions: the leg-rule removal is on master and reviewed; `git status` shows nobody's
   uncommitted sim edit you would deploy by accident (the push sends commits only, but check
   `git log` for in-flight work); `poetry run python box_status.py --brief` shows lanes idle, inbox
   empty, no FLAGS.
2. `PASS_COMMIT=$(git rev-parse --short HEAD)`; fill the **pass commit** field at the top of this
   entry, set Status to "running", flip the six BACKLOG rows to `running`, commit (docs only, so the
   sim at the deployed commit equals `PASS_COMMIT`'s).
3. `poetry run python train_queue.py configs/queue_scoreboard_pass.yaml --parallel 8 --dry-run`
   (136 commands, nothing created). No regeneration needed: the checkpoints do not change.
   *[Revision: 86 commands, 30 with `--config`.]*
4. Deploy: `git push box master`, then `ssh box 'cd megamek-gym && docker compose restart queue'`
   (runbook §1.4).
5. Drop the file: `scp configs/queue_scoreboard_pass.yaml box:megamek-gym/runs/queue_inbox/.30-scoreboard-pass.yaml`
   then `ssh box 'cd megamek-gym/runs/queue_inbox && mv .30-scoreboard-pass.yaml 30-scoreboard-pass.yaml'`.
6. `poetry run python box_watch.py --until-event` → `inbox: … -> active/` and the first `lane:` lines;
   record launch time and queue dir under Runs below.
7. On the workstation, the floors (section above) from a clean worktree at `PASS_COMMIT`.
8. Monitor per the runbook; close out with the rule above. Before regenerating any BASELINES table,
   `survey_table.py` needs the commit filter (friction 1): today it would average the pass's records
   with the old ones. *[Revision: the reduced pass regenerates no BASELINES table (its close-out
   reads the eval records directly), and the retrain's runs carry only one commit's records, so
   neither close-out needs the filter.]*
9. *[Revision]* Then dispatch the retrain behind it, same deployed commit, per its entry's
   "Dispatch" (inbox name `40-scoreboard-retrain.yaml`).

## Runs

(dispatch time, queue dir, then one line per finish)

- 2026-11-26 19:47 UTC: deployed `b4a9467` (sim = `1d3cb02`, docs-only commit on top), queue container restarted, `30-scoreboard-pass.yaml` active as `runs/queue__20261126_194749` (86 entries; dry run 86 commands); 8 lanes started on the three oracle-reply, three predicted-reply and the two Locust Grasslands staleness evals. Workstation floors: `engage_value.py` from a clean worktree at `1d3cb02`, 5 workers, outputs `runs/engage_value/<run>.pass.{six,all}.json`.
- 2026-11-26 20:03 UTC: floors done (9 checkpoints × six / all, 14 min, no failure). Old zones, W / L / D %, at `1d3cb02` (vs `56d3c70`): scripted `walk` whole cell 40.2 / 55.2 / 4.6 (53.2 / 45.5 / 1.3), `walk:2` on the six cul-de-sac starts 42.1 / 54.2 / 3.8 (55.4 / 43.6 / 1.0). Time-cost checkpoints, whole cell `policy`: tc02 39.7 / 41.3, tc03 39.0 / 43.5, tc05 42.0 / 42.1 wins (all 72–78 before), draws 2.8–3.9 %; `hybrid` − `policy` paired −1.0 to +0.4. Controls (`policy`, whole cell): tc00 25.2 / 17.7 wins with 32.8 / 45.8 % draws, `cover_requires_los` 30.9 wins / 32.7 % draws; their `hybrid` arm now draws 21–25 % (whole cell) and 53–55 % (six starts) where it drew ≤ 2 % at `56d3c70` (standoff street distance 5.9 vs 1.5): the override no longer closes in. Read in the close-out.

- 2026-11-27 (UTC) ~02:36: queue finished, 86 / 86 `success`, exit 0 (`runs/queue__20261126_194749/queue_state.yaml`); ~6 h 49 wall against the ~4 h estimate (band 3–6 h): the eval lanes ran torch's 16-thread default pool (fixed afterwards, `97b7d4c` / `632bfc5`, [training efficiency](2026-11-26-training-efficiency.md)).

## Results

**Which sim these are records of.** Every number below is a frozen checkpoint on sim `1d3cb02`.
After the pass was dispatched the user chose to retrain on current master, sim **`632bfc5`**, two
merges further (Princess ranks Java's own candidate paths, `8a7b629`; pilot damage and
consciousness, aimed shots at an immobile mek, one base piloting roll, game end in the END phase,
`58e891a`; the ultra-rough 2 MP hex, `b869ead`). The [scoreboard retrain](2026-11-25-scoreboard-retrain.md)
re-runs the staleness group on its own sim; this pass is the "before" on an older sim, not a
same-sim reference. Each conclusion says whether it still informs anything on `632bfc5`.

**Record check (the close-out check of "Design").** 86 records carry the label prefix
`scoreboard pass 2026-11`; all 86 have `git.megamek_gym.commit` = `b4a9467` (the deployed
docs-only head) and `dirty: false`, and `git diff 1d3cb02..b4a9467 -- megamek_gym/` is empty. No
record excluded. 1000 greedy games per record; eval seed 1 and 2 = the recorded streams. Collected
by a scratch reader over `runs/*/evals/*.json` (the `survey_table.py` filter of friction 1 was not
needed: the records are read directly).

**Reference R** = mean of the run's two most recent own-config records before the pass (W / L / D %).
For the Hunchback and Trebuchet Downtown reach / `cover_requires_los` cells that is the 2026-11-16/17
connected-deployment re-measure (sim `54e98cd`); the Jenner and Locust Downtown cells have no
re-measure, so their R is the 2026-11-13 survey (`cc0c0bd`); the Preta `dhs` and time-cost cells
`56d3c70` (box sim `367da2a`); the frozen reach / reply arms 2026-11-10/21 (pre-heat-fix sims).
"own" = own config (old zones), "new" = `--config` (default zones); win % per eval seed, then the
two-seed mean W / L / D.

### Downtown zone arms (2 × 1000 per arm)

| Checkpoint | R | own s1 / s2 W | own W / L / D | new s1 / s2 W | new W / L / D | sim effect own − R | zone effect new − own | ΔD new − own |
|---|---|---|---|---|---|---|---|---|
| `cnn-mir-hbk-downtown-reach__9401` (cover off) | 35.5 / 24.8 / 39.6 | 22.7 / 22.7 | 22.7 / 40.8 / 36.5 | 29.7 / 28.3 | 29.0 / 57.0 / 14.0 | −12.8 | **+6.3** | −22.5 |
| `cnn-mir-hbk-downtown-coverlos__9401` | 40.8 / 22.9 / 36.3 | 31.9 / 33.3 | 32.6 / 35.2 / 32.2 | 45.7 / 47.8 | 46.8 / 46.1 / 7.1 | −8.2 | +14.2 | −25.1 |
| `cnn-mir-treb-downtown-reach__9401` | 52.6 / 20.9 / 26.5 | 29.7 / 31.6 | 30.6 / 41.1 / 28.2 | 41.5 / 39.9 | 40.7 / 52.6 / 6.7 | −22.0 | +10.1 | −21.6 |
| `cnn-mir-treb-downtown-coverlos__9401` | 74.0 / 25.0 / 1.1 | 39.1 / 40.2 | 39.7 / 55.1 / 5.2 | 35.1 / 37.3 | 36.2 / 58.2 / 5.6 | −34.3 | −3.5 | +0.3 |
| `cnn-mir-preta-downtown-dhs__9401` | 70.1 / 23.8 / 6.2 | 26.3 / 24.9 | 25.6 / 68.9 / 5.5 | 25.1 / 25.5 | 25.3 / 69.7 / 5.0 | −44.5 | −0.3 | −0.5 |
| `cnn-mir-jenner-downtown-reach__9401` | 75.0 / 22.9 / 2.0 | 35.5 / 36.0 | 35.8 / 61.8 / 2.5 | 35.3 / 35.4 | 35.3 / 62.0 / 2.6 | −39.2 | **−0.4** | +0.1 |
| `cnn-mir-locust-downtown-reach__9401` | 76.4 / 10.3 / 13.3 | 23.0 / 21.9 | 22.4 / 75.2 / 2.3 | 22.5 / 20.7 | 21.6 / 76.0 / 2.4 | −54.0 | **−0.8** | +0.1 |

### Hunchback Downtown time cost (2 × 1000 per arm)

| Checkpoint | R | own s1 / s2 W | own W / L / D | own D s1 / s2 | new s1 / s2 W | new W / L / D | own − R | new − own |
|---|---|---|---|---|---|---|---|---|
| `tc00__9401` (control) | 50.4 / 17.2 / 32.4 | 21.6 / 21.5 | 21.6 / 46.3 / 32.2 | 32.1 / 32.2 | 29.0 / 32.6 | 30.8 / 62.5 / 6.7 | −28.9 | **+9.2** |
| `tc00__9402` (control) | 54.1 / 14.5 / 31.4 | 17.4 / 19.0 | 18.2 / 36.5 / 45.4 | 44.2 / 46.5 | 24.4 / 24.8 | 24.6 / 48.2 / 27.1 | −36.0 | **+6.4** |
| `tc02__9401` | 76.4 / 22.6 / 1.0 | 39.3 / 39.2 | 39.2 / 57.4 / 3.4 | 3.5 / 3.3 | 38.6 / 41.7 | 40.2 / 56.8 / 3.1 | −37.2 | +0.9 |
| `tc02__9402` | 75.1 / 24.4 / 0.6 | 39.6 / 41.3 | 40.5 / 55.0 / 4.5 | 4.1 / 4.9 | 41.0 / 41.2 | 41.1 / 55.2 / 3.8 | −34.6 | +0.6 |
| `tc03__9401` | 72.7 / 26.2 / 1.1 | 37.0 / 37.9 | 37.5 / 59.8 / 2.8 | 2.7 / 2.8 | 40.4 / 42.4 | 41.4 / 55.2 / 3.4 | −35.2 | +3.9 |
| `tc03__9402` | 75.7 / 23.5 / 0.9 | 44.1 / 41.8 | 43.0 / 53.9 / 3.2 | 2.7 / 3.7 | 42.0 / 42.3 | 42.1 / 54.9 / 3.0 | −32.7 | −0.8 |
| `tc05__9401` | 71.7 / 27.2 / 1.1 | 40.2 / 38.2 | 39.2 / 57.3 / 3.5 | 3.4 / 3.5 | 42.1 / 41.4 | 41.8 / 55.4 / 2.9 | −32.5 | +2.5 |
| `tc05__9402` | 73.7 / 25.2 / 1.1 | 40.8 / 38.5 | 39.6 / 57.2 / 3.1 | 2.8 / 3.4 | 42.5 / 41.5 | 42.0 / 54.9 / 3.1 | −34.0 | +2.4 |

Mean game length: time-cost checkpoints 6.4–8.0 rounds (own zones), controls 22.5–28.1.

Scripted floors (`engage_value.py`, workstation, clean worktree at `1d3cb02`, old zones, 1000 games
whole cell / 200 per cul-de-sac start; seeds of the tool, not of `eval.py`), W / L / D %:

| Checkpoint | `policy` whole cell | `hybrid` whole cell | `hybrid` − `policy` W | `policy` six starts | `hybrid` six starts |
|---|---|---|---|---|---|
| `tc00__9401` | 25.2 / 42.0 / 32.8 | 29.2 / 49.8 / 21.0 | +4.0 | 6.2 / 11.8 / 82.0 | 18.8 / 28.2 / 52.9 |
| `tc00__9402` | 17.7 / 36.5 / 45.8 | 27.0 / 48.2 / 24.8 | +9.3 | 4.8 / 10.7 / 84.6 | 15.8 / 31.2 / 53.0 |
| `tc02__9401` | 39.7 / 56.9 / 3.4 | 38.7 / 58.2 / 3.1 | −1.0 | 35.1 / 62.7 / 2.2 | 35.3 / 62.6 / 2.1 |
| `tc02__9402` | 41.3 / 54.8 / 3.9 | 41.5 / 54.9 / 3.6 | +0.2 | 38.3 / 59.1 / 2.6 | 37.6 / 60.1 / 2.3 |
| `tc03__9401` | 39.0 / 57.5 / 3.5 | 39.3 / 57.4 / 3.3 | +0.3 | 41.9 / 54.4 / 3.7 | 41.6 / 54.9 / 3.5 |
| `tc03__9402` | 43.5 / 53.3 / 3.2 | 43.2 / 53.5 / 3.3 | −0.3 | 40.0 / 56.7 / 3.3 | 40.1 / 56.8 / 3.1 |
| `tc05__9401` | 42.0 / 54.8 / 3.2 | 42.0 / 54.8 / 3.2 | 0.0 | 40.2 / 54.8 / 5.0 | 41.5 / 54.1 / 4.4 |
| `tc05__9402` | 42.1 / 55.1 / 2.8 | 42.5 / 54.7 / 2.8 | +0.4 | 39.2 / 56.9 / 3.9 | 39.7 / 56.6 / 3.8 |
| `cnn-mir-hbk-downtown-coverlos__9401` (old specialist) | 30.9 / 36.4 / 32.7 | **36.8** / 42.7 / 20.5 | +5.9 | 9.4 / 9.3 / 81.2 | 19.4 / 26.0 / 54.6 |
| scripted `walk` (whole cell) / `walk:2` (six) | **40.2** / 55.2 / 4.6 | | | 42.1 / 54.2 / 3.8 | |

At `56d3c70` the same tool read: scripted `walk` 53.2 / 45.5 / 1.3, time-cost `policy` 72–78 wins,
the controls' `hybrid` ≤ 2 % draws (street distance at the standoff 1.5; now 5.0–6.4: the override
no longer closes in).

### Preta vs Hunchback (wave-B gate)

| Group | Checkpoint | s1 W / L / D | s2 W / L / D | R (W / D) |
|---|---|---|---|---|
| wave A reach (`dhs`) | `cnn-preta-hb-reach-dhs__9501` | 72.7 / 12.0 / 15.3 | 73.0 / 10.0 / 17.0 | 74.5 / 12.7 |
| | `__9502` | 70.2 / 9.9 / 19.9 | 70.9 / 9.2 / 19.9 | 76.8 / 13.2 |
| | `__9503` | 74.5 / 10.5 / 15.0 | 73.8 / 10.3 / 15.9 | 75.8 / 12.5 |
| frozen reach | `cnn-preta-hb-reach__9501` | 55.0 / 4.7 / 40.3 | 60.0 / 4.2 / 35.8 | 43.4 / 48.7 |
| | `__9502` | 56.0 / 4.2 / 39.8 | 56.4 / 3.2 / 40.4 | 41.4 / 48.3 |
| | `__9503` | 60.5 / 4.7 / 34.8 | 55.2 / 4.1 / 40.7 | 43.3 / 48.5 |
| frozen oracle reply | `cnn-preta-hb-reachreply__9501` / `9502` / `9503` | 92.2 / 3.0 / 4.8 · 89.9 / 3.2 / 6.9 · 90.0 / 3.3 / 6.7 | — | 54.9 · 56.8 · 56.5 |
| frozen predicted reply | `cnn-preta-hb-pred__9501` / `9502` / `9503` | 85.4 / 3.5 / 11.1 · 86.5 / 3.8 / 9.7 · 84.1 / 4.3 / 11.6 | — | 50.5 · 51.2 · 50.3 |

Wave A reach, three-seed means: **W 72.5, L 10.3, D 17.2 %** (R 75.7 / 11.5 / 12.8). Seed 1 only,
three checkpoints each: frozen reach 57.2, predicted reply 85.3, oracle reply 90.7 wins. (The frozen
reply arms' R predates the heat-sink fix; on the corrected sim of 2026-11-24 the same policies read
reach 73.3 / predicted 82.0 / oracle 86.5, [Preta double heat sinks](2026-11-24-preta-double-heat-sinks.md).)

### Staleness record (own config, 2 × 1000)

| Checkpoint | R | s1 / s2 W | W / L / D | own − R | attribution at `9b3b5e3`, first 200 of seed 1 | pass, the same 200 episodes |
|---|---|---|---|---|---|---|
| `cnn-mir-treb-woodland-reach__9401` | 82.7 / 16.9 / 0.4 | 55.7 / 53.3 | 54.5 / 43.2 / 2.4 | −28.2 | 67.0 / 25.5 / 7.5 | 53.5 / 44.0 / 2.5 |
| `cnn-mir-hbk-woodland-reach__9401` | 75.5 / 23.5 / 0.9 | 63.2 / 61.5 | 62.4 / 35.6 / 2.0 | −13.1 | — | 65.5 / 33.5 / 1.0 |
| `cnn-mir-locust-grass-reach__9401` | 81.5 / 17.7 / 0.8 | 26.5 / 26.6 | 26.6 / 71.7 / 1.8 | −55.0 | 69.0 / 27.5 / 3.5 | 26.0 / 72.0 / 2.0 |
| `cnn-mir-preta-woodland-dhs__9401` | 80.1 / 19.2 / 0.7 | 40.0 / 36.3 | 38.1 / 61.1 / 0.8 | −41.9 | 70.5 / 26.5 / 3.0 | 44.0 / 55.0 / 1.0 |
| (`cnn-mir-hbk-downtown-reach__9401`, old zones) | | | | | 22.5 / 35.0 / 42.5 | 26.5 / 38.0 / 35.5 |
| (`cnn-hbk-downtown-tc02__9401`, old zones) | | | | | 38.5 / 56.0 / 5.5 | 39.0 / 59.0 / 2.0 |

Between `9b3b5e3` and `1d3cb02`, on identical episode seeds: Trebuchet Woodland −13.5, Locust
Grasslands −43.0, Preta Woodland −26.5, the two Hunchback Downtown checkpoints +4.0 / +0.5. Not
attributed. The sim commits in that range are the leg-rule removal (`92b0685`) and the Princess
ports: melee level rules (`15e7c41`), the tie-break (`33eb912`), physical terms of the path score
(`7d161bc`), physical-attack choice (`37b2c17`), hexes moved (`eb5714a`) and their review fixes.
All of them are pinned against Java.

### Spot checks against the raw records

Read by hand from the `summary` blocks of the JSON files (wins / losses / draws of 1000):
`cnn-preta-hb-reach-dhs__9501…/evals/eval_20261126_235717.json` (seed 2: 730 / 100 / 170 → 73.0 /
10.0 / 17.0, as in the table); the 200-episode slices above were counted from the `episodes` lists
of the seed-1 records (e.g. `cnn-mir-locust-grass-reach…/evals/eval_20261126_203454.json`). All 86
records' commit and `dirty` fields were checked by script.

## Conclusion

**Verdict: mixed. Wave-B gate fired; zone worth on the Hunchback below its band; time-cost
go-round fails its pre-registered ≤ 3 % draw bar narrowly. All of it is on sim `1d3cb02`.** Every
frozen checkpoint lost 8–55 win points against its reference. The one exception is the Preta vs
Hunchback group, which holds or rises.

Branches of the decision rule that fired:

- **Wave-B gate: D = 17.2 % ≥ 10 % → "wave B, both arms".** Frozen oracle − frozen reach = +33.5
  wins (seed 1), far above the +3 "evidence against". Prediction 4 confirmed. *On `632bfc5`:* this
  does not decide anything. The retrain's rule re-anchors the gate on its own retrained reach arm,
  and that D decides wherever it differs from this one. This reading only says the gate did not
  close on the way from `367da2a` to `1d3cb02`: wave A's draws went *up*, 12.8 → 17.2 %.
- **Time cost, go-round: does not hold by the rule.** The bar was "every time-cost checkpoint keeps
  draws ≤ 3 % (own zones) on both seeds", and 8 of the 12 time-cost records are above it (2.7–4.9 %,
  max `tc02__9402` seed 2). The behaviour survives in substance: draws stay 3–5 % against 32–46 %
  for the controls, and games last 6–8 rounds against 22–28. But the bar was pre-registered at 3 %
  and is not met. **Margin over the override: holds by the rule.** `hybrid` − `policy` is −1.0 to
  +0.4 on every time-cost checkpoint (≤ +3), and whole-cell wins of 39.0–43.5 are above the old
  specialist's `hybrid` floor (36.8). The rule did not anticipate what a scripted
  walk-at-the-enemy now does: it scores 40.2, level with the time-cost policies, where they used to
  beat it by ~20 points (72–78 vs 53.2 at `56d3c70`). The learned policies' edge over a plain walk
  has gone. The 74 % level is now 37–44 own zones (reported, predicted to move: it did). *On
  `632bfc5`:* the retrain's `time_cost` rule cites these numbers as the older sim's in its middle
  band only. The `time_cost` recipe row stays undecided until the retrain's two Hunchback Downtown
  controls are read.
- **Zone worth: Hunchback not confirmed (below the +10 to +25 band); light units confirmed (within
  ±3).** New − own: cover-off reach +6.3, `tc00` +9.2 / +6.4, the `cover_requires_los` specialist
  +14.2 (not named in the rule), Trebuchet reach +10.1 and `cover_requires_los` −3.5, Preta −0.3,
  Jenner −0.4, Locust −0.8, time-cost checkpoints −0.8 to +3.9. On the Hunchback the cut start hexes
  remove the never-met draws as predicted (−18 to −25 draw points). On this sim, though, most of
  those games turn into *losses* (+11 to +16 loss points), not wins: a frozen policy fitted to the
  old opponent loses most of the fights it is now given. *On `632bfc5`:* the zone lists are
  unchanged there (retrain entry, re-measured), so the draw removal should carry over. The win
  split is specific to stale policies on the older sim. The retrain trains on the new zones and
  answers the question for the recipe directly.
- **Staleness: reported, not ruled on.** Own − R: Trebuchet Woodland −28.2, Hunchback Woodland
  −13.1, Locust Grasslands −55.0, Preta Woodland −41.9. Most of it is past the attribution's
  `9b3b5e3` reading (the step table above), so prediction 5 ("the leg-rule removal moves cells by a
  few points") cannot be separated from the Princess ports in the same range. *On `632bfc5`:* the
  pathology guard of the retrain reads its own staleness group on the retrain sim (re-queued for
  that reason), not this one. What carries over is a warning: the sim's Princess got much harder for
  these frozen policies between `9b3b5e3` and `1d3cb02`, most for the Locust and the Preta. The
  retrain's prediction 1 (open-board cells within −10 of the 2026-11-13 column) assumes a retrained
  policy recovers most of that. Nothing measured here says whether it will.

Predictions: (1) not measured (group removed). (2) draws ≤ 6 % and wins fall far, losses the large
share: **confirmed**; new zones lift the controls +10 to +25: **missed** (+6.4 / +9.2; cover-off
+6.3); time-cost checkpoints ≤ 3: **missed on one** (`tc03__9401` +3.9, the other five −0.8 to
+2.5). (3) Preta mirror cells hold within ±6: **missed** (Woodland −41.9, Downtown −44.5). (4)
**confirmed**. (5) not separable.

BASELINES is left alone. The pass measured no scoreboard cell under the current recipe except the
Downtown frozen ones, those are stale policies on a superseded sim, and the new column comes from
the retrain on `632bfc5` (task instruction; the retrain entry's "Open decision"). The tables above
are the record of `1d3cb02`.

## Open decision

*Resolved by the revision and the retrain:* no pass cell enters BASELINES (above). The original
text follows.

How re-measured cells enter `BASELINES.md` is the user's call. Recommendation: do not overwrite the

How re-measured cells enter `BASELINES.md` is the user's call. Recommendation: do not overwrite the
2026-11-13 reach-on tables; add one dated block "frozen policies re-measured on sim `PASS_COMMIT`"
with every cell under the current protocol (new zones on Downtown, the current-recipe checkpoint per
cell as above), the old value and Δ beside it, and replace cells in it only by retrains on the same
commit (marked as retrained). If prediction 1 holds (most cells moved), the director may prefer to
skip straight to retraining the four units' columns; the BASELINES-cell group of this queue (63
entries, ~21 lane-h) could then be dropped and the rest (gate, zones, time cost, Preta) kept.
