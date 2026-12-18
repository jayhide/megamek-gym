# Experiment directions

Questions worth answering with training runs, eval-only arms or probes. Engineering work is in [../TODO.md](../TODO.md); what past experiments found is in [SUMMARY.md](SUMMARY.md) and the [index](README.md).

Rules: at most three lines per direction (ID, question, why, cheapest next step and its cost, links). *Ready* is ordered within each theme, holds at most ~10 and is what the director picks from. **When a direction is run, delete its line**: the experiment entry is the record, and follow-ups come back as new lines (each must name its next step). Rejected ideas go to SUMMARY.md so they are not proposed again. `B-n` links point into the frozen pre-2026-12-14 backlog archive.

## Ready

### Melee


### Reply channels


### Firing control


### Reward


### Scoreboard

- **D-036** Batch scoreboard retrain on the upstream sim (user 2026-12-18: right after D-035): 78 runs at 3M, every standing cell x 2 seeds (Downtown and the asymmetric pairings included), the decided recipe. *Next:* `batch_retrain_configs.py --penalty <D-035> --planes <D-010> --split <none|board|ew|seed>`, deploy, inbox `99zj-`; 755 lane-h, ~96 h on 8 lanes (prepared: `configs/queue_batch_retrain_1218.yaml`, [entry](2026-12-18-batch-retrain.md))


## Candidate

### Standoffs and draws

- **D-035** nc / grace tie-break on the one hiding cell: with known reply the Preta does not hide (s 4.0), so only the UrbanMech Desert informs it; 3M grace − nc +1.13, SE 2.9. *Next:* UrbanMech Desert `ctl` ×2, `nc` ×3, `grace` ×3 at 3M; 28 lane-h, 3.6 h on the box. (prepared: `configs/queue_hiding_tiebreak_1218.yaml`, [2026-12-18](2026-12-18-urbie-hiding-tiebreak.md)) [check](2026-12-18-preta-desert-hiding-check.md)
- **D-007** Trebuchet disengagement value with a reach-based mask: Current-hex mask cut out-of-sight rounds only 28 %; ~3-point value unresolved. *Next:* Extend disengage_value.py to mask vs enemy reach LOS, seeds 1-1000; < 1 h. [2026-12-08](2026-12-08-disengage-value.md) [B-406](BACKLOG-archive.md#b-406)

### Scoreboard

- **D-037** Old recipe on the new sim: eval-only pass of the `sb1202` / `sb1130` / `sb1125` checkpoints on the deploy head, to split each cell's change at the retrain (D-036) into sim and recipe. *Next:* 2 x 1,000 greedy evals per checkpoint (~75 checkpoints) through the box inbox; ~20 lane-h. [entry](2026-12-18-batch-retrain.md)

### Reply channels

- **D-008** Oracle column on the seeded trainer (Preta / Hunchback Desert): kzero-to-oracle gap (1.6 / 6.6) is read across deploys, pre-seeding-fix. *Next:* 4 reachreply runs on current deploy; ~40-60 lane-h. [2026-12-08](2026-12-08-known-reply.md) [B-399](BACKLOG-archive.md#b-399)

### Firing control

- **D-031** Missile damage in the reward once the agent picks weapons: the reward counts full racks (SRM 6: 12 points, 8 on an average hit); harmless while only movement is learned, it would overvalue missiles in weapon choice. *Next:* static vs expected as an A/B in the first firing-control file. [2026-12-16](2026-12-16-expected-weapon-damage.md)
- **D-009** Powered firing search: per-state plan choice vs fixed rule: 12-rollout search could not resolve +3 (SE 4-5); decides scalar heat action vs full firing action space. *Next:* 48-rollout search + re-score, Jenner / Hunchback mirrors, 200 games, ~4-6 h workstation. [2026-11-25](2026-11-25-firing-headroom.md) [B-128](BACKLOG-archive.md#b-128) (paused, partial reading: [2026-12-15](2026-12-15-powered-firing-search.md); Jenner 140 games to go)

### Observation

- **D-010** Unit-state and destination-move planes (`unit_state_channels`, `dest_move_channels`): obs hides dry weapons, immobile, the enemy's finished move and each destination's best TMM over its facings. *Next:* dispatch the prepared 2 x 2 factorial `configs/queue_unit_state_1217.yaml` (32 x 1M, ~63 lane-h) after merging `d010-state-block`. [entry](2026-12-17-unit-state-block.md)
- **D-011** Pilot hits and unconscious per unit in the observation: built as part of D-010's `unit_state_channels` (pilot hits / 6, immobile). *Next:* read with D-010's factorial; close with it. [entry](2026-12-17-unit-state-block.md)
- **D-032** Per-facing destination planes: `dest_move_channels` shows each hex's best TMM over its facings (facings disagree on 5-57 % of hexes) and nothing tells the facing head which facing gets it. *Next:* if D-010 adopts or mixes `dm`, one per-facing arm on Jenner Woodland x two seeds at 1M (~6 lane-h). [entry](2026-12-17-unit-state-block.md)
- **D-033** True odds for a prone start's moves: Java's price (the agent's input) leaves out the get-up, water-entry and run-with-damage rolls a stood-up mek makes (BF2: 3.6 % of prone 1.0 moves fall on the last two). *Next:* a sim-only priced-odds switch, one arm on a damaged-hip-heavy cell x two seeds at 1M. [entry](2026-12-17-t950-standup-roof.md)

### Reward

- **D-027** Enemy falls in the reward (A/B once learned melee trains): a fall costs its side 6-18 hp of W - L beyond its damage, own falls already charged 0.5 (10 hp), enemy falls 0; kicks mostly paid by damage within 3 rounds. *Next:* learned-melee arm with / without, 2 seeds, one light cell. [2026-12-15](2026-12-15-knockdown-value.md)
- **D-026** No-contact cost: charge the round-cap step by its real line of sight: the terminal step now carries it (`round_end`); ~c·γ^n per capped game (0.003 at cap 40). *Next:* Fold in as its own switch with the next no-contact arm. [2026-12-09](2026-12-09-no-contact-cost.md)

### PPO and architecture

- **D-014** Feed base features to dest_head and widen the CNN receptive field: dest_head never sees the 187 base features (armor, heat, round/cap) and has a 7x7 field; destination is where oracle regret sits. *Next:* config-flagged FiLM/broadcast of base + dilated/global block; A/B 2 seeds on 2-3 cells; ~1 day code + box runs. [B-174](BACKLOG-archive.md#b-174)

## Parked

### Standoffs and draws

- **D-016** UrbanMech Downtown: what engaging is worth under finite ammo: Decided whether to copy the time-cost arm to the UrbanMech. *Next:* engage_value.py on a current-sim UrbanMech Downtown specialist, minutes. [2026-11-24](2026-11-24-engage-value.md) [B-68](BACKLOG-archive.md#b-68)
- **D-017** Where reach-arm Preta vs Hunchback no-contact cap draws park: 50 of reach's 234 cap-40 draws are hidden standoffs (26 still drawn at 160) vs 8 / 2 in pred / oracle arms. *Next:* Viewer replays of runs/analysis/arm_loss_1204 reach cap-draw seeds, positions per round; workstation ~1 h. [2026-12-03](2026-12-03-preta-arm-loss-and-cap.md) [B-329](BACKLOG-archive.md#b-329)
- **D-018** Desert go-round value re-read with fire control / melee: Go-round to parked Princess loses in the exchange (hybrid > latch, decided win share 50-61 %). *Next:* engage_value.py hybrid arms on first fire / melee checkpoints; ~25 min. [2026-12-04](2026-12-04-desert-engage-value.md) [B-367](BACKLOG-archive.md#b-367)

### Firing control

- **D-019** Jenner co-trained with RL-side cool heat rule: Frozen Jenner movers gain +3.7 from cool; co-training predicted +3 to +8. *Next:* with firing control (user, 2026-12-16), where the agent can learn it. [2026-11-28](2026-11-28-heat-tolerance-all-units.md) [B-129](BACKLOG-archive.md#b-129)

### Observation

- **D-020** Ablate static terrain channels (0-6, 29): Old wrapper-era hint (+2.8 Desert) that static channels may be noise; recipe and sim have changed since. *Next:* Eval-free: one training arm with channels zeroed on Desert + Woodland, ~2 runs. [B-2](BACKLOG-archive.md#b-2)

### Diagnostics

- **D-021** First-mover counterfactual with the reply oracle: Moves-first exposure not separable from stored records; this bounds a positioning lever. *Next:* Oracle-reply scoring of top-k hexes on frozen checkpoints; a few hours. [2026-12-04](2026-12-04-exposure-readings.md) [B-377](BACKLOG-archive.md#b-377)
- **D-022** Preta left-side facing: layout or Desert ridge?: Preta Desert 6M turns its left side by choice (0.92), not seen in other Desert cells. *Next:* weapon_loss.py + facing.py on Preta Woodland sb1202 vs b6m; ~15 min. [2026-12-08](2026-12-08-arm-protection-6m.md) [2026-12-08](2026-12-08-preta-desert-arm-exposure.md) [B-412](BACKLOG-archive.md#b-412)

### Boards and generalization

- **D-023** What decides the pool's Downtown standoff (seed vs training deployment): 6M Trebuchet pool seeds split 69.2 vs 48.9 on Downtown; decides whether a pooled Downtown cell is trustworthy on one seed. *Next:* mirror_draw_diagnosis.py on both 6M checkpoints, no training, ~1 h. [2026-11-18](2026-11-18-pool-vs-budget.md) [B-37](BACKLOG-archive.md#b-37)
- **D-024** board_pool as a BASELINES column: 6M pool within 1-4 pts of 6M specialists at 1/4 the per-board steps (two seeds). *Next:* 6 units x 4 boards at 6M, ~6 lanes x 14-19 h. [2026-11-18](2026-11-18-pool-vs-budget.md) [B-39](BACKLOG-archive.md#b-39)
