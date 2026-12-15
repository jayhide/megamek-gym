# Experiment directions

Questions worth answering with training runs, eval-only arms or probes. Engineering work is in [../TODO.md](../TODO.md); what past experiments found is in [SUMMARY.md](SUMMARY.md) and the [index](README.md).

Rules: at most three lines per direction (ID, question, why, cheapest next step and its cost, links). *Ready* is ordered within each theme, holds at most ~10 and is what the director picks from. **When a direction is run, delete its line**: the experiment entry is the record, and follow-ups come back as new lines (each must name its next step). Rejected ideas go to SUMMARY.md so they are not proposed again. `B-n` links point into the frozen pre-2026-12-14 backlog archive.

## Ready

### Melee

- **D-001** UrbanMech disarmed standoff: who keeps distance, would a kick end it: 59-71 % of UrbanMech open-board cap draws are in-sight with no weapon that reaches for 120 rounds. *Next:* Viewer replays of S-idle seeds in runs/analysis/cap80_1204; eval-only ~1 h. [2026-12-04](2026-12-04-scoreboard-cap80.md) [B-371](BACKLOG-archive.md#b-371)

### Reply channels

- **D-002** Known-reply breadth: kzero vs reach on 5 more cells: kzero reproduced pred's gain on Preta / Hunchback Desert; breadth decides known-reply as default. *Next:* Dispatch prepared queue_known_reply_breadth_1209.yaml; box ~103 lane-h, ~14 h wall. [2026-12-09](2026-12-09-known-reply-breadth.md) [B-398](BACKLOG-archive.md#b-398)

### Firing control

- **D-003** Ammunition rule hold_ammo on the Locust (eval-only): hold_ammo changes the Locust's plan in 32-75% of firing phases and was never played. *Next:* fire_variants.py --variants princess,hold_ammo, five Locust cells, 500 paired games, ~20 min. [2026-11-28](2026-11-28-heat-tolerance-all-units.md) [B-130](BACKLOG-archive.md#b-130)

### Reward

- **D-004** Trebuchet approach under no-contact cost (scripted pace, eval-only): Tests whether the rushed approach is the lever of the Trebuchet tax (first sight 3.15 -> 1.77). *Next:* Frozen nc01 with early rounds held to sbrep pace, seeds 1-1000; workstation ~1 h. [2026-12-09](2026-12-09-no-contact-cost.md) [B-403](BACKLOG-archive.md#b-403)
- **D-005** Trebuchet Desert reading spread under no-contact cost: Rule reading -8.8 W-L vs box evals -1.6; tax size decides whether the 0.1 guard fails. *Next:* Third 1000-game loss_anatomy run of sbrep / nc01 / nc02; ~10 min. [2026-12-09](2026-12-09-no-contact-cost.md) [B-404](BACKLOG-archive.md#b-404)

### Scoreboard

- **D-006** Draw-slope screen to pick cells for a longer budget: Win slope did not predict 6M gains (rho 0.10); Locust Desert's falling draw share did. *Next:* Read sb1202 / sb1130 event files for draw slope <= -0.1/M; no training, < 1 h. [2026-12-04](2026-12-04-budget-6m.md) [B-376](BACKLOG-archive.md#b-376)

## Candidate

### Standoffs and draws

- **D-007** Trebuchet disengagement value with a reach-based mask: Current-hex mask cut out-of-sight rounds only 28 %; ~3-point value unresolved. *Next:* Extend disengage_value.py to mask vs enemy reach LOS, seeds 1-1000; < 1 h. [2026-12-08](2026-12-08-disengage-value.md) [B-406](BACKLOG-archive.md#b-406)

### Reply channels

- **D-008** Oracle column on the seeded trainer (Preta / Hunchback Desert): kzero-to-oracle gap (1.6 / 6.6) is read across deploys, pre-seeding-fix. *Next:* 4 reachreply runs on current deploy; can ride with B-398's file; ~40-60 lane-h. [2026-12-08](2026-12-08-known-reply.md) [B-399](BACKLOG-archive.md#b-399)

### Firing control

- **D-009** Powered firing search: per-state plan choice vs fixed rule: 12-rollout search could not resolve +3 (SE 4-5); decides scalar heat action vs full firing action space. *Next:* 48-rollout search + re-score, Jenner / Hunchback mirrors, 200 games, ~4-6 h workstation. [2026-11-25](2026-11-25-firing-headroom.md) [B-128](BACKLOG-archive.md#b-128)

### Observation

- **D-010** Add missing state features: ammo, shutdown, enemy move state, per-dest TMM: obs hides dry bins, shutdown, enemy move state on moves-second rounds, per-dest hexes moved and jump-vs-walk risk. *Next:* one obs-layout bump as an arm vs the current recipe on ammo-limited pairings; box runs. [B-177](BACKLOG-archive.md#b-177)
- **D-011** Pilot hits and unconscious flag per unit in the observation: pilot state is unseen game state since pilot damage (unconscious enemy stands still, -4 to hit); opponent-agnostic rules fact. *Next:* arm vs next BASELINES column on Preta mirror (2.6 pilot hits/game); retrain needed. [B-196](BACKLOG-archive.md#b-196)

### Reward

- **D-012** Value knockdowns in the reward (expected falls caused minus risked): damage term ignores the strategic value of a fall; kicked units fail ~28-30%; relevant to the melee roadmap step. *Next:* size from stored games: win-share change after a fall vs matched no-fall rounds; 1-2 h, no training. [B-195](BACKLOG-archive.md#b-195)
- **D-013** No-contact cost with a k=3 grace period: nc01 solves Desert standoffs but taxes Trebuchet (-8.8 W-L) via a rushed approach. *Next:* Build contact-counter feature, then nc01+k=3 on 4 Desert cells x 2 seeds; box ~25 lane-h. [2026-12-09](2026-12-09-no-contact-cost.md) [B-402](BACKLOG-archive.md#b-402)

### PPO and architecture

- **D-014** Feed base features to dest_head and widen the CNN receptive field: dest_head never sees the 187 base features (armor, heat, round/cap) and has a 7x7 field; destination is where oracle regret sits. *Next:* config-flagged FiLM/broadcast of base + dilated/global block; A/B 2 seeds on 2-3 cells; ~1 day code + box runs. [B-174](BACKLOG-archive.md#b-174)
- **D-015** Anneal ent_coef over training (0.05 -> 0.005): 3M runs end at 1.75-2.9 nats entropy; ent term dwarfs pg loss; on-policy targets value noisy play (sampled vs greedy gap). *Next:* add opt-in ent_coef_end linear anneal; A/B 2-3 seeds judged by greedy eval; small code + box runs. [B-176](BACKLOG-archive.md#b-176)

## Parked

### Standoffs and draws

- **D-016** UrbanMech Downtown: what engaging is worth under finite ammo: Decided whether to copy the time-cost arm to the UrbanMech. *Next:* engage_value.py on a current-sim UrbanMech Downtown specialist, minutes. [2026-11-24](2026-11-24-engage-value.md) [B-68](BACKLOG-archive.md#b-68)
- **D-017** Where reach-arm Preta vs Hunchback no-contact cap draws park: 50 of reach's 234 cap-40 draws are hidden standoffs (26 still drawn at 160) vs 8 / 2 in pred / oracle arms. *Next:* Viewer replays of runs/analysis/arm_loss_1204 reach cap-draw seeds, positions per round; workstation ~1 h. [2026-12-03](2026-12-03-preta-arm-loss-and-cap.md) [B-329](BACKLOG-archive.md#b-329)
- **D-018** Desert go-round value re-read with fire control / melee: Go-round to parked Princess loses in the exchange (hybrid > latch, decided win share 50-61 %). *Next:* engage_value.py hybrid arms on first fire / melee checkpoints; ~25 min. [2026-12-04](2026-12-04-desert-engage-value.md) [B-367](BACKLOG-archive.md#b-367)

### Firing control

- **D-019** Jenner co-trained with RL-side cool heat rule: Frozen Jenner movers gain +3.7 from cool; co-training predicted +3 to +8. *Next:* RL-side heat switch + five 3M Jenner runs, ~30 lane-h. [2026-11-28](2026-11-28-heat-tolerance-all-units.md) [B-129](BACKLOG-archive.md#b-129)

### Observation

- **D-020** Ablate static terrain channels (0-6, 29): Old wrapper-era hint (+2.8 Desert) that static channels may be noise; recipe and sim have changed since. *Next:* Eval-free: one training arm with channels zeroed on Desert + Woodland, ~2 runs. [B-2](BACKLOG-archive.md#b-2)

### Diagnostics

- **D-021** First-mover counterfactual with the reply oracle: Moves-first exposure not separable from stored records; this bounds a positioning lever. *Next:* Oracle-reply scoring of top-k hexes on frozen checkpoints; a few hours. [2026-12-04](2026-12-04-exposure-readings.md) [B-377](BACKLOG-archive.md#b-377)
- **D-022** Preta left-side facing: layout or Desert ridge?: Preta Desert 6M turns its left side by choice (0.92), not seen in other Desert cells. *Next:* weapon_loss.py + facing.py on Preta Woodland sb1202 vs b6m; ~15 min. [2026-12-08](2026-12-08-arm-protection-6m.md) [2026-12-08](2026-12-08-preta-desert-arm-exposure.md) [B-412](BACKLOG-archive.md#b-412)

### Boards and generalization

- **D-023** What decides the pool's Downtown standoff (seed vs training deployment): 6M Trebuchet pool seeds split 69.2 vs 48.9 on Downtown; decides whether a pooled Downtown cell is trustworthy on one seed. *Next:* mirror_draw_diagnosis.py on both 6M checkpoints, no training, ~1 h. [2026-11-18](2026-11-18-pool-vs-budget.md) [B-37](BACKLOG-archive.md#b-37)
- **D-024** board_pool as a BASELINES column: 6M pool within 1-4 pts of 6M specialists at 1/4 the per-board steps (two seeds). *Next:* 6 units x 4 boards at 6M, ~6 lanes x 14-19 h. [2026-11-18](2026-11-18-pool-vs-budget.md) [B-39](BACKLOG-archive.md#b-39)
