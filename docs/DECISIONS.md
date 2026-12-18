# Decisions

Decisions the user has made that constrain future work. One dated line each, newest first, with a link to where the reasoning lives. Append only: when a decision is reversed, add the new line and mark the old one *(superseded YYYY-MM-DD)*. Decisions still waiting on the user are in [STATE.md](STATE.md), not here.

| Date | Decision | Detail |
|---|---|---|
| 2026-12-18 | The batch retrain goes on the box as soon as the UrbanMech penalty tie-break (D-035) is done | [STATE](STATE.md) |
| 2026-12-18 | The retrain's hiding penalty (`no_contact_cost` constant, with `no_contact_grace`, or none) is whatever the D-035 tie-break's committed rule picks; no further question to the user | [entry](experiments/2026-12-18-urbie-hiding-tiebreak.md) |
| 2026-12-18 | Known reply (zero fill) is in the retrain recipe; it stays a config flag, so faster experiments can run without it (settles T-260 and the 2026-12-16 conditional line) | [entry](experiments/2026-12-16-known-reply-new-princess.md) |
| 2026-12-18 | A prone unit's choice to stay down (T-146): measure first; the user expects to add it as an action option | [TODO](TODO.md) |
| 2026-12-18 | Cleaning up leftover worktrees and branches is the director's: no need to ask | — |
| 2026-12-16 | Follow Java wherever it does not cause a significant problem such as a performance hit; a difference is ported without asking, and comes to the user only with a measured cost. Settles T-012 (play the round out after a movement-phase kill) and T-361 (auto-wake off by default; the option stays, it is meant for a possible mode where AI-run mechs play without pilot mechanics) | [TODO](TODO.md) |
| 2026-12-16 | Close known test gaps first: T-581, T-070, T-073, T-012, T-720, T-084, T-098, T-097, T-083 lead *Now* | [TODO](TODO.md#now) |
| 2026-12-16 | A training detail that could matter is A/B tested on one or a few matchups instead of being brought as a question; short or parallel runs that explore new directions come before long ones | [D-030](experiments/DIRECTIONS.md) |
| 2026-12-16 | The batch retrain's recipe takes the linear entropy anneal (`ent_coef_end: 0.005`), no constant twin | [entry](experiments/2026-12-16-ent-anneal-new-princess.md) |
| 2026-12-16 | Known reply (zero fill) joins the retrain recipe **if D-028 agrees** on the new Princess | [entry](experiments/2026-12-16-known-reply-new-princess.md) |
| 2026-12-16 | Observation LOS / cover and the Cover reward follow Java's one-sided rule on divided lines, from the batch retrain on | [T-023](TODO.md) |
| 2026-12-16 | Depth-1 water leg cover becomes an agent input; the Jenner's cool heat rule waits for firing control; static weapon damage in the reward is measured (no training) before any change | [T-683](TODO.md), [D-019](experiments/DIRECTIONS.md), [entry](experiments/2026-12-16-expected-weapon-damage.md) |
| 2026-12-16 | Downtown opponent starts: leave out every start from which Java's Princess is shown to park, without the 0.3 margin between start groups (the rule exists to deal with that behaviour). The list is written after the re-measure on the sim with the bridge port | [T-400](TODO.md) |
| 2026-12-15 | At most one Fable agent at a time (was two): the usage window ran out with two running. With only Opus agents running, up to three at once | — |
| 2026-12-15 | Workstation resource plan phase 1 approved on its recommendations: 22 GB job budget with 6 GB reserved and no swap for jobs, unit suite default `-n 6`, a project hook denying `pkill -f` / `killall`, the memory-pressure reaper stays on, `.wslconfig` unchanged | [plan](workstation-resource-plan.md) |
| 2026-12-15 | Upstream MegaMek comes next, ahead of melee: finish and merge the code in flight, then bring the `../megamek` fork up to date, review upstream's changes and port them to the sim; all effort goes there | [survey](experiments/2026-12-15-upstream-megamek-survey.md) |
| 2026-12-15 | Held branches merge into master without waiting for a scoreboard retrain or asking: `retrain-batch` lands now; merges of reviewed work are the director's call | — |
| 2026-12-15 | The uncommitted learned-melee worktree no longer locks `game_combat.py`, `sim/env.py`, `config.py`, `agent.py`: work proceeds on master, the user reconciles the worktree when they return to it | — |
| 2026-12-14 | No full scoreboard retrain now (too time-expensive): the box goes to focused experiments that make progress in one specific area, each with its own control arm | — |
| 2026-12-14 | Dispatch the known-reply breadth queue on the box while its mirror is degraded, ahead of the disk swap | [entry](experiments/2026-12-09-known-reply-breadth.md) |
| 2026-12-06 | The Desert standoff is not a success: the model must not sit in a corner; the "Princess parked" label reports the standoff, it does not accept it | [entry](experiments/2026-12-06-desert-standoff-scope.md) |
| 2026-12-06 | BASELINES reports W − L in every cell and labels Desert Mountain 2 draws by their measured "Princess parked" share; recipe, incentives and round cap unchanged | [entry](experiments/2026-12-06-parked-draws-and-sw-corner.md) |
| 2026-12-06 | Downtown start (0,16) joins the Java-parking start list (UrbanMech opponent, south strip) | [entry](experiments/2026-12-06-parked-draws-and-sw-corner.md) |
| 2026-12-06 | Flat and hierarchical-MLP agents are removed; their old checkpoints need not load | [assessment](architecture-trim-assessment.md) |
| 2026-12-03 | Melee is a learned decision step after movement; automatic melee on Princess's rule (`rl_physical: princess`) is a comparison arm only, never the recipe | [design](melee-step-design.md) |
| 2026-12-01 | Melee before firing control (reverses the 2026-11-28 order of those two) | [entry](experiments/2026-12-01-fire-and-melee-scope.md) |
| 2026-12-01 | The RL list's extra paved-board moves are kept only if Java verifies them 100 % legal | `tests/test_rl_list_legality.py` |
| 2026-12-01 | A unit stuck inside a building: port Java's behaviour | [entry](experiments/2026-11-29-buildings-and-paved-boards-scope.md) |
| 2026-12-01 | Downtown start zones keep the 0.3 margin rule | [entry](experiments/2026-11-25-passive-opponent-starts.md) |
| 2026-12-01 | After all retraining: a thorough review of the scoreboard (where the agent does well and where not) sets future direction | — |
| 2026-11-28 | Roadmap order: firing control → melee + sprint *(these two swapped 2026-12-01)* → self-play → 1 vs N → agent-controlled lance → one generalist model → fog of war; charge / DFA, jump-as-action, path choice, optional equipment deferred | `CLAUDE.md` "Future Goals" |
| 2026-11-28 | Multi-unit work (1 vs N, lance) runs on very few fixed lineups: it proves out the architecture, not lineup coverage | `CLAUDE.md` "Future Goals" |
| 2026-11-28 | Measurements that need no implementation are dispatched by the director without asking | — |
| 2026-11-26 | Compiled pathfinding is adopted, under the game-log hash gate (IDENTICAL in both pathfinder forms) | [entry](experiments/2026-11-26-fast-pathfinding.md) |
| 2026-11-25 | Forced withdrawal is off on both backends: Princess fights to the death | [entry](experiments/2026-11-24-empty-bin-crossval.md) |
| 2026-11-20 | Single-board specialists until the Generalization goal: `board_pool` stays opt-in, no pooled BASELINES column | [entry](experiments/2026-11-18-pool-vs-budget.md) |
| 2026-11-10 | Saturate vs-Princess performance before other opponents; opponent-specific oracles (`princess_reply_channels`) stay off by default | [entry](experiments/2026-11-09-reply-woodland.md) |
