# megamek-gym

Reinforcement learning for BattleTech: a Gymnasium environment, a validated pure-Python rules simulator, and a PPO agent that learns 1v1 mech movement against [MegaMek](https://github.com/MegaMek/megamek)'s built-in AI.

<picture>
  <source media="(prefers-color-scheme: light)" srcset="docs/img/progression_preta_hb_light.gif">
  <img alt="Four replays side by side of the same agent after 0, 19 thousand, 97 thousand and 3 million training steps, playing a Preta against Princess's Hunchback: it loses, then draws, then wins" src="docs/img/progression_preta_hb_dark.gif">
</picture>

*One agent at four points in a single training run, playing a Preta (blue) against Princess's Hunchback (orange). Each panel loops one game chosen to be typical of its stage: it ends the way most of that stage's 1,000 evaluation games do and lasts a usual number of rounds. Lines behind the units are their recent paths, yellow tracers are weapon fire with a burst on a hit, the bars are remaining armor and structure, and "Cover" is the to-hit penalty the terrain puts on shots at each side.*

The two mechs are evenly priced (Battle Value 1,067 against 1,041) and built for opposite fights. The Hunchback is a 50-ton brawler: its AC/20 does 20 damage with one hit, more than twice anything the Preta carries, but reaches only 9 hexes, and the mech walks 4 hexes a round. The Preta is 45 tons, half again as fast (6 walking, 9 running) and more lightly armored, with two PPCs that do 10 and 5 damage and reach 15 and 18 hexes. Moving at random, the Preta wanders into the autocannon and wins 7% of games. Early in training it learns to stay away, and mostly draws. By the end it wins 82%, staying in sight but behind woods and hills, where it is the harder of the two to hit.

![Game replay viewer: hex board on the left, per-round transcript with dice rolls and rewards on the right](docs/img/game_viewer.png)

*The replay viewer (`tools/viewer/game_viewer.py`): the trained agent (blue) closing on the opponent (red), with every movement, to-hit roll and reward term in the transcript.*

## What this is

BattleTech is a turn-based tabletop wargame played on a hex map. Each round, units move, then fire; where you end your move decides range, cover, line of sight and which side of your armor faces the enemy. MegaMek is the long-running open-source Java implementation of those rules, and it ships with a scripted AI called Princess.

This project trains an agent to play the movement phase. The work has three parts:

- **A bridge to the real engine.** A headless MegaMek game runs in a JVM and talks to Python over JSON/TCP (Java side in the [rl-bridge fork](https://github.com/jayhide/rl-bridge), under `megamek/src/megamek/client/bot/rl/`).
- **A Python reimplementation of the rules** (`megamek_gym/sim/`, about 8,700 lines): movement, line of sight, to-hit, damage, criticals, heat, piloting rolls and falls, melee, and Princess's move selection. It is about 7.5× faster than the bridge and needs no JVM, so all training runs on it. The Java engine stays as the oracle: the sim is cross-validated against it with exact-match assertions and seeded dice.
- **An experiment program.** Fifteen written-up experiments, each with a hypothesis stated before launch and several seeds per arm, judged since October on 2,000 seeded evaluation episodes per checkpoint.

The long-term goal is a policy that plays well against any opponent. Princess is the only opponent available today, so beating it is the first milestone.

## Architecture

```mermaid
flowchart LR
    subgraph train [Training loop]
        PPO["PPO with action masking<br/>train_ppo.py"] <--> SIM["Python rules sim<br/>megamek_gym/sim"]
    end
    SIM <-. "exact cross-validation<br/>(seeded dice)" .-> JAVA["MegaMek Java engine<br/>JSON/TCP bridge"]
    PPO --> CKPT[Checkpoints]
    CKPT --> EVAL["Seeded greedy eval<br/>eval.py"]
    CKPT --> ORACLE["1-ply search oracle<br/>search_oracle.py"]
    EVAL --> LOG["Experiment log<br/>docs/experiments"]
    ORACLE --> LOG
```

The agent sees the board as a 31-channel image (terrain, elevation, unit positions, and per-destination features such as expected damage and fall risk) plus 121 scalar features. A three-layer CNN keeps full hex resolution; a 1×1 convolution scores every hex as a destination, legal moves are enforced with an action mask, and a second head picks the facing from the features at the chosen hex. Details: [docs/observations-and-rewards.md](docs/observations-and-rewards.md).

## Results

Greedy win rate against Princess, mean ± SD over three training seeds, 2,000 seeded episodes per checkpoint. Draws count as non-wins.

| Matchup (board) | Baseline agent | Best generalizable agent | With opponent oracle (ceiling) |
|---|---|---|---|
| Trebuchet mirror (Woodland) | 78.8 ± 0.7 | 81.2 ± 1.9 | 81.2 ± 1.3 |
| Preta vs Hunchback (Woodland) | 39.0 ± 3.1 (51% draws) | 42.7 ± 1.2 | 54.8 ± 1.2 |
| Trebuchet mirror (Desert Mountain) | 74.1 ± 2.6 | not yet run | 87.5 ± 5.2 |
| Trebuchet vs Hunchback (Desert Mountain) | 53.0 ± 0.4 | not yet run | 61.2 ± 2.4 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/opponent_info_dark.png">
  <img alt="Bar chart of greedy win rate under three levels of opponent information, for Preta vs Hunchback and the Trebuchet mirror" src="docs/img/opponent_info_light.png">
</picture>

The "oracle" column gives the agent Princess's exact reply to every candidate move. It measures how much is left to gain, and it is deliberately not the default: it encodes one opponent's decision procedure and would not exist against another bot, in self-play, or against a human. The middle column uses only facts the rules provide against any opponent (where the enemy *can* move).

## What the experiments found

The full story is in [docs/experiments/SUMMARY.md](docs/experiments/SUMMARY.md); the per-experiment entries are indexed in [docs/experiments/README.md](docs/experiments/README.md).

- **The win-rate plateau was not a dice ceiling.** A 1-ply rollout search on top of the trained policy won 10 to 20 points more than the policy alone, with the regret spread thinly across many similar hex choices ([search oracle](docs/experiments/2026-09-03-search-oracle.md)).
- **Behavior cloning the search did not close the gap, and an early "+8" result was retracted.** The gain turned out to be evaluation noise: `eval.py` had never seeded the environment. After the fix, no clone beat its source at 2,000 seeded episodes ([behavior cloning](docs/experiments/2026-09-05-behavior-clone-oracle.md)).
- **The missing ingredient was information about the opponent's reply.** Encoding Princess's reply per destination added 13.4 points on the desert mirror and 15.8 on Preta vs Hunchback ([reply channels](docs/experiments/2026-10-22-princess-reply-feature.md), [Woodland replication](docs/experiments/2026-11-09-reply-woodland.md)).
- **That feature was then rejected as a default on principle**, because it is specific to one opponent. Its rules-derived replacement recovers all of the gain on the mirror and 23% on Preta vs Hunchback ([reach channels](docs/experiments/2026-11-10-enemy-reach-channels.md)). A learned opponent-prediction head learns the reply accurately but buys the policy nothing ([aux head](docs/experiments/2026-11-10-aux-enemy-head.md)); the next step is to derive the oracle's consequence features from that prediction.
- **Dense reward shaping is load-bearing.** Up-weighting win/loss, potential-based shaping, a longer discount horizon and four objective changes all failed or hurt; against a stronger opponent the agent learns to stall for a draw ([reward shaping](docs/experiments/2026-09-02-reward-shaping.md), [gamma sweep](docs/experiments/2026-09-04-gamma-sweep.md), [Preta objective](docs/experiments/2026-10-20-preta-objective.md)).

About half of the entries end in "rejected". They are written up with the same care as the confirmations.

## Engineering

- **Validation.** About 1,050 tests in four tiers: unit, integration (live JVM), deterministic sim-vs-Java cross-validation, and stochastic cross-validation with seeded combat dice. Rules coverage is tracked per feature in [docs/sim-status.md](docs/sim-status.md).
- **Experiment tracking.** Every run writes a `run.json` with git hashes, status and final metrics; evals persist next to the run; `experiments.py` lists, compares and exports them.
- **Training operations.** A queue runner with parallel lanes and chained evals (`train_queue.py`), a Dockerized inbox daemon on a rented 32-thread box, lane and thread calibration (`tune_lanes.py`), and result sync and health monitoring from the workstation ([docs/remote-compute.md](docs/remote-compute.md)).
- **Analysis tools.** A search oracle with per-decision regret, a behavior-cloning pipeline with deterministic replay verification, and the replay viewer shown above.

## Quick start

The default config (Trebuchet mirror on the bundled Woodland board) runs entirely in the Python sim. No JVM or MegaMek checkout is needed.

```bash
poetry install

# Train (detached), watch progress, evaluate
poetry run python train_queue.py configs/default.yaml --detach
poetry run python experiments.py status
poetry run python eval.py --checkpoint runs/<run>/latest.pt --config configs/default.yaml --deterministic --num-episodes 200
```

Other boards, the full test suite and the Java cross-validation runs need the MegaMek fork checked out as a sibling directory:

```bash
git clone https://github.com/jayhide/rl-bridge ../megamek
poetry run pytest                                              # unit tests, ~90 s
poetry run pytest -m integration --megamek-dir ../megamek      # live JVM smoke tests
poetry run pytest -m validation --megamek-dir ../megamek       # sim vs Java, exact match
```

## Repository layout

| Path | Contents |
|---|---|
| `megamek_gym/` | The package: Gymnasium envs, agent networks, observation encoding, rewards, oracle and BC libraries |
| `megamek_gym/sim/` | The Python rules simulator |
| `train_ppo.py`, `train_queue.py`, `eval.py`, `experiments.py` | Train, queue, evaluate, track |
| `search_oracle.py`, `oracle_replay.py`, `train_bc.py` | Search oracle and behavior cloning |
| `tools/` | Supporting scripts: analysis probes, benchmarks, validation runners, the replay viewer |
| `configs/` | Experiment and queue YAMLs |
| `docs/` | Design docs, sim status tracker, and the experiment log |
| `tests/` | Unit, integration and cross-validation suites |

## Status and roadmap

Scope today is the movement phase, 1v1, one mech per side, six supported units. Next, in order: finish the opponent-prediction experiments, give the agent control of firing (the largest part of the decision space it does not yet control), then path choice, varied deployment, melee, and self-play. The backlog with status per idea is in [docs/experiments/BACKLOG.md](docs/experiments/BACKLOG.md).

## How this was built

Most of the code in this repository was written with AI assistance (Claude Code), under my direction and review. The main exception is the PPO training loop in `train_ppo.py`, most of which I wrote by hand. The `CLAUDE.md` files are the working instructions for that collaboration and double as detailed architecture notes.

## Acknowledgements

Built on [MegaMek](https://megamek.org), whose rules engine and Princess AI are both the validation oracle and the opponent. BattleTech is a trademark of The Topps Company, Inc.; this is an unaffiliated fan and research project.

## License

GPL-3.0, the same license as MegaMek's code, since the simulator in `megamek_gym/sim/` is a port of its rules logic. See [LICENSE](LICENSE).
