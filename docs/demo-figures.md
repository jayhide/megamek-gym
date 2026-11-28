# Demo figures: replay GIFs and learning curves

How the animated figures in the README are made, and how to make them again. Two scripts:

| Script | What it does |
|---|---|
| `tools/viewer/game_gif.py` | Renders seeded sim games as side-by-side animated panels (GIF, or one frame as PNG). General: any checkpoints, any config. |
| `docs/img/make_progression.py` | The README's training-progression figures for one matchup: evaluates a ladder of checkpoints from one run, draws the learning curve, picks the replay seed and calls `game_gif.py` for the GIFs. |

Both run on the sim, need no JVM, and need `ffmpeg` on the path for GIF output.

## What a panel shows

- **Units** are darts pointing along their facing, blue for the agent and orange for Princess. A
  destroyed unit turns grey with a cross; a fallen one is faded and labelled "down".
- **Trails** are each unit's last three moves, fading with age. Within a round the first mover
  slides, then the second, then the weapons fire.
- **Weapon fire** is a yellow tracer running from the shooter to its target, outlined in the
  shooter's color. A starburst on the target means at least one weapon hit; a thin tracer and
  no burst means everything missed. The "−N%" beside a unit is what it lost that round.
- **Bars** are remaining armor plus internal structure over all locations, as a share of the
  starting total. A simplification: a mech dies with its head, center torso, engine or pilot, so
  a bar can drop from well above zero straight to "destroyed".
- **Range** is the hex distance between the two units.
- **Cover** (single-game panels) is what the terrain adds to the to-hit number of a shot at each
  side from where they stand when the round's weapons fire: +1 per light woods hex and +2 per
  heavy woods hex on the line of fire or under the target, +1 for partial cover behind a hill,
  "no line of sight" when there is none. The better-covered side is green. Computed with the
  sim's own line-of-sight functions (`megamek_gym/sim/los.py`).
- **Banner**: how the game ended and in which round.

With several games per panel (`--seeds 1-6`) the panels play them one after another, each game
starting on the same frame everywhere, and a running "Won / Lost / Drew" count takes the place
of the cover row.

## Regenerating the README figures

The figures come from a *demo run*: the scoreboard recipe for the matchup with a checkpoint
saved every 4 updates (about every 19,500 steps), so that early training is covered.

| Matchup key | Config | Run used |
|---|---|---|
| `preta_hb` | `configs/demo/preta_hb_progression.yaml` | `demo-preta-hb-progression__9501__20261127_211911` |
| `treb_mirror` | `configs/demo/treb_woodland_progression.yaml` | `demo-treb-woodland-progression__9401__20261127_192156` |

```bash
# 1. Train (about 80 minutes for 3M steps on the workstation; ~750 MB of checkpoints)
poetry run python tools/build_pathfind.py
MEGAMEK_EXPECT_COMPILED_PATHFIND=1 poetry run python train_queue.py \
    configs/demo/preta_hb_progression.yaml --parallel 1 --detach
poetry run python experiments.py wait runs/<queue dir>

# 2. Evaluate a ladder of checkpoints plus random moves: 1,000 seeded greedy games each
#    (about 10 minutes). Writes docs/img/progression_preta_hb.json.
poetry run python docs/img/make_progression.py eval --matchup preta_hb --run runs/<run>

# 3. Draw: learning curve, four-stage replay GIF, trained-agent GIF, light and dark.
poetry run python docs/img/make_progression.py draw --matchup preta_hb --run runs/<run>
```

Outputs in `docs/img/`, all checked in:

| File | Contents |
|---|---|
| `progression_<matchup>.json` | Run name and commit, win / loss / draw counts per evaluated checkpoint, the replay seed |
| `progression_<matchup>_curve_{light,dark}.png` | Win rate against training steps |
| `progression_<matchup>_{light,dark}.gif` | Four panels: untrained, ~19k, ~97k and 3M steps |
| `trained_<matchup>_{light,dark}.gif` | The final checkpoint's game alone, larger |

Things to know:

- **The GIFs can be redrawn only while the run's checkpoints exist locally.** `runs/` is not
  checked in. The curve needs only the JSON (`draw --curve-only`).
- **Played games are cached** in `runs/progression_games_<matchup>/` (one JSON per checkpoint and
  seed), so a redraw after a styling change takes seconds. After a change to what a record
  holds (`record_from_game`), delete the cache or the affected files.
- **The replay seed is chosen, by a fixed rule.** Each panel loops one game. The seed is the
  first of seeds 1 to 150 on which every stage's game ends in that stage's most common outcome
  over its 1,000 evaluated games, and lasts a number of rounds in the middle half of the pool's
  games with that outcome. It is recorded as `replay_seeds` in the JSON; delete that key to
  choose again. A caption should say the games are chosen as typical.
- **Stages, games per panel and frame rate** are per matchup in `MATCHUPS` at the top of
  `make_progression.py`. With `games` above 1 the panels play a window of consecutive seeds
  whose wins per stage match the measured win rates.
- **The win rates are those of the demo run**, one seed on the commit recorded in the JSON, not
  the scoreboard figures in `docs/experiments/BASELINES.md`.

To add a matchup, add a config under `configs/demo/` (a scoreboard config with
`save_interval: 4`) and an entry in `MATCHUPS`.

## Using the renderer directly

```bash
# Outcome and length per seed, per checkpoint: for finding games worth showing
poetry run python tools/viewer/game_gif.py scan --config CFG --seeds 1-30 \
    --checkpoint random --checkpoint runs/<run>/checkpoints/step_97280.pt

# Panels are 'label|sublabel|checkpoint-or-random[|seeds]'
poetry run python tools/viewer/game_gif.py render --config CFG --seeds 7 --theme dark \
    --panel 'Untrained|random moves|random' \
    --panel 'Trained|3M steps|runs/<run>/latest.pt' \
    --records runs/my_games --out /tmp/two_panels.gif

# One frame as a PNG (-1 = the last), for checking layout
poetry run python tools/viewer/game_gif.py render ... --still 60 --out /tmp/frame.png
```

Checkpoints play greedily; `random` plays uniformly random legal moves and needs `--config`. A
game is reproduced exactly by its seed. Other options: `--width` (pixels), `--fps`,
`--max-rounds` (cut long games), `--replay` (ignore the record cache).

## Embedding in the README

GitHub plays GIFs inline but not committed video files. For a figure that follows the reader's
theme:

```html
<picture>
  <source media="(prefers-color-scheme: light)" srcset="docs/img/progression_preta_hb_light.gif">
  <img alt="..." src="docs/img/progression_preta_hb_dark.gif">
</picture>
```

## Tests

`tests/test_game_gif.py`: the record follows the round log, a seeded replay is identical,
per-frame state, the cover values, stills in both themes, a GIF series, and the `scan` /
`render` commands with the record cache.
