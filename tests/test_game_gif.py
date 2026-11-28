"""tools/viewer/game_gif.py: the README replay animation (no JVM).

A random-policy sim game becomes a compact record; the per-frame state derived from it follows
the round log (positions, hit points, result); panels render to a still, a GIF and through the
CLI (scan / render with a record cache).
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools" / "viewer"))

import game_gif  # noqa: E402
from visualize_hex_map import hex_to_pixel  # noqa: E402
from megamek_gym.reward import hex_distance  # noqa: E402

CONFIG = str(REPO / "configs" / "default.yaml")


@pytest.fixture(scope="module")
def player():
    return game_gif.Player("random", CONFIG)


@pytest.fixture(scope="module")
def rec(player):
    return player.play(3)


def test_record_follows_the_game(player, rec):
    game = player.env.unwrapped._game
    log = game.round_log
    assert rec["outcome"] in ("WIN", "LOSS", "DRAW")
    assert len(rec["rounds"]) == len(log)
    assert len(rec["hexes"]) == rec["width"] * rec["height"]
    assert (rec["start"][0]["x"], rec["start"][0]["y"]) == tuple(log[0]["rl_movement"]["from_pos"])
    last = rec["rounds"][-1]
    assert last["destroyed"] == [bool(s["destroyed"] or s.get("crew_dead"))
                                 for s in log[-1]["unit_states"]]
    for r in rec["rounds"]:
        assert all(0.0 <= hp <= 1.0 for hp in r["hp"])
    json.dumps(rec)  # plain data


def test_seeded_replay_is_the_same_game(player, rec):
    assert player.play(3) == rec


def test_frame_state_tracks_the_rounds(rec):
    fpr = game_gif.FRAMES_PER_ROUND
    first = game_gif.frame_state(rec, 0)
    assert first["round"] == rec["rounds"][0]["round"]
    assert not first["done"] and not first["beams"]
    assert [u["hp"] for u in first["units"]] == [1.0, 1.0]

    for ri, rnd in enumerate(rec["rounds"]):
        st = game_gif.frame_state(rec, ri * fpr + fpr - 1)   # end of the round
        for i, u in enumerate(st["units"]):
            if rnd["moves"][i]:
                assert u["pos"] == pytest.approx(hex_to_pixel(*rnd["moves"][i]["to"]))
            assert u["destroyed"] == rnd["destroyed"][i]
            assert u["hp"] == (0.0 if rnd["destroyed"][i] else rnd["hp"][i])
        if all(rnd["moves"]):                                # the range readout: hexes apart
            assert st["range"] == hex_distance(*rnd["moves"][0]["to"], *rnd["moves"][1]["to"])
        assert {b["side"] for b in st["beams"]} == {i for i in range(2) if rnd["fire"][i]["fired"]}
        # nothing fires while the units are still moving
        assert not game_gif.frame_state(rec, ri * fpr + 2 * game_gif.MOVE_FRAMES - 1)["beams"]

    n = len(rec["rounds"]) * fpr
    assert not game_gif.frame_state(rec, n - 1)["done"]
    held = game_gif.frame_state(rec, n + 5)
    assert held["done"] and held["round"] == rec["rounds"][-1]["round"]


def test_first_mover_slides_first(rec):
    rnd = rec["rounds"][0]
    first = 0 if rnd["rl_first"] else 1
    st = game_gif.frame_state(rec, game_gif.MOVE_FRAMES - 1)
    start = [hex_to_pixel(s["x"], s["y"]) for s in rec["start"]]
    assert st["units"][1 - first]["pos"] == pytest.approx(start[1 - first])
    if rnd["moves"][first]:
        assert st["units"][first]["pos"] == pytest.approx(hex_to_pixel(*rnd["moves"][first]["to"]))


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_render_still(tmp_path, rec, theme):
    from PIL import Image

    out = game_gif.render([[rec], [rec]], ["A", "B"], ["one", ""], tmp_path / "x.png",
                          theme=theme, width_px=500, still=-1)
    img = Image.open(out)
    assert img.size[0] == 500 and img.size[1] > 200


def test_render_gif_series(tmp_path, player, rec):
    from PIL import Image

    other = player.play(4)
    out = game_gif.render([[rec, other]], ["A"], ["two games"], tmp_path / "x.gif",
                          width_px=260, max_rounds=3)
    img = Image.open(out)
    assert img.is_animated
    # both games cut at 3 rounds, each with its hold, plus the final hold
    assert img.n_frames <= 2 * (3 * game_gif.FRAMES_PER_ROUND + game_gif.GAME_HOLD) \
        + game_gif.HOLD_FRAMES


def test_cli_scan_and_render(tmp_path):
    tool = str(REPO / "tools" / "viewer" / "game_gif.py")
    scan = subprocess.run([sys.executable, tool, "scan", "--config", CONFIG, "--seeds", "1-2",
                           "--checkpoint", "random"], capture_output=True, text=True, cwd=REPO)
    assert scan.returncode == 0, scan.stderr
    assert "random: {" in scan.stdout

    cmd = [sys.executable, tool, "render", "--config", CONFIG, "--seeds", "1,2",
           "--panel", "Untrained|random moves|random", "--records", str(tmp_path / "rec"),
           "--out", str(tmp_path / "x.png"), "--still", "-1", "--width", "300"]
    run = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)
    assert run.returncode == 0, run.stderr
    assert (tmp_path / "x.png").exists()
    assert sorted(p.name for p in (tmp_path / "rec").iterdir()) == \
        ["random__seed1.json", "random__seed2.json"]
    # the second run reads the cached games
    again = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)
    assert again.returncode == 0 and again.stdout.splitlines()[0] == run.stdout.splitlines()[0]



def test_cover_is_the_sims_terrain_modifier(rec):
    from megamek_gym.sim import los
    from megamek_gym.sim.board import Board
    seen = set()
    for rnd in rec["rounds"]:
        assert rnd["cover"] is None or (len(rnd["cover"]) == 2 and min(rnd["cover"]) >= 0)
        seen.add(rnd["cover"] is None)
    fpr = game_gif.FRAMES_PER_ROUND
    # shown from the firing frames of its round on, the previous round's while the units move
    assert game_gif.frame_state(rec, 0)["cover"] == "?"
    assert game_gif.frame_state(rec, fpr - 1)["cover"] == rec["rounds"][0]["cover"]
    if len(rec["rounds"]) > 1:
        assert game_gif.frame_state(rec, fpr)["cover"] == rec["rounds"][0]["cover"]
        assert game_gif.frame_state(rec, 2 * fpr - 1)["cover"] == rec["rounds"][1]["cover"]
