"""Princess's LOS-cache validator with units off the table's heights (integration).

``validate_caches=True`` (the smoke tests' setting, ``RLGameRunner`` arg
``validateCaches``) makes megamek's ``BasicPathRanker.getCachedLos`` check the
precomputed ``LosLookupTable`` (megamek ``rl/LosLookupTable.java``: a standing mek
on each hex's floor, no water rules) while Princess ranks her paths against a moved
enemy. Before megamek ``rl-validate-los`` the check compared the table with
``LosEffects.calculateLOS`` on the units *as they stand*, which legitimately differs:
a prone mek is lower than the table's (a hill the table sees over blocks it: "table
says CLEAR but computed says BLOCKED"), a mek on a roof is higher (a building the
table cannot see past does not hide it: "table says BLOCKED but computed says
CLEAR"). The AssertionError killed Princess's turn thread and the bridge never sent
the next observation. The validator now asserts only what the table promises
(``LosLookupTable.validate``): each entry equals a recomputation at the table's own
assumptions, and the units' line of sight equals it wherever both stand as the
table assumes. Game behaviour is the same with and without the switch.

Each scenario seats a unit on the server (``place_on_server``) before every RL turn,
so in each round the RL unit moves first Princess ranks her paths with that unit
where the table does not put it. Hexes chosen with the sim's ports of Java's table
and line of sight (``princess.java_table_los``, ``LosTable.los_at``):

* ``her_prone``: Woodland, RL on the hill at (6,5), Princess prone at (4,3): 20
  hexes within 3 of hers that a standing mek sees from (6,5) and a prone one does not.
* ``rl_prone``: the same hexes, the RL unit prone at (6,5) and Princess standing.
* ``her_roof``: City (Downtown), RL at (4,3), Princess on the roof of (5,11)
  (elevation 4): 35 hexes within 3 of hers the table has no line to and a mek 4
  levels up does.

Nothing about Princess's decisions is checked: the game goes on (every observation
arrives) and the Java log has no cache mismatch.

The game needs a round in which the RL unit moves first, and Princess fires (the
RL side does not), so a game can end before one (T-294: twice on 2026-12-15, ended
in round 1). Each scenario plays seeded games on the fixed sequence ``SEEDS`` until
one has such a round, bounded, and fails with each seed's result when none does
(the pattern of ``tests/sim_validation/coverage.py``; a seed fixes the dice, not
necessarily Princess's tie-breaks). Every game played is checked for a cache
mismatch and a timeout.

Usage:
    poetry run pytest -m integration --megamek-dir ../megamek -k validate_caches_los -v
"""

import json
import socket
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

WOODLAND = "Map Set 6/16x17 Woodland"
DOWNTOWN = "Map Set 6/16x17 City (Downtown)"
TBT = "Trebuchet TBT-5S"
ROUNDS = 6
STEP_TIMEOUT_S = 60
SEEDS = (1, 2, 3, 4, 5)       # rng_seed per attempt, in order, until a round moved first

# name: (board, RL start, Princess start, seat RL?, seat Princess?)
# A seat spec is the inject_state placement made before every RL turn.
SCENARIOS = {
    "her_prone": (WOODLAND, (6, 5), (4, 3), None, {"x": 4, "y": 3, "prone": True}),
    "rl_prone": (WOODLAND, (6, 5), (4, 3), {"x": 6, "y": 5, "prone": True}, None),
    "her_roof": (DOWNTOWN, (4, 3), (6, 12), None, {"x": 5, "y": 11}),
}


def _play(sock, reader, rl_seat, her_seat) -> dict:
    def send(msg):
        sock.sendall((json.dumps(msg) + "\n").encode("utf-8"))

    obs = json.loads(reader.readline())
    rl_id = obs["active_entity_id"]
    her_id = next(u["id"] for u in obs["units"] if u["id"] != rl_id)
    rl_first = 0             # RL turns that came before Princess's move of the round
    while True:
        if obs.get("rl_moves_first"):
            rl_first += 1
        entities = [dict(seat, id=uid, place_on_server=True)
                    for uid, seat in ((rl_id, rl_seat), (her_id, her_seat)) if seat]
        send({"type": "inject_state", "entities": entities})
        obs = json.loads(reader.readline())
        assert not obs.get("inject_rejected"), obs.get("inject_rejected")
        for uid, seat in ((rl_id, rl_seat), (her_id, her_seat)):
            if seat:
                u = next(u for u in obs["units"] if u["id"] == uid)
                assert (u["x"], u["y"]) == (seat["x"], seat["y"])
                assert u["prone"] == seat.get("prone", False)
        if her_seat and "prone" not in her_seat:
            seated = next(u for u in obs["units"] if u["id"] == her_id)
            assert seated["elevation"] > 0, "Princess should stand on the roof"
        send({"type": "action", "move_index": 0})
        obs = json.loads(reader.readline())    # socket timeout here = her turn died
        if obs.get("terminated") or obs.get("truncated"):
            return {"round": obs.get("round"), "rl_first": rl_first, "ended": True}
        if obs["round"] > ROUNDS:
            send({"type": "forfeit"})
            return {"round": obs["round"], "rl_first": rl_first, "ended": False}


def _run(megamek_dir, port, scenario, seed) -> dict:
    from megamek_gym.java_process import JavaProcess

    board, rl_hex, her_hex, rl_seat, her_seat = SCENARIOS[scenario]
    java = JavaProcess(
        megamek_dir=str(megamek_dir), rl_unit=TBT, opponent_unit=TBT, board=board, port=port,
        timeout_minutes=5, max_rotating_round_saves=0, firing_strategy="none",
        max_game_rounds=ROUNDS + 4, rl_fixed_coords=rl_hex, opponent_fixed_coords=her_hex,
        validate_caches=True, rng_seed=seed,
    )
    log_path = java.megamek_dir / f"rl_java_{port}.log"
    java.start()
    sock = None
    try:
        for _ in range(60):
            try:
                sock = socket.create_connection(("localhost", port), timeout=5)
                break
            except OSError:
                time.sleep(1)
        else:
            raise ConnectionError(f"Could not connect to Java bridge on port {port}")
        sock.settimeout(STEP_TIMEOUT_S)
        reader = sock.makefile("r", encoding="utf-8")
        result, error = None, None
        try:
            result = _play(sock, reader, rl_seat, her_seat)
        except (socket.timeout, TimeoutError) as e:
            error = e
    finally:
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        java.stop()
    log = log_path.read_text(errors="replace") if log_path.exists() else ""
    return {"seed": seed, "result": result, "error": error, "log": log, "log_path": log_path}


def _moved_first(game) -> bool:
    return game["result"] is not None and game["result"]["rl_first"] >= 1


def _until_moved_first(megamek_dir, port, scenario) -> list[dict]:
    """Seeded games in `SEEDS` order until one has a round the RL unit moved first
    (or a game times out: that is the failure to report); every game played."""
    played = []
    for seed in SEEDS:
        g = _run(megamek_dir, port, scenario, seed)
        played.append(g)
        if g["error"] is not None or _moved_first(g):
            break
    return played


@pytest.fixture(scope="module")
def games(request, megamek_dir, base_port):
    if not megamek_dir:
        pytest.skip("--megamek-dir not provided")
    from megamek_gym.pytest_plugin import jvm_pool_workers
    names = list(SCENARIOS)
    with ThreadPoolExecutor(max_workers=jvm_pool_workers(request.config, len(names))) as pool:
        futures = {n: pool.submit(_until_moved_first, megamek_dir, base_port + 62 + i, n)
                   for i, n in enumerate(names)}
        return {n: f.result() for n, f in futures.items()}


@pytest.mark.integration
@pytest.mark.parametrize("scenario", list(SCENARIOS))
class TestValidateCachesLos:
    def test_no_cache_mismatch(self, games, scenario):
        """The validator raises nothing on a line of sight outside the table's promise."""
        for g in games[scenario]:
            mismatches = [ln for ln in g["log"].splitlines() if "cache mismatch" in ln]
            assert not mismatches, f"seed {g['seed']}, {g['log_path']}: {mismatches[:3]}"

    def test_game_goes_on(self, games, scenario):
        """Princess moves in every round: no observation times out."""
        for g in games[scenario]:
            assert g["error"] is None, \
                f"seed {g['seed']}: no observation within {STEP_TIMEOUT_S} s ({g['log_path']})"

    def test_princess_ranked_after_the_rl_move(self, games, scenario):
        """The setup bites: in some round the RL unit moved first, so she ranked her
        paths against a moved enemy (the estimate that reads the LOS cache)."""
        played = games[scenario]
        assert _moved_first(played[-1]), \
            "no seed gave a round the RL unit moved first: " + \
            "; ".join(f"seed {g['seed']}: {g['result']}" for g in played)
