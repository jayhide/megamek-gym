"""The Princess opponent after a persistent reset plays like a new one (integration).

One Princess object used to play every game of a JVM that ended in VICTORY. What she
remembered was keyed by entity ids, which restart at 1 each game: the ids of enemy
units she had seen crippled under forced withdrawal (``HonorUtil.brokenEnemies``, never
cleared). In the next game she ignored the pristine RL unit until it attacked her, and
when her own unit carried an id a crippled RL unit had had she made no physical attack
at all (``docs/experiments/2026-11-25-princess-reused-jvm.md``). ``RLGameRunner`` now
connects a new Princess for every game and adds the units in a fixed order.

Game 1 shows Princess a crippled RL unit (every weapon destroyed) that never attacks:
she holds her weapon fire, as honor demands (she still kicks: the physical-attack
check is the one that looks at the wrong id). It ends by forfeit, which is the VICTORY
path that keeps the server. Game 2 is a pristine RL unit standing next to her, still
never attacking: a new Princess shoots it from the first round; the one that remembered
game 1 never fired a weapon at it (checked against megamek `adf8f69edb`: 0 hits in
5 rounds at range 1).

Both games run with forced withdrawal switched ON (``forced_withdrawal=True``): the
honor rule and its memory exist only under that switch (``Princess.checkForBrokenEnemies``
returns at once without it), and the harness default has been off since 2026-11-25.
``TestHonorOffByDefault`` pins the other side: under the default she shoots a crippled
unit that never attacked her.

Usage:
    poetry run pytest -m integration --megamek-dir ../megamek -k princess_reset -v
"""

import json
import socket
import time

import pytest

from tests.sim_validation.reconstruct import physical_phase_attacks

WOODLAND = "Map Set 6/16x17 Woodland"
TBT = "Trebuchet TBT-5S"
ROUNDS = 4


def _play(sock, reader, cripple_rl: bool, rounds: int) -> dict:
    """Stand still for ``rounds`` rounds, then forfeit. Returns what Princess did."""
    def send(msg):
        sock.sendall((json.dumps(msg) + "\n").encode("utf-8"))

    obs = json.loads(reader.readline())
    while obs.get("terminated") or obs.get("truncated"):     # previous game's last line
        obs = json.loads(reader.readline())
    rl_id = obs["active_entity_id"]
    ids = (rl_id, next(u["id"] for u in obs["units"] if u["id"] != rl_id))
    if cripple_rl:
        send({"type": "inject_state",
              "entities": [{"id": rl_id, "weapons_destroyed": [0, 1, 2, 3, 4]}]})
        obs = json.loads(reader.readline())
    rl0 = next(u for u in obs["units"] if u["id"] == rl_id)
    crippled_at_start = bool(rl0.get("crippled"))
    physical, weapon_hits, last_round = [], 0, obs["round"]
    while obs["round"] <= rounds:
        send({"type": "action", "move_index": 0})
        obs = json.loads(reader.readline())
        log = obs.get("roll_log") or {}
        physical += [p for p in physical_phase_attacks(log) if p.get("attacker_id") == ids[1]]
        weapon_hits += len(log.get("weapon_attacks", []))
        if obs.get("terminated") or obs.get("truncated"):
            break               # she destroyed the unit: a natural VICTORY, same reset path
        last_round = obs["round"]
    else:
        send({"type": "forfeit"})
        assert json.loads(reader.readline()).get("terminated")
    return {"ids": ids, "crippled_at_start": crippled_at_start, "rounds": last_round,
            "physical": physical, "weapon_hits": weapon_hits}


@pytest.fixture(scope="module")
def two_games(megamek_dir, base_port):
    if not megamek_dir:
        pytest.skip("--megamek-dir not provided")
    from megamek_gym.java_process import JavaProcess

    port = base_port + 60
    java = JavaProcess(
        megamek_dir=str(megamek_dir), rl_unit=TBT, opponent_unit=TBT, board=WOODLAND, port=port,
        timeout_minutes=5, max_rotating_round_saves=0, firing_strategy="none",
        max_game_rounds=ROUNDS + 4, rl_fixed_coords=(8, 8), opponent_fixed_coords=(8, 9),
        forced_withdrawal=True,
    )
    return _run_games(java, port, [True, False])


def _run_games(java, port, cripple_flags):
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
        sock.settimeout(60)
        reader = sock.makefile("r", encoding="utf-8")
        games = []
        for k, cripple in enumerate(cripple_flags):
            if k:
                sock.sendall(b'{"type": "reset"}\n')
            games.append(_play(sock, reader, cripple_rl=cripple, rounds=ROUNDS))
        if len(games) == 2:
            return {"first": games[0], "second": games[1]}
        return games
    finally:
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        java.stop()


@pytest.fixture(scope="module")
def default_game(megamek_dir, base_port):
    """One game under the harness default (forced withdrawal off) against a crippled
    RL unit that never attacks."""
    if not megamek_dir:
        pytest.skip("--megamek-dir not provided")
    from megamek_gym.java_process import JavaProcess

    port = base_port + 61
    java = JavaProcess(
        megamek_dir=str(megamek_dir), rl_unit=TBT, opponent_unit=TBT, board=WOODLAND, port=port,
        timeout_minutes=5, max_rotating_round_saves=0, firing_strategy="none",
        max_game_rounds=ROUNDS + 4, rl_fixed_coords=(8, 8), opponent_fixed_coords=(8, 9),
    )
    return _run_games(java, port, [True])[0]


@pytest.mark.integration
class TestPrincessAfterReset:
    def test_entity_ids_are_fixed(self, two_games):
        """RL unit is entity 1 and Princess's unit 2 in every game."""
        assert two_games["first"]["ids"] == (1, 2)
        assert two_games["second"]["ids"] == (1, 2)

    def test_first_game_princess_spares_the_crippled_unit(self, two_games):
        """The setup bites: Princess saw a crippled enemy that did not attack her and
        held her weapon fire (the state that used to leak into the next game)."""
        g = two_games["first"]
        assert g["crippled_at_start"], "all weapons destroyed should cripple the Trebuchet"
        assert g["rounds"] >= ROUNDS
        assert g["weapon_hits"] == 0

    def test_second_game_princess_attacks_the_pristine_unit(self, two_games):
        """A pristine unit in the next game is shot at: three medium lasers at range 1
        on a unit that stands still, for four rounds."""
        g = two_games["second"]
        assert not g["crippled_at_start"]
        assert g["weapon_hits"] > 0, (
            f"no weapon hit by Princess in {g['rounds']} rounds next to a pristine enemy "
            "that stands still after a reset: she is carrying the previous game's memory")


@pytest.mark.integration
class TestHonorOffByDefault:
    def test_princess_shoots_a_crippled_unit(self, default_game):
        """With forced withdrawal off (the harness default) there is no honor rule: the
        crippled, passive Trebuchet that the upstream Princess spares
        (``test_first_game_princess_spares_the_crippled_unit``) is shot from the start."""
        g = default_game
        assert g["crippled_at_start"], "all weapons destroyed should cripple the Trebuchet"
        assert g["weapon_hits"] > 0, (
            f"Princess held her weapon fire for {g['rounds']} rounds against a crippled enemy "
            "with forced withdrawal off")
