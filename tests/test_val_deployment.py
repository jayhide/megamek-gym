"""RL-chosen deployment (``rl_deployment=True``) on a hex whose level is not 0.

The bridge offers deployment options as (hex, facing, elevation) where elevation is
relative to the hex surface. It used to be computed as ``0 - hex level``, which put
the unit that many levels below the ground on any hill hex until its first move
(spurious partial cover, wrong LOS height). ``fallbackDeploy`` — the path every
other trace uses — had the same bug and is covered by the hill hex (8,12) in
``ammo_empty_trace``; this test runs the ``buildDeploymentOptions`` path.

Usage:
    poetry run pytest -m validation --megamek-dir ../megamek -k Deployment -v
"""

import json
import socket
import time

import pytest

WOODLAND = "Map Set 6/16x17 Woodland"


def collect_rl_deployment(megamek_dir: str, port: int, rng_seed: int = -1) -> dict:
    """Play the deployment turn of a single-bot game, deploying on a non-zero-level hex.

    Returns the deployment observation, the option chosen and the first movement
    observation after it.
    """
    from megamek_gym.java_process import JavaProcess

    java = JavaProcess(
        megamek_dir=megamek_dir, rl_unit="Trebuchet TBT-5S", opponent_unit="Trebuchet TBT-5S",
        board=WOODLAND, port=port, timeout_minutes=5, max_rotating_round_saves=0,
        rl_deployment=True, firing_strategy="none", max_game_rounds=2, rng_seed=rng_seed,
    )
    java.start()
    sock = None
    try:
        for _ in range(60):
            try:
                sock = socket.create_connection(("localhost", port), timeout=5)
                break
            except (ConnectionRefusedError, OSError):
                time.sleep(1)
        else:
            raise ConnectionError(f"Could not connect to Java bridge on port {port}")
        sock.settimeout(60)
        reader = sock.makefile("r", encoding="utf-8")

        deploy_obs = json.loads(reader.readline())
        levels = {(h["x"], h["y"]): h["elevation"] for h in deploy_obs["board"]["hexes"]}
        options = deploy_obs["legal_moves"]
        on_hill = [o for o in options if levels[(o["dest_x"], o["dest_y"])] != 0]
        chosen = on_hill[0] if on_hill else None
        move_obs = None
        if chosen is not None:
            sock.sendall((json.dumps({"type": "action", "move_index": chosen["index"]}) + "\n")
                         .encode("utf-8"))
            move_obs = json.loads(reader.readline())
        return {"deploy_obs": deploy_obs, "levels": levels, "on_hill": on_hill,
                "chosen": chosen, "move_obs": move_obs}
    finally:
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        java.stop()


@pytest.fixture(scope="module")
def rl_deployment(request, megamek_dir, base_port):
    if not megamek_dir:
        pytest.skip("--megamek-dir not provided")
    return collect_rl_deployment(megamek_dir, base_port + 45,
                                 rng_seed=request.config.getoption("--rng-seed"))


@pytest.mark.validation
class TestRLDeploymentElevation:
    def test_options_are_on_the_surface(self, rl_deployment):
        """Every option for a mek on open ground is at elevation 0 relative to its hex,
        whatever the hex level (the zone must include hill hexes for this to bite)."""
        d = rl_deployment
        assert d["deploy_obs"]["phase"] == "DEPLOYMENT"
        assert d["on_hill"], "deployment zone has no hex with level != 0; pick another zone"
        bad = [(o["dest_x"], o["dest_y"], o["elevation"], d["levels"][(o["dest_x"], o["dest_y"])])
               for o in d["deploy_obs"]["legal_moves"] if o["elevation"] != 0]
        assert not bad, f"(x, y, option elevation, hex level): {bad[:8]}"

    def test_unit_stands_on_the_hill_after_deploying(self, rl_deployment):
        """Deploying on a hill hex leaves the unit on its surface in the first movement
        observation (before it has moved)."""
        d = rl_deployment
        chosen, obs = d["chosen"], d["move_obs"]
        assert chosen is not None and obs is not None
        assert obs["phase"] == "MOVEMENT"
        me = next(u for u in obs["units"] if u["id"] == obs["active_entity_id"])
        assert (me["x"], me["y"]) == (chosen["dest_x"], chosen["dest_y"])
        assert d["levels"][(me["x"], me["y"])] != 0
        assert me["elevation"] == 0, (
            f"unit at {(me['x'], me['y'])} (hex level {d['levels'][(me['x'], me['y'])]}) "
            f"has elevation {me['elevation']}")
