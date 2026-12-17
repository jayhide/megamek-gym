"""Opponent start hexes Princess never fights from are cut out of the opponent's zone.

``megamek_gym/sim/deploy.py`` + ``passive_opponent_starts.json`` (measured by
``tools/analysis/princess_start_hexes.py``), applied by ``MegaMekSimEnv`` unless
``exclude_passive_opponent_starts`` is false.
"""
import json
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

from megamek_gym.config import MegaMekConfig
from megamek_gym.sim import deploy
from megamek_gym.sim.env import MegaMekSimEnv

REPO = Path(__file__).resolve().parents[1]
DOWNTOWN = "Map Set 6/16x17 City (Downtown)"
WOODLAND = "Map Set 6/16x17 Woodland"
HBK = "Hunchback HBK-4G"
URBIE = "UrbanMech UM-R60"
# Hunchback on Downtown: the six south-edge starts from which Princess walks into the
# (9,12) / (10,12) cul-de-sac (docs/experiments/2026-11-16-downtown-draw-cause.md)
CUL_DE_SAC = {(9, 15), (10, 15), (11, 16), (12, 15), (12, 16), (13, 16)}
SW_POCKET = {(0, 16), (1, 15), (1, 16)}
# The UrbanMech's south-west corner: a Java-confirmed parking start (user decision
# 2026-12-06; Java's Princess steps to (1,15) and stays, 2 / 2 games,
# docs/experiments/2026-12-04-desert-princess-parking.md Q4), cut on the south strip only
SW_CORNER = (0, 16)


def _env(unit, board, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cfg = MegaMekConfig(rl_unit=unit, opponent_unit=unit, board=board,
                            megamek_dir="../megamek", randomize_start=True, **kw)
        return MegaMekSimEnv(config=cfg)


TRB = "Trebuchet TBT-5S"
# Default exclusion per strip in the survey configuration (opponent south):
# the cul-de-sac starts, measured per strip (2026-11-25 review fix).
# Re-measured 2026-11-29 on the batch-final sim (7830c0d; measured on 5e153e9,
# same sim): the no-contact shares of the south strip ROSE almost everywhere,
# and the lists shrank because the 0.3 margin no longer separates a group --
# Trebuchet without (9,15) (0.62 -> 0.38); Preta (was (11,16) (12,16) (13,16)),
# Jenner and Locust (were (11,16) (13,16)) nothing: their hexes at >= 1/2 are
# 6 / 5 / 3 now, the lowest within 0.22 / 0.23 / 0.15 of the next hex
SOUTH_CUT = {
    HBK: CUL_DE_SAC,
    TRB: {(10, 15), (11, 16), (12, 15), (12, 16), (13, 16)},
    "Preta C-PRT-O Invictus": set(),
    "Jenner JR7-D": set(),
    "Locust LCT-1V": set(),
    URBIE: {SW_CORNER},                 # Java-confirmed parking start (2026-12-06); margin rule: none
}

# Synthetic table for the per-strip semantics: a corner hex cut on one strip only
SYNTH = {DOWNTOWN: {URBIE: {"north": [[1, 1]], "south": [], "west": [[0, 16]], "east": []},
                    HBK: {"north": [], "south": [[3, 16]], "west": [], "east": [[15, 9]]}}}


@pytest.fixture
def synth(monkeypatch):
    monkeypatch.setattr(deploy, "_passive_table", lambda: SYNTH)


class TestData:
    def test_file_names_its_criterion(self):
        data = json.loads(deploy.PASSIVE_STARTS_FILE.read_text())
        assert "line of sight" in data["criterion"] and data["tool"].endswith("princess_start_hexes.py")
        assert "0.3" in data["default_rule"] and data["sim_commit"]
        assert DOWNTOWN in data["excluded"] and WOODLAND in data["measured"]

    def test_default_cut_is_the_cul_de_sac_per_unit(self):
        for unit, cut in SOUTH_CUT.items():
            assert deploy.passive_opponent_starts(DOWNTOWN, unit, "south") == cut, unit
            for strip in ("north", "west", "east"):
                assert deploy.passive_opponent_starts(DOWNTOWN, unit, strip) == frozenset(), (unit, strip)

    def test_nothing_cut_outside_downtown(self):
        data = json.loads(deploy.PASSIVE_STARTS_FILE.read_text())
        for board, units in data["excluded"].items():
            if board != DOWNTOWN:
                assert all(not h for st in units.values() for h in st.values()), board

    def test_sw_corner_is_a_java_confirmed_parking_start(self):
        """The UrbanMech's south-west pocket.  On the batch-final sim (2026-11-29)
        and on 39f3d84 the sim's Princess stays from the corner (0,16): no contact
        in 349 of 360 games (0.97; (1,15) and (1,16) 0.38-0.39), 345 of them
        ending on (1,15).  Java's Princess does the same from (0,16) (2 / 2
        games against a unit on (8,0), parked on (1,15);
        docs/experiments/2026-12-04-desert-princess-parking.md Q4), so it is a
        Java-confirmed parking start (user decision 2026-12-06) and cut on the
        south strip although the strip has no 0.3 margin; its neighbours stay
        (below one half, none parked on a listed hex) and so does the corner on
        the west strip (no Java game against the east edge)."""
        data = json.loads(deploy.PASSIVE_STARTS_FILE.read_text())
        assert data["java_parking_starts"] == {DOWNTOWN: {URBIE: {"south": {"0,16": [[1, 15]]}}}}
        south = data["measured"][DOWNTOWN][URBIE]["south"]
        assert south["0,16"] == [349, 360, 345]
        for x, y in SW_POCKET - {SW_CORNER}:
            quiet, games, parked = south[f"{x},{y}"]
            assert quiet / games < 0.5 and parked == 0
        assert deploy.passive_opponent_starts(DOWNTOWN, URBIE, "south") == {SW_CORNER}
        west = data["measured"][DOWNTOWN][URBIE]["west"]["0,16"]
        assert west[0] / west[1] >= 0.5 and west[2] == 0               # passive there too, not listed
        assert SW_CORNER not in deploy.passive_opponent_starts(DOWNTOWN, URBIE, "west")

    def test_java_parking_starts_in_the_file_are_the_tools(self):
        from tools.analysis.princess_start_hexes import JAVA_PARKING_STARTS
        data = json.loads(deploy.PASSIVE_STARTS_FILE.read_text())
        want = {b: {u: {st: {f"{x},{y}": [list(p) for p in ps] for (x, y), ps in hx.items()}
                         for st, hx in strips.items()} for u, strips in units.items()}
                for b, units in JAVA_PARKING_STARTS.items()}
        assert data["java_parking_starts"] == want
        assert "java_parking_starts" in data["default_rule"]

    def test_excluded_follows_the_rule_from_measured(self):
        from tools.analysis.princess_start_hexes import default_exclusion, java_parking_starts
        data = json.loads(deploy.PASSIVE_STARTS_FILE.read_text())
        for board, units in data["measured"].items():
            for unit, strips in units.items():
                for strip, m in strips.items():
                    starts = java_parking_starts(board, unit, strip)
                    assert default_exclusion(m, java_starts=starts) == data["excluded"][board][unit][strip], \
                        (board, unit, strip)
                    if not starts:      # the margin rule alone, as before 2026-12-06
                        assert default_exclusion(m) == data["excluded"][board][unit][strip], (board, unit, strip)

    def test_every_listed_hex_is_a_hex_of_its_strip(self):
        from tools.analysis.princess_start_hexes import load_board, zone_pairs
        data = json.loads(deploy.PASSIVE_STARTS_FILE.read_text())
        for board_name, units in data["measured"].items():
            board, w, h = load_board(board_name)
            for unit, strips in units.items():
                zones = {label: {tuple(x) for x in zone} for label, zone, _ in zone_pairs(board, w, h, unit)}
                for strip, m in strips.items():
                    assert {tuple(int(c) for c in k.split(",")) for k in m} == zones[strip], (board_name, unit, strip)

    def test_unmeasured_board_unit_or_strip_has_none(self):
        assert deploy.passive_opponent_starts("no such board", HBK, "south") == frozenset()
        assert deploy.passive_opponent_starts(DOWNTOWN, "no such unit", "south") == frozenset()
        assert deploy.passive_opponent_starts(DOWNTOWN, HBK, "up") == frozenset()


class TestDefaultRule:
    def test_sharp_split_cut_continuum_not(self):
        from tools.analysis.princess_start_hexes import default_exclusion
        sharp = {"1,1": [9, 10, 9], "2,1": [8, 10, 8], "3,1": [2, 10, 0], "4,1": [0, 10, 0]}
        assert default_exclusion(sharp) == [[1, 1], [2, 1]]
        continuum = {"1,1": [9, 10, 9], "2,1": [6, 10, 6], "3,1": [4, 10, 0]}
        assert default_exclusion(continuum) == []

    def test_not_parked_where_java_parks_is_not_cut(self):
        from tools.analysis.princess_start_hexes import default_exclusion
        assert default_exclusion({"1,1": [10, 10, 4], "2,1": [0, 10, 0]}) == []
        assert default_exclusion({"1,1": [10, 10, 5], "2,1": [0, 10, 0]}) == [[1, 1]]

    def test_java_confirmed_start_needs_no_margin(self):
        """A listed start is cut on a continuum strip (rule 2 fails) when its own
        share and parking hold; the other hexes of the strip stay."""
        from tools.analysis.princess_start_hexes import default_exclusion
        continuum = {"1,1": [9, 10, 9], "2,1": [6, 10, 0], "3,1": [4, 10, 0]}
        assert default_exclusion(continuum) == []
        assert default_exclusion(continuum, java_starts={"1,1": [(5, 5)]}) == [[1, 1]]
        assert default_exclusion(continuum, java_starts={"2,1": [(5, 5)]}) == []      # not parked there
        assert default_exclusion({"1,1": [4, 10, 4], "2,1": [0, 10, 0]},
                                 java_starts={"1,1": [(5, 5)]}) == []                  # share below 1/2
        sharp = {"1,1": [9, 10, 9], "2,1": [8, 10, 8], "3,1": [2, 10, 0]}
        assert default_exclusion(sharp, java_starts={"1,1": [(5, 5)]}) == [[1, 1], [2, 1]]   # union

    def test_listed_start_counts_its_own_parking_hexes(self, tmp_path):
        """``summarize``: a listed start's third number counts its own parking hexes
        too; other hexes and other units keep the board's list only."""
        from tools.analysis import princess_start_hexes as psh
        games = [{"first_los": None, "opp_end": [1, 15]}] * 3 + [{"first_los": 4, "opp_end": [5, 5]}]
        cell = {"board": DOWNTOWN, "unit": URBIE, "k": 1, "max_rounds": 40, "reps": 1, "rep0": 0,
                "strips": {"south": {"0,16": {"hex": [0, 16], "games": games},
                                     "1,15": {"hex": [1, 15], "games": games}},
                           "west": {"0,16": {"hex": [0, 16], "games": games}}}}
        (tmp_path / "u.json").write_text(json.dumps(cell))
        (tmp_path / "j.json").write_text(json.dumps(dict(cell, unit="Jenner JR7-D")))
        t = psh.summarize(tmp_path)
        u, j = t[DOWNTOWN][URBIE], t[DOWNTOWN]["Jenner JR7-D"]
        assert u["measured"]["south"] == {"0,16": [3, 4, 3], "1,15": [3, 4, 0]}
        assert u["excluded"]["south"] == [[0, 16]] and u["excluded"]["west"] == []
        assert j["measured"]["south"]["0,16"] == [3, 4, 0] and j["excluded"]["south"] == []


class TestDropPassiveStarts:
    def test_keeps_order_and_drops_listed(self):
        zone = [(8, 16), (9, 15), (10, 15), (3, 16)]
        assert deploy.drop_passive_starts(zone, DOWNTOWN, [HBK], "south") == [(8, 16), (3, 16)]

    def test_per_strip(self, synth):
        """A corner hex belongs to two strips and is judged per strip."""
        north = [(1, 1), (5, 0)]
        west = [(1, 1), (0, 16)]
        assert deploy.drop_passive_starts(north, DOWNTOWN, [URBIE], "north") == [(5, 0)]
        assert deploy.drop_passive_starts(west, DOWNTOWN, [URBIE], "west") == [(1, 1)]
        assert deploy.drop_passive_starts(north, DOWNTOWN, [URBIE], "south") == north

    def test_never_empties_a_zone(self):
        zone = [(9, 15), (10, 15)]
        assert deploy.drop_passive_starts(zone, DOWNTOWN, [HBK], "south") == zone

    def test_union_over_opponents(self, synth):
        zone = [(3, 16), (4, 15), (15, 9)]
        assert deploy.drop_passive_starts(zone, DOWNTOWN, [HBK, URBIE], "south") == [(4, 15), (15, 9)]


class TestBaseZones:
    @pytest.mark.parametrize("axis", ["ns", "ew"])
    def test_env_zones_are_the_base_zones_on_an_open_board(self, axis):
        env = _env(HBK, WOODLAND, deploy_axis=axis)
        a, b = deploy.base_zones(env._game.board, env.board_width, env.board_height, axis)
        assert (a, b) == (env._zone_a, env._zone_b)
        assert env._opp_zone_a == env._zone_a and env._opp_zone_b == env._zone_b


class TestEnvZones:
    def test_default_cuts_the_cul_de_sac_starts(self):
        env = _env(HBK, DOWNTOWN)
        assert CUL_DE_SAC <= set(env._zone_b)                  # the RL-side list is untouched
        assert set(env._opp_zone_b) == set(env._zone_b) - CUL_DE_SAC
        assert env._opp_zone_a == env._zone_a
        for seed in range(60):
            env.reset(seed=seed)
            assert env._game.deploy_hexes[1] not in CUL_DE_SAC

    def test_switch_restores_the_old_zone(self):
        env = _env(HBK, DOWNTOWN, exclude_passive_opponent_starts=False)
        assert env._opp_zone_b == env._zone_b and CUL_DE_SAC <= set(env._opp_zone_b)
        seen = set()
        for seed in range(200):
            env.reset(seed=seed)
            seen.add(env._game.deploy_hexes[1])
        assert seen & CUL_DE_SAC

    def test_rl_start_is_the_same_draw_with_and_without(self):
        on, off = _env(HBK, DOWNTOWN), _env(HBK, DOWNTOWN, exclude_passive_opponent_starts=False)
        for seed in range(30):
            on.reset(seed=seed)
            off.reset(seed=seed)
            assert on._game.deploy_hexes[0] == off._game.deploy_hexes[0]

    def test_urbanmech_zone_loses_only_the_sw_corner(self):
        """Its south strip is a continuum (no margin cut); the corner (0,16) is a
        Java-confirmed parking start (2026-12-06): 22 -> 21 south starts."""
        env = _env(URBIE, DOWNTOWN)
        assert env._opp_zone_a == env._zone_a
        assert SW_CORNER in env._zone_b and len(env._zone_b) == 22
        assert env._opp_zone_b == [h for h in env._zone_b if h != SW_CORNER]
        for seed in range(60):
            env.reset(seed=seed)
            assert env._game.deploy_hexes[1] != SW_CORNER

    def test_sw_corner_is_out_of_reach_for_heavier_rl_units(self):
        """The corner is in a zone only when every unit of the game can leave it
        (``connected_deploy_hexes``): with a Hunchback (or Trebuchet, Preta,
        Locust) on the RL side it was never a start, so the cut changes nothing."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            env = MegaMekSimEnv(config=MegaMekConfig(rl_unit=HBK, opponent_unit=URBIE, board=DOWNTOWN,
                                                     megamek_dir="../megamek", randomize_start=True,
                                                     max_bv_ratio=0))
        assert SW_CORNER not in env._zone_b and env._opp_zone_b == env._zone_b

    def test_filter_is_keyed_by_the_opponent_unit(self):
        """Asymmetric pairing: an UrbanMech RL unit against a Hunchback has the
        Hunchback's cut; a Hunchback against an UrbanMech has none."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a = MegaMekSimEnv(config=MegaMekConfig(rl_unit=URBIE, opponent_unit=HBK, board=DOWNTOWN,
                                                   megamek_dir="../megamek", randomize_start=True,
                                                   max_bv_ratio=0))
            b = MegaMekSimEnv(config=MegaMekConfig(rl_unit=HBK, opponent_unit=URBIE, board=DOWNTOWN,
                                                   megamek_dir="../megamek", randomize_start=True,
                                                   max_bv_ratio=0))
        assert set(a._zone_b) - set(a._opp_zone_b) == CUL_DE_SAC
        assert b._opp_zone_b == b._zone_b

    def test_swapped_sides_use_the_north_list(self, synth):
        """The opponent drawn on the north strip is filtered with the north list."""
        env = _env(URBIE, DOWNTOWN, swap_start_sides=True)
        assert set(env._zone_a) - set(env._opp_zone_a) == {(1, 1)}
        assert env._opp_zone_b == env._zone_b                  # south list of the synthetic table: empty
        north = 0
        for seed in range(80):
            env.reset(seed=seed)
            assert env._game.deploy_hexes[1] != (1, 1)
            north += env._game.deploy_hexes[1][1] < 2
        assert 0 < north < 80

    def test_east_west_axis_uses_the_west_and_east_lists(self, synth):
        env = _env(URBIE, DOWNTOWN, deploy_axis="ew", swap_start_sides=True)
        assert set(env._zone_a) - set(env._opp_zone_a) == {(0, 16)}       # west list
        assert (1, 1) in env._opp_zone_a                                  # north-only cut: kept
        env = _env(HBK, DOWNTOWN, deploy_axis="ew")
        assert set(env._zone_b) - set(env._opp_zone_b) == {(15, 9)}       # east list

    def test_open_board_deployments_unchanged(self):
        on, off = _env(HBK, WOODLAND), _env(HBK, WOODLAND, exclude_passive_opponent_starts=False)
        for seed in range(30):
            on.reset(seed=seed)
            off.reset(seed=seed)
            assert on._game.deploy_hexes == off._game.deploy_hexes

    def test_missing_board_means_no_filter(self, monkeypatch):
        monkeypatch.setattr(deploy, "_passive_table", lambda: {})
        env = _env(HBK, DOWNTOWN)
        assert env._opp_zone_b == env._zone_b

    def test_config_default_and_roundtrip(self, tmp_path):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cfg = MegaMekConfig()
            assert cfg.exclude_passive_opponent_starts is True
            cfg.exclude_passive_opponent_starts = False
            cfg.save(tmp_path / "c.yaml")
            assert MegaMekConfig.load(tmp_path / "c.yaml").exclude_passive_opponent_starts is False


class TestSavedConfigs:
    def test_old_checkpoint_config_loads_off(self):
        """A config saved before the key existed trained on the old zones."""
        import dataclasses
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            d = dataclasses.asdict(MegaMekConfig(board=DOWNTOWN, randomize_start=True))
            del d["exclude_passive_opponent_starts"]
            d["critic_obs_size"] = 7                                  # unknown keys dropped
            assert MegaMekConfig.from_saved(d).exclude_passive_opponent_starts is False
            d["exclude_passive_opponent_starts"] = True
            assert MegaMekConfig.from_saved(d).exclude_passive_opponent_starts is True

    def test_hand_written_yaml_gets_the_default(self, tmp_path):
        (tmp_path / "c.yaml").write_text(f"board: '{DOWNTOWN}'\nrandomize_start: true\n")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert MegaMekConfig.load(tmp_path / "c.yaml").exclude_passive_opponent_starts is True


class TestZoneRecords:
    def test_summary_names_flag_sizes_and_cut(self):
        env = _env(HBK, DOWNTOWN)
        z = env.deploy_zone_summary()
        assert z["exclude_passive_opponent_starts"] is True and z["axis"] == "ns"
        assert z["opp_zone_sizes"]["south"] == z["rl_zone_sizes"]["south"] - 6
        assert {tuple(h) for h in z["opp_excluded"]["south"]} == CUL_DE_SAC
        off = _env(HBK, DOWNTOWN, exclude_passive_opponent_starts=False).deploy_zone_summary()
        assert off["opp_excluded"] == {"north": [], "south": []} and off["hash"] != z["hash"]
        json.dumps(z)

    def test_static_summary_equals_the_env_one(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cfg = MegaMekConfig(rl_unit=HBK, opponent_unit=HBK, board=DOWNTOWN,
                                megamek_dir="../megamek", randomize_start=True)
        assert MegaMekSimEnv.zone_summary_for_config(cfg) == {DOWNTOWN: _env(HBK, DOWNTOWN).deploy_zone_summary()}
        cfg.randomize_start = False
        assert MegaMekSimEnv.zone_summary_for_config(cfg) is None

    def test_survey_table_marks_changed_and_mixed_zones(self):
        sys.path.insert(0, str(REPO / "tools" / "analysis"))
        import survey_table
        z_on = _env(HBK, DOWNTOWN).deploy_zone_summary()
        z_wood = _env(HBK, WOODLAND).deploy_zone_summary()
        assert survey_table.zones_tag({"deploy_zones": z_wood}) == "old"
        assert survey_table.zones_tag({"deploy_zones": z_on}).startswith("cut6-")
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
        assert survey_table.zones_tag({"git": {"megamek_gym": {"commit": head}}}) == "44d9392"
        old = "cc0c0bdbc630eb144afcf1dd0faf6253bcb350dc"            # a survey-era commit
        if survey_table._has_first_filter(old) is not None:
            assert survey_table.zones_tag({"git": {"megamek_gym": {"commit": old}}}) == "old"
        ev = lambda tag: (1, 50.0, 1, 1, 0, 10.0, tag)
        assert survey_table.zones_marker({"evs": [ev("old"), ev("old")]}) == ""
        assert survey_table.zones_marker({"evs": [ev("old"), ev("cut6-x")]}) == "‡"
        assert survey_table.zones_marker({"evs": [ev("cut6-x")]}) == "†"
        assert survey_table.zones_marker({"evs": [ev("44d9392")]}) == "§"


class TestMeasurement:
    """The tool's game: Princess against a unit that stands still."""

    def test_passive_start_never_gets_line_of_sight(self):
        from tools.analysis.princess_start_hexes import load_board, play
        board, _, _ = load_board(DOWNTOWN)
        g = play(board, HBK, (12, 15), (8, 0), max_rounds=40, seed=1)
        assert g["first_los"] is None and g["rounds"] >= 40 and g["outcome"] == "DRAW"
        # (10, 13) since the MoveToContact port (2026-11-28): she keeps moving
        # inside the pocket; (9, 12) or (10, 12) before
        assert tuple(g["opp_end"]) == (10, 13)

    def test_normal_start_comes_into_sight(self):
        from tools.analysis.princess_start_hexes import load_board, play
        board, _, _ = load_board(DOWNTOWN)
        g = play(board, HBK, (3, 16), (8, 0), max_rounds=40, seed=1)
        assert g["first_los"] is not None and g["first_los"] <= 12

    def test_spread_and_strips(self):
        from tools.analysis.princess_start_hexes import load_board, spread, zone_pairs
        assert spread(list(range(10)), 4) == [0, 3, 6, 9] and spread([1, 2], 6) == [1, 2]
        board, w, h = load_board(DOWNTOWN)
        pairs = zone_pairs(board, w, h, HBK)
        assert [p[0] for p in pairs] == ["north", "south", "west", "east"]
        south = next(p for p in pairs if p[0] == "south")
        assert len(south[1]) == 19 and len(south[2]) == 18     # the sealed pocket is already out

    def test_cli_measure_and_build(self, tmp_path):
        out = tmp_path / "starts"
        r = subprocess.run([sys.executable, "tools/analysis/princess_start_hexes.py", "measure",
                            "--out", str(out), "--units", "Jenner", "--boards", "Downtown",
                            "-k", "2", "--max-rounds", "12", "--workers", "1"],
                           cwd=REPO, capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stderr[-2000:]
        from tools.analysis.princess_start_hexes import sim_commit
        raw = json.loads(next(out.glob("*.json")).read_text())
        assert raw["rep0"] == 0 and raw["sim_commit"] == sim_commit()
        r = subprocess.run([sys.executable, "tools/analysis/princess_start_hexes.py", "build", str(out),
                            "--json", str(tmp_path / "t.json")],
                           cwd=REPO, capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stderr[-2000:]
        table = json.loads((tmp_path / "t.json").read_text())
        cell = table[DOWNTOWN]["Jenner JR7-D"]
        assert sum(len(m) for m in cell["measured"].values()) > 50 and cell["k"] == 2
        assert set(cell["excluded"]) == {"north", "south", "west", "east"}

    # one hex per test item (~50 s each alone): the two run on separate xdist workers
    @pytest.mark.parametrize("hx", [(11, 16), (12, 16)])
    def test_data_file_reproduces_the_tool(self, hx, monkeypatch):
        """Two hexes of one strip re-measured with the file's settings give the
        stored counts exactly (Downtown Jenner, south: one cut, one kept).
        The file was measured before Princess's closing incentive (T-214),
        unmoved-enemy discounts (T-332), physical terms (T-213), combat
        posture (T-330), long-range destinations and her tie-break port
        (T-335), and before her search took Java's building steps (T-454):
        re-measured under that rank and search (``pre_merge``'s ``closing``,
        ``unmoved``, ``physical``, ``posture`` and ``bsteps`` switches, the
        pre-merge long-range search, and the former tie stand-in,
        ``pre_tie_port``; each hex differs without ``posture``, and without
        ``bsteps``: ``test_the_building_steps_differ``) until the file is
        re-measured after the rank-term batch (TODO.md T-400, T-385; with it:
        143 and 119 games, one more each than stored). Also before her building
        hazard (``princess_hazard.building_hazard``, integ-1217a): switched off
        here, with it (12, 16) holds 102 games of one count, not 101."""
        from tests.sim_validation.pre_merge import pre_merge_rules
        pre_merge_rules(monkeypatch, cover=False, jump_water=False, unmoved=True, posture=True,
                        bsteps=True)
        from megamek_gym.sim import princess_hazard
        monkeypatch.setattr(princess_hazard, "building_hazard", lambda *a: 0.0)
        from tests.sim_validation.pre_merge import pre_merge_longrange
        pre_merge_longrange(monkeypatch)  # the pre-merge long-range search (2026-12-16-port-longrange-destinations)
        from tests.sim_validation.pre_tie_port import old_tie_rule
        old_tie_rule(monkeypatch)
        from tools.analysis.princess_start_hexes import (
            JAVA_PARKING, hex_stats, load_board, measure_hex, zone_pairs)
        data = json.loads(deploy.PASSIVE_STARTS_FILE.read_text())
        jenner = "Jenner JR7-D"
        board, w, h = load_board(DOWNTOWN)
        _, zone, other = next(p for p in zone_pairs(board, w, h, jenner) if p[0] == "south")
        stored = data["measured"][DOWNTOWN][jenner]["south"]
        assert hx in zone
        games = measure_hex(board, jenner, hx, other, data["k"][0], data["max_rounds"][0],
                            data.get("reps", {}).get(DOWNTOWN, {}).get(jenner, 1))
        assert hex_stats({"games": games}, JAVA_PARKING[DOWNTOWN]) == stored[f"{hx[0]},{hx[1]}"], hx

    def test_the_building_steps_differ(self, monkeypatch):
        """With her search's building steps (T-454; no ``bsteps`` switch) the
        stored hex (11, 16) no longer reproduces: 143 games for the stored
        142, 124 for 123 (measured 2026-12-16): the ``bsteps`` switch is
        load-bearing."""
        from tests.sim_validation.pre_merge import pre_merge_rules
        pre_merge_rules(monkeypatch, cover=False, jump_water=False, unmoved=True, posture=True)
        from tests.sim_validation.pre_merge import pre_merge_longrange
        pre_merge_longrange(monkeypatch)
        from tests.sim_validation.pre_tie_port import old_tie_rule
        old_tie_rule(monkeypatch)
        from tools.analysis.princess_start_hexes import (
            JAVA_PARKING, hex_stats, load_board, measure_hex, zone_pairs)
        data = json.loads(deploy.PASSIVE_STARTS_FILE.read_text())
        jenner, hx = "Jenner JR7-D", (11, 16)
        board, w, h = load_board(DOWNTOWN)
        _, _zone, other = next(p for p in zone_pairs(board, w, h, jenner) if p[0] == "south")
        stored = data["measured"][DOWNTOWN][jenner]["south"]["11,16"]
        games = measure_hex(board, jenner, hx, other, data["k"][0], data["max_rounds"][0],
                            data.get("reps", {}).get(DOWNTOWN, {}).get(jenner, 1))
        got = hex_stats({"games": games}, JAVA_PARKING[DOWNTOWN])
        assert stored == [142, 180, 123] and got == [143, 180, 124]


def _cell(rep0=0, reps=1, commit="a" * 40, hexes=("1,0", "2,0"), board=DOWNTOWN, unit=HBK, quiet=True):
    game = {"first_los": None if quiet else 3, "opp_end": [9, 12]}
    return {"board": board, "unit": unit, "k": 2, "max_rounds": 12, "reps": reps, "rep0": rep0,
            "sim_commit": commit, "seconds": 1.0,
            "strips": {"south": {h: {"hex": [int(c) for c in h.split(",")], "games": [dict(game)] * reps}
                                 for h in hexes}}}


class TestMerge:
    """`merge` adds a later --rep0 run only when it follows on exactly; all or nothing."""

    def _dirs(self, tmp_path, base_cells, extra_cells):
        out, extra = tmp_path / "out", tmp_path / "extra"
        for d, cells in ((out, base_cells), (extra, extra_cells)):
            d.mkdir()
            for name, cell in cells.items():
                if cell is not None:
                    (d / name).write_text(json.dumps(cell))
        return out, extra

    def _merge(self, out, extra, *flags):
        from tools.analysis.princess_start_hexes import main
        return main(["merge", str(out), str(extra), *flags])

    def test_merges_same_commit(self, tmp_path):
        out, extra = self._dirs(tmp_path, {"c.json": _cell()}, {"c.json": _cell(rep0=1, reps=2, quiet=False)})
        assert self._merge(out, extra) == 0
        cell = json.loads((out / "c.json").read_text())
        assert cell["reps"] == 3 and cell["rep0"] == 0 and cell["sim_commit"] == "a" * 40
        assert [len(v["games"]) for v in cell["strips"]["south"].values()] == [3, 3]
        assert not list(out.glob("*.merge-tmp"))

    def test_different_commits_refused(self, tmp_path):
        out, extra = self._dirs(tmp_path, {"c.json": _cell()}, {"c.json": _cell(rep0=1, commit="b" * 40)})
        before = (out / "c.json").read_text()
        assert self._merge(out, extra) == 1
        assert self._merge(out, extra, "--allow-unknown-commit") == 1     # known commits must agree
        assert (out / "c.json").read_text() == before

    @pytest.mark.parametrize("base_commit, extra_commit", [
        (None, "a" * 40), ("a" * 40, None), ("a" * 40, "a" * 40 + "+dirty"), (None, None)])
    def test_unknown_or_dirty_commit_needs_the_flag(self, tmp_path, base_commit, extra_commit):
        base = _cell(commit=base_commit)
        if base_commit is None:
            del base["sim_commit"]                       # a cell written before the field existed
        out, extra = self._dirs(tmp_path, {"c.json": base}, {"c.json": _cell(rep0=1, commit=extra_commit)})
        before = (out / "c.json").read_text()
        assert self._merge(out, extra) == 1
        assert (out / "c.json").read_text() == before
        assert self._merge(out, extra, "--allow-unknown-commit") == 0
        cell = json.loads((out / "c.json").read_text())
        assert cell["reps"] == 2 and cell["sim_commit"] is None
        assert cell["sim_commit_unverified"] == [base_commit, extra_commit]

    def test_hex_set_must_match(self, tmp_path):
        out, extra = self._dirs(tmp_path, {"c.json": _cell()}, {"c.json": _cell(rep0=1, hexes=("1,0",))})
        assert self._merge(out, extra) == 1
        assert json.loads((out / "c.json").read_text())["reps"] == 1

    def test_streams_must_follow_on(self, tmp_path):
        out, extra = self._dirs(tmp_path, {"c.json": _cell(reps=2)}, {"c.json": _cell(rep0=1)})
        assert self._merge(out, extra) == 1

    def test_all_or_nothing(self, tmp_path):
        """One bad cell (or one without a base) and no cell is written."""
        out, extra = self._dirs(tmp_path, {"a.json": _cell(), "b.json": _cell()},
                                {"a.json": _cell(rep0=1), "b.json": _cell(rep0=1, commit="b" * 40)})
        before = {p.name: p.read_text() for p in out.glob("*.json")}
        assert self._merge(out, extra) == 1
        assert {p.name: p.read_text() for p in out.glob("*.json")} == before
        (extra / "b.json").unlink()
        (extra / "z.json").write_text(json.dumps(_cell(rep0=1)))
        assert self._merge(out, extra) == 1
        assert {p.name: p.read_text() for p in out.glob("*.json")} == before

    def test_build_refuses_an_unmerged_extension(self, tmp_path):
        from tools.analysis.princess_start_hexes import main, summarize
        d = tmp_path / "cells"
        d.mkdir()
        (d / "c.json").write_text(json.dumps(_cell(rep0=1)))
        with pytest.raises(ValueError, match="rep0"):
            summarize(d)
        assert main(["build", str(d)]) == 1
        (d / "c.json").write_text(json.dumps(_cell()))
        assert summarize(d)[DOWNTOWN][HBK]["reps"] == 1

    def test_measure_records_the_commit(self):
        from tools.analysis.princess_start_hexes import sim_commit
        c = sim_commit()
        assert c is not None and len(c.split("+")[0]) == 40
