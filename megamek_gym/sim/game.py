"""Game loop: phase sequencing, initiative, turn management."""

from __future__ import annotations

import copy
import random

from megamek_gym.sim.board import BOARD, Board
from megamek_gym.sim.breach import set_locations_exposure
from megamek_gym.sim.deploy import deployment_facings
from megamek_gym.sim.firing import d6
from megamek_gym.sim.game_combat import RL_PHYSICAL_MODES, CombatPhaseMixin
from megamek_gym.sim.game_movement import MovementPhaseMixin
from megamek_gym.sim.game_psr import PsrMixin
from megamek_gym.sim import obs_los
from megamek_gym.sim.los import JavaSideLos, LazyLosTable, LosTable
from megamek_gym.sim.princess_heatmap import EnemyHeatMap, FriendlyHeatMap
from megamek_gym.sim.princess_posture import PostureResolver
from megamek_gym.sim.princess_morale import check_morale
from megamek_gym.sim.movement import enumerate_moves
from megamek_gym.sim.unit import UNIT_TEMPLATES, Unit
from megamek_gym.sim.elevation import place as place_unit

# Pristine LOS tables keyed by id(pristine Board).  A LosTable is a pure
# function of terrain, built on the pristine board itself (which no Game
# mutates: Game.board is always a snapshot), so every Game on the same
# pristine board (parallel envs, tests, search workers in one process) can
# share the generation-0 table.  The ~2-5 s build itself is cached by board
# content, in-process and on disk (los.cached_table_arrays).  The Board is
# kept in the entry to guard id() reuse.
_PRISTINE_LOS_CACHE: dict[int, tuple[Board, LosTable]] = {}


def _cached_pristine_los(board: Board) -> LosTable | None:
    entry = _PRISTINE_LOS_CACHE.get(id(board))
    return entry[1] if entry is not None and entry[0] is board else None


class Game(PsrMixin, MovementPhaseMixin, CombatPhaseMixin):
    """Manages a 1vN mech game (1 RL unit vs N opponents)."""

    #: The opponents fire as Java's Princess does, aimed shots at an immobile
    #: target included (``declare_fire(aim=True)``). A replay of a Java dual-bot
    #: game sets it False: there both sides are RL clients firing through
    #: ``PrincessFireProxy``, which never aims.
    opponent_aims = True

    def __init__(
        self,
        rl_unit_name: str = "Trebuchet TBT-5S",
        opponent_unit_names: list[str] | str = "Trebuchet TBT-5S",
        rl_start: tuple[int, int] = (14, 1),
        opp_starts: list[tuple[int, int]] | tuple[int, int] = (1, 15),
        max_rounds: int = 40,
        rng: random.Random | None = None,
        board: Board | None = None,
        allow_sprint: bool = False,
        opponent_move_epsilon: float = 0.0,
        opponent_move_top_k: int = 0,
        rl_physical: str = "none",
    ) -> None:
        self._pristine_board: Board = board if board is not None else BOARD
        self.board: Board = self._pristine_board.snapshot()
        self.max_rounds = max_rounds
        self.rng = rng or random.Random()
        # Princess's friendly heat map: her herding anchor (princess_heatmap),
        # and her morale state, which decides the BV it weighs a move with
        # (princess_morale)
        self.princess_heatmap = FriendlyHeatMap()
        # her enemy heat map: her long-range destinations under MoveToContact
        # (princess_heatmap.EnemyHeatMap, princess_longrange.contact_destinations)
        self.princess_enemy_heatmap = EnemyHeatMap()
        self.princess_broken: set[int] = set()
        self.princess_round_bv: dict[int, int] = {}
        # Her combat posture across rounds (princess_posture; T-330)
        self.princess_posture = PostureResolver()
        self.allow_sprint = allow_sprint
        # Robustness probe (MegaMekConfig.opponent_move_epsilon): with this
        # probability the opponent takes a uniform pick among its top-k scored
        # moves (k = 0: all legal moves) instead of Princess's best.
        self.opponent_move_epsilon = opponent_move_epsilon
        self.opponent_move_top_k = opponent_move_top_k
        # The RL unit's kick / punch (MegaMekConfig.rl_physical, game_combat
        # RL_PHYSICAL_MODES): "none" = it never attacks physically; "princess"
        # = it declares Princess's own choice for it. A caller may set
        # ``rl_physical_policy``, a hook ``(game, RLPhysicalPhase) -> option |
        # None`` called in each physical phase in which the RL unit has an
        # option, which decides instead of the mode. The hook is the caller's,
        # not game state: ``clone`` leaves it unset.
        if rl_physical not in RL_PHYSICAL_MODES:
            raise ValueError(f"rl_physical must be one of {RL_PHYSICAL_MODES}, "
                             f"got {rl_physical!r}")
        self.rl_physical = rl_physical
        self.rl_physical_policy = None
        # Tools only (melee_variants nophys arm): False = Princess's units
        # never attack physically
        self.princess_physical = True
        # The RL unit's physical turn of the phase just played, for the round
        # log (options, rule choice, declaration); None when not looked at
        self._last_rl_physical: dict | None = None
        self._rl_firing_this_round: dict | None = None

        # LOS table: computed once for the pristine board, reused across
        # resets.  Recomputed on-demand if terrain changes (building collapse).
        self._pristine_los_table: LosTable | None = _cached_pristine_los(self._pristine_board)
        self._los_table: LosTable | None = self._pristine_los_table

        # Normalize opponent args to lists
        if isinstance(opponent_unit_names, str):
            opponent_unit_names = [opponent_unit_names]
        if isinstance(opp_starts, tuple) and len(opp_starts) == 2 and isinstance(opp_starts[0], int):
            opp_starts = [opp_starts]

        # Unit setup
        self._rl_start = rl_start
        self._opp_starts = opp_starts

        # Create units
        rl_tmpl = UNIT_TEMPLATES[rl_unit_name]
        self.rl_unit = Unit(template=rl_tmpl, entity_id=1, owner=0)
        self.opp_units: list[Unit] = []
        for i, name in enumerate(opponent_unit_names):
            tmpl = UNIT_TEMPLATES[name]
            self.opp_units.append(Unit(template=tmpl, entity_id=i + 2, owner=1))

        # Game state
        self.round: int = 0
        self.rl_moves_first: bool = False
        self.terminated: bool = False
        self.truncated: bool = False
        self.game_outcome: str | None = None

        # Post-movement enemy position tracking (per opponent)
        self.prev_round_enemy_x: list[int] = [-1] * len(self.opp_units)
        self.prev_round_enemy_y: list[int] = [-1] * len(self.opp_units)
        self.prev_round_enemy_facing: list[int] = [-1] * len(self.opp_units)

        # Board observation data (cached, never changes)
        self._board_hexes: list[dict] | None = None

        # Cached RL legal moves for the current observation
        # (avoids re-enumerating in step())
        self._cached_rl_moves: list[dict] = []

        # Agent-controlled firing target (None=heuristic, 0=no_fire, 1+=opp index)
        self._fire_target: int | None = None

        # Firing report from previous round (included in next observation)
        self._last_firing_report: dict | None = None

        # Round event log for transcript/game viewer
        self.round_log: list[dict] = []
        self._last_initiative: dict = {}

        # Opponents that lost initiative move before the RL unit is asked
        # (_open_round); step() then only moves the RL unit.
        self._opp_moved: bool = False
        self._pending_opp_move_infos: list[dict | None] = []
        # Units (entity ids) that stepped aside from a skid this movement
        # phase and move next (game_movement._skid_into_unit)
        self._skid_avoiders: list[int] = []

        # Deployment hexes and facings of the current game, RL unit first.
        # After reset() an opponent that moves first in round 1 is no longer
        # on its hex nor facing its deployment facing.
        self.deploy_hexes: list[tuple[int, int]] = []
        self.deploy_facings: list[int] = []
        # The deployment initiative of the current game (T-880): its rolls,
        # and whether the RL unit deployed first
        self.deploy_initiative: dict = {}
        self.rl_deploys_first: bool = False

    #: MegaMekConfig.obs_los_rule (set by MegaMekSimEnv): the observation's line
    #: of sight / cover at the firing rule's heights (sim/obs_los.py) instead of
    #: the standing table. Carried by ``clone`` (copy.copy).
    obs_los_rule: bool = False
    #: MegaMekConfig.obs_divided_java (set by MegaMekSimEnv): the observation's
    #: line of sight / cover takes Java's side on a divided line
    #: (``obs_los_table``; T-023). False (the class default, for games made
    #: without the env): either side's cover, as the table. Carried by ``clone``.
    obs_divided_java: bool = False

    @property
    def obs_los_table(self):
        """The line-of-sight table the observation reads: ``los_table``, or
        under ``obs_divided_java`` its ``los.JavaSideLos`` view (Java's side
        on divided lines). Never read by the rules or Princess."""
        table = self.los_table
        return JavaSideLos.of(table) if self.obs_divided_java else table

    @property
    def opp_unit(self) -> Unit:
        """Backward compat: first opponent unit."""
        return self.opp_units[0]

    @property
    def los_table(self) -> LosTable:
        """The LOS table of the current terrain: the pristine table (eager,
        shared) while the board is untouched, else a ``LazyLosTable`` made at
        the first read after each terrain change (a collapse bumps the
        board's ``_terrain_generation``). A lazy table computes on its own
        snapshot of the terrain it was made for, so a clone sharing it
        (``clone``) reads that terrain whatever the live board does next."""
        table = self._los_table
        gen = self.board._terrain_generation
        if table is not None and table._terrain_generation == gen:
            return table
        if self._pristine_los_table is None:
            self._pristine_los_table = LosTable(self._pristine_board)
            _PRISTINE_LOS_CACHE[id(self._pristine_board)] = (
                self._pristine_board, self._pristine_los_table)
        if gen == self._pristine_los_table._terrain_generation:
            table = self._pristine_los_table
        else:
            table = LazyLosTable(self.board)
        self._los_table = table
        return table

    @property
    def board_hexes(self) -> list[dict]:
        if self._board_hexes is None:
            self._board_hexes = self.board.to_obs_hexes()
        return self._board_hexes

    def reset(self, seed: int | None = None,
              rl_start: tuple[int, int] | None = None,
              opp_starts: list[tuple[int, int]] | tuple[int, int] | None = None) -> dict:
        """Reset the game to initial state. Returns the first observation.

        Args:
            seed: Optional RNG seed.
            rl_start: Override RL starting position for this game.
            opp_starts: Override opponent starting position(s) for this game.
        """
        if seed is not None:
            self.rng = random.Random(seed)
        # A new Princess every game (RLGameRunner.replacePrincess): an empty
        # map, no broken unit
        self.princess_heatmap = FriendlyHeatMap()
        self.princess_enemy_heatmap = EnemyHeatMap()
        self.princess_broken = set()
        self.princess_round_bv = {}
        self.princess_posture = PostureResolver()

        # Fresh board snapshot each game so collapses don't leak between games
        self.board = self._pristine_board.snapshot()
        self._los_table = self._pristine_los_table
        self._board_hexes = None

        self.rl_unit.reset_state()
        for opp in self.opp_units:
            opp.reset_state()

        # Use overrides if provided, else fall back to construction-time defaults
        rl_pos = rl_start or self._rl_start

        # Normalize opp_starts
        if opp_starts is None:
            opp_positions = self._opp_starts
        elif isinstance(opp_starts, tuple) and len(opp_starts) == 2 and isinstance(opp_starts[0], int):
            opp_positions = [opp_starts]
        else:
            opp_positions = list(opp_starts)

        # Java's deployment phase (round 0, T-880): its own initiative roll
        # decides who deploys first; the RL unit faces the board centre, a
        # Princess unit the RL unit if it has deployed, else the centre
        # (deploy.deployment_facings). The round-1 initiative follows.
        self.rl_deploys_first = self._roll_deployment_initiative()
        opp_hexes = [tuple(opp_positions[i] if i < len(opp_positions) else opp_positions[-1])
                     for i in range(len(self.opp_units))]
        rl_facing, opp_facings = deployment_facings(
            self.board.width, self.board.height, tuple(rl_pos), opp_hexes,
            self.rl_deploys_first, self.princess_controls_opponents)
        self.rl_unit.deploy(rl_pos[0], rl_pos[1], rl_facing)
        place_unit(self.rl_unit, self.board, rl_pos[0], rl_pos[1])
        self.deploy_hexes = [(rl_pos[0], rl_pos[1])]
        self.deploy_facings = [rl_facing]

        for opp, opp_pos, opp_facing in zip(self.opp_units, opp_hexes, opp_facings):
            opp.deploy(opp_pos[0], opp_pos[1], opp_facing)
            place_unit(opp, self.board, opp_pos[0], opp_pos[1])
            self.deploy_hexes.append((opp_pos[0], opp_pos[1]))
            self.deploy_facings.append(opp_facing)

        # Exposure of each unit's locations where it deploys (Java
        # DeploymentProcessor.java:356 -> doSetLocationsExposure): the legs of
        # a mek deployed in depth-1 water are WET from the start
        for u in (self.rl_unit, *self.opp_units):
            set_locations_exposure(u, self._fall_water_depth(u.x, u.y))

        self.round = 1
        self.terminated = False
        self.truncated = False
        self.game_outcome = None
        self.prev_round_enemy_x = [-1] * len(self.opp_units)
        self.prev_round_enemy_y = [-1] * len(self.opp_units)
        self.prev_round_enemy_facing = [-1] * len(self.opp_units)


        self._last_firing_report = None
        self._rl_firing_this_round = None
        self.round_log = []
        self._last_initiative = {}

        self._roll_initiative()
        return self._open_round()

    def clone(self, seed: int) -> "Game":
        """Independent copy of the current game state for search rollouts.

        Shares immutable data by reference (pristine board, LOS table, unit
        templates, the ``board_hexes`` cache, and the legal-move dicts in
        ``_cached_rl_moves``, which ``step()`` only reads) and copies every
        piece of mutable state (board terrain arrays, units, per-opponent
        position tracking, initiative record).  The clone gets a fresh
        ``random.Random(seed)`` so rollouts never touch the live game's RNG
        stream, and an empty ``round_log``.

        Call between an observation and ``step()`` so the clone's cached
        legal moves are the list the agent saw; a move index chosen for the
        live game is then valid on the clone.  In a round the opponents move
        first they have already moved at that point (``_open_round``), and the
        clone carries their move records for its round log.

        A building collapse inside a clone bumps the clone's terrain
        generation and gives the clone its own lazy LOS table
        (``LazyLosTable``, pairs computed on first read); the live game's
        table is unaffected, and a lazy table the clone shares keeps the
        terrain it was made for when the live board changes again.
        """
        c = copy.copy(self)
        c.board = self.board.snapshot()
        # Board.snapshot() resets _terrain_generation to 0.  Restore it so
        # the shared LOS table (tagged with the live generation) stays valid
        # and the los_table property does not rebuild it on first access.
        c.board._terrain_generation = self.board._terrain_generation
        # UnitTemplate is a NamedTuple holding dicts, so deepcopy would copy
        # it; seeding the memo keeps every clone on the shared template.
        memo = {id(u.template): u.template for u in (self.rl_unit, *self.opp_units)}
        c.rl_unit = copy.deepcopy(self.rl_unit, memo)
        c.opp_units = [copy.deepcopy(o, memo) for o in self.opp_units]
        c.rng = random.Random(seed)
        c.round_log = []
        c._cached_rl_moves = list(self._cached_rl_moves)
        c.prev_round_enemy_x = list(self.prev_round_enemy_x)
        c.prev_round_enemy_y = list(self.prev_round_enemy_y)
        c.prev_round_enemy_facing = list(self.prev_round_enemy_facing)
        c._last_initiative = dict(self._last_initiative)
        c._pending_opp_move_infos = list(self._pending_opp_move_infos)
        c._skid_avoiders = list(self._skid_avoiders)
        c._fire_target = None
        c.princess_heatmap = self.princess_heatmap.copy()
        c.princess_enemy_heatmap = self.princess_enemy_heatmap.copy()
        # the decision record of the pick under way is not state: Princess's
        # behaviour is decided anew at every decision (the tracker is cleared
        # when a movement phase begins, Princess.java:3129)
        c._princess_choice = None
        c._princess_choice_live = False
        c.princess_broken = set(self.princess_broken)
        c.princess_round_bv = dict(self.princess_round_bv)
        # her posture's closing window and last answer (a clone that lost them
        # would rank her moves under another posture)
        c.princess_posture = self.princess_posture.copy()
        # the caller's physical-phase hook stays with the caller's game; the
        # clone answers its RL physical turns on its mode (rl_physical)
        c.rl_physical_policy = None
        return c

    def _all_unit_hexes(self, exclude: Unit | None = None) -> set[tuple[int, int]]:
        """Return set of hexes occupied by all non-destroyed deployed units, excluding one."""
        hexes = set()
        for u in [self.rl_unit, *self.opp_units]:
            if u is exclude or u.destroyed or not u.deployed:
                continue
            hexes.add((u.x, u.y))
        return hexes

    # ------------------------------------------------------------------
    # Main game loop
    # ------------------------------------------------------------------

    def step(self, action: int, fire_target: int | None = None) -> dict:
        """Execute one step: movement (initiative order), firing, heat.

        Args:
            action: Index into cached legal moves.
            fire_target: Firing target selection (None=heuristic closest enemy,
                0=no fire, 1+=opponent index 1-based). Used when
                firing_mode="agent_target".

        Initiative loser moves first (disadvantaged — opponent sees your
        position before choosing theirs).  For 1vN with all opponents on
        one team, the Java proportional turn algorithm reduces to:
        loser-side moves all units, then winner-side moves all units.

        When the opponents lost initiative they have already moved: the
        observation this action answers was built after their move
        (``_open_round``), as Java asks the RL bot on its own turn.  The
        step then moves the RL unit only.
        """
        self._fire_target = fire_target
        # the firing report the observation this step returns carries is this
        # step's own: none when a side was destroyed before the firing phase
        # (nothing fires; the round is still played to its END, T-012) or on a
        # step after the game ended (the reward reads it: ExpectedDamageReward)
        self._last_firing_report = None
        if self.terminated or self.truncated:
            return self._build_terminal_observation()

        # Use cached RL moves (from the observation the agent saw)
        rl_moves = self._cached_rl_moves

        if not rl_moves:
            action = -1
        else:
            action = max(0, min(action, len(rl_moves) - 1))

        # --- Movement phase (order depends on initiative) ---
        # A unit destroyed or pushed off the board in the movement phase does
        # not end the game there (T-012): Java checks victory only in the END
        # phase (TWPhaseEndManager.java:341-367), so the units still to move
        # move (a dead unit's turn is gone: the server removes it from every
        # client at the end of its move, MovePathHandler.java:2095-2099; a
        # unit a skid destroys or pushes off the board before its turn loses
        # the turn, TWGameManager.java:5329-5333, 9801-9810), and the round is
        # played to its END check (_finish_round).
        if self._opp_moved:
            # Opponents lost initiative and moved before the observation
            # (_open_round); the RL unit answers their move.
            opp_move_infos = self._pending_opp_move_infos
            rl_move_info, action = self._move_rl(rl_moves, action)
        elif self.rl_moves_first:
            # RL lost initiative → moves first (disadvantaged)
            rl_move_info, action = self._move_rl(rl_moves, action)
            opp_move_infos = self._move_all_opponents(rl_has_moved=True)
        else:
            # Only when a caller set ``rl_moves_first = False`` by hand after
            # the observation was built (tests, tools): the opponents move
            # now, and the RL action is from the list enumerated before. An
            # RL unit they destroyed has no turn left.
            opp_move_infos = self._move_all_opponents(rl_has_moved=False)
            rl_move_info = None
            if not self.rl_unit.destroyed:
                rl_move_info, action = self._move_rl(rl_moves, action)
        return self._finish_round(rl_move_info, opp_move_infos)

    def _finish_round(self, rl_move_info: dict | None,
                      opp_move_infos: list[dict | None]) -> dict:
        """The round after every unit has moved: the movement phase's end,
        firing, physical, heat and the END check; then the next round up to
        the RL unit's movement turn (``_open_round``), or the terminal
        observation.  A unit destroyed earlier in the round takes no part:
        Java removes it from the game at the next phase change
        (``resetEntityPhase``, TWGameManager.java:1540-1580, called from
        TWPhasePreparationManager.java:215)."""
        self._opp_moved = False
        self._pending_opp_move_infos = []

        # End of the movement phase: its piloting rolls (20+ damage, a leg
        # flooded by a hull breach)
        self._resolve_movement_end(rl_move_info, opp_move_infos)

        # Capture post-movement enemy positions
        for i, opp in enumerate(self.opp_units):
            self.prev_round_enemy_x[i] = opp.x
            self.prev_round_enemy_y[i] = opp.y
            self.prev_round_enemy_facing[i] = opp.facing

        # --- Per-phase snapshots (built incrementally) ---
        phase_snapshots: dict[str, list[dict]] = {}
        phase_snapshots["post_movement"] = self._snapshot_all_units()

        # Firing phase (simultaneous)
        rl_firing, opp_firings = self._resolve_firing()
        phase_snapshots["post_firing"] = self._snapshot_all_units()

        # A side destroyed in any phase of the round does not end the game
        # there: Java checks victory only in the END phase
        # (TWPhaseEndManager END: resetEntityPhase, then gameManager.victory(),
        # TWPhaseEndManager.java:341-367; the RL harness ends the episode on
        # the VICTORY phase, RLGameRunner gamePhaseChange -> notifyGameOver,
        # RLGameRunner.java:538-541, and RewardCalculator.computeEpisodeReward
        # reads the units still in the game). The survivors play the rest of
        # the round: the physical phase (nothing to attack in it), the heat
        # phase (shutdown, the ammo roll at 19+, life-support damage) and the
        # end phase (suffocation, wake-up), so a hot killer can still lose its
        # unit: a draw.

        # Physical attack phase (after firing, before heat)
        # the RL unit's fire of this round, read by its physical turn (arms
        # fired, torso twist); _resolve_physical keeps its one-argument call
        self._rl_firing_this_round = rl_firing
        physical_results = self._resolve_physical(opp_firings)
        phase_snapshots["post_physical"] = self._snapshot_all_units()

        # Heat phase
        heat_events = self._resolve_heat()
        phase_snapshots["post_heat"] = self._snapshot_all_units()

        if self._check_game_end():
            self._append_round_log(rl_move_info, opp_move_infos, rl_firing, opp_firings,
                                   heat_events, physical_results=physical_results,
                                   phase_snapshots=phase_snapshots,
                                   rl_physical=self._last_rl_physical)
            return self._build_terminal_observation()

        # Log this round's events before advancing
        self._append_round_log(rl_move_info, opp_move_infos, rl_firing, opp_firings,
                               heat_events, physical_results=physical_results,
                               phase_snapshots=phase_snapshots,
                               rl_physical=self._last_rl_physical)

        # End of round (Java's end phase: Princess ages her heat map)
        self._princess_end_phase()
        self.rl_unit.clear_turn_state()
        for opp in self.opp_units:
            opp.clear_turn_state()
        self.round += 1

        if self.round > self.max_rounds:
            self.truncated = True
            self.game_outcome = "DRAW"
            return self._build_terminal_observation()

        self._roll_initiative()
        return self._open_round()

    def _open_round(self) -> dict:
        """Play the round up to the RL unit's movement turn; return what the
        RL side is asked to decide from.

        Java asks the RL bot for its move on its own turn
        (``RLBotClient.calculateMoveTurn``): when the opponents lost
        initiative they have moved by then, and the observation shows their
        new hex, facing and prone state, and legal moves enumerated around
        it.  So the opponents move here, before the observation is built.
        Their move records wait in ``_pending_opp_move_infos`` for the round
        log entry ``step()`` writes.

        The observation of such a round carries ``round_end``: the units and
        ``has_los_current`` as they were before the opponents moved, i.e. the
        state the previous round ended in.  Rewards are differences between
        consecutive end-of-round states (``MegaMekSimEnv._reward_view``), so
        a step is paid for its own round and nothing of the next.

        An opponent destroyed in its move (a fall, a breach, pushed off the
        board) does not end the game here (T-012): the RL unit is still asked
        for its move, as Java asks the RL bot (the stored dual-bot games:
        ``tests/test_round_end.py``), with the destroyed enemy in the
        observation (Java's client has removed it: the sim keeps the unit,
        flagged ``destroyed``, as in every terminal observation). When the
        opponents' move destroys the RL unit, Java takes its turn away and the
        round plays out without it: the terminal observation is returned and
        the round is logged with no RL movement.
        """
        self._opp_moved = False
        self._pending_opp_move_infos = []
        # units that stepped aside from a skid this phase and move next
        # (game_movement._skid_into_unit / _move_all_opponents)
        self._skid_avoiders = []
        # the building CF the movement phase starts with (Java's phase CF:
        # the collapse damage of a hex reads it; Board.begin_phase)
        if self.board.has_any_building:
            self.board.begin_phase()
        # Java's movement phase begins: Princess's morale check (initMovement);
        # a scripted opponent (opponent_move_source "legal": Java's dual-bot
        # games) has no Princess and rolls no morale dice
        if self.princess_controls_opponents:
            check_morale(self)
        if self.rl_moves_first:
            return self._build_observation()
        round_end = {
            "units": self._snapshot_all_units(),
            **dict(zip(("has_los_current", "has_los_current_per_enemy"),
                       self._los_from_rl())),
        }
        self._pending_opp_move_infos = self._move_all_opponents(rl_has_moved=False)
        self._opp_moved = True
        if self.rl_unit.destroyed:
            # the RL unit has no turn left (a skid into it, pushed off the
            # board: TWGameManager.java:5329-5333, 9801-9810): the round plays
            # out to its END check, which ends the game
            obs = self._finish_round(None, self._pending_opp_move_infos)
            # the step is paid for the round it closed: the line of sight
            # that round ended with, before the opponents' move
            obs["round_end"] = {k: round_end[k] for k in
                                ("has_los_current", "has_los_current_per_enemy")}
            return obs
        obs = self._build_observation()
        obs["round_end"] = round_end
        return obs

    def _los_from_rl(self) -> tuple[bool, list[bool]]:
        """(any, per enemy) line of sight from the RL unit's hex to each live enemy
        (under ``obs_los_rule``: at the units' heights as they stand, ``obs_los``)."""
        if self.obs_los_rule:
            return obs_los.los_current(self)
        rl_x, rl_y = self.rl_unit.x, self.rl_unit.y
        per_enemy = [False] * len(self.opp_units)
        table = self.obs_los_table
        if rl_x >= 0 and rl_y >= 0:
            for i, o in enumerate(self.opp_units):
                if not o.destroyed and o.deployed:
                    per_enemy[i] = table.has_los(rl_x, rl_y, o.x, o.y)
        return any(per_enemy), per_enemy

    # ------------------------------------------------------------------
    # Logging and initiative
    # ------------------------------------------------------------------

    def _snapshot_all_units(self) -> list[dict]:
        """Snapshot all unit states (rl first, then opponents)."""
        return [self.rl_unit.to_obs_dict()] + [o.to_obs_dict() for o in self.opp_units]

    def _append_round_log(
        self,
        rl_move_info: dict | None,
        opp_move_infos: list[dict | None] | dict | None,
        rl_firing: dict,
        opp_firings: list[dict] | dict,
        heat_events: list[dict] | None = None,
        physical_results: list[dict] | None = None,
        phase_snapshots: dict[str, list[dict]] | None = None,
        rl_physical: dict | None = None,
    ) -> None:
        # Normalize for backward compat (single opp_move_info / opp_firing)
        if isinstance(opp_move_infos, dict):
            opp_move_infos = [opp_move_infos]
        if isinstance(opp_firings, dict):
            opp_firings = [opp_firings]
        # unit_states: backward-compat alias for post_heat (or current state)
        if phase_snapshots and "post_heat" in phase_snapshots:
            unit_states = phase_snapshots["post_heat"]
        else:
            unit_states = self._snapshot_all_units()
        entry = {
            "round": self.round,
            "initiative": dict(self._last_initiative),
            "rl_moves_first": self.rl_moves_first,
            "rl_movement": rl_move_info,
            "opp_movements": opp_move_infos,
            "rl_firing": rl_firing,
            "opp_firings": opp_firings,
            "unit_states": unit_states,
            "phase_snapshots": phase_snapshots or {},
        }
        if heat_events:
            entry["heat_events"] = heat_events
        if physical_results:
            entry["physical_results"] = physical_results
        if rl_physical is not None:
            # the RL unit's physical turn, written only when it was looked at
            # (rl_physical mode, hook or declaration; game_combat._resolve_physical)
            entry["rl_physical"] = rl_physical
        # Princess's heat map past what the port models (a treeified HashMap
        # bucket: princess_heatmap.JavaCoordsMap): her anchor order from then
        # on is not Java's; reported, never raised
        treeified = self.princess_heatmap.activity.treeified
        if treeified:
            entry["princess_heatmap_treeified"] = treeified
        self.round_log.append(entry)

    def _roll_deployment_initiative(self) -> bool:
        """The deployment phase's initiative (Java rolls one before round 1:
        TWPhaseEndManager INITIATIVE_REPORT -> DEPLOYMENT, then INITIATIVE
        again): 2d6 per side, RL unit first, both rerolled on a tie. The lower
        roll deploys first (``TurnOrdered.generateTurnOrder``). Returns whether
        the RL unit deploys first; the rolls stay in ``deploy_initiative``."""
        while True:
            rl_roll = d6(2, self.rng)
            opp_roll = d6(2, self.rng)
            if rl_roll != opp_roll:
                self.deploy_initiative = {"rl_roll": rl_roll, "opp_roll": opp_roll}
                return rl_roll < opp_roll

    def _roll_initiative(self) -> None:
        while True:
            rl_roll = d6(2, self.rng)
            opp_roll = d6(2, self.rng)
            if rl_roll != opp_roll:
                self.rl_moves_first = rl_roll < opp_roll
                self._last_initiative = {
                    "rl_roll": rl_roll,
                    "opp_roll": opp_roll,
                }
                return

    # ------------------------------------------------------------------
    # Game end detection
    # ------------------------------------------------------------------

    def _check_game_end(self) -> bool:
        # A unit is out when it is destroyed; a prone unit with a leg (or both)
        # gone plays on, as in Java (removed 2026-11-25,
        # docs/experiments/2026-11-25-leg-rule-removal.md).
        rl_dead = self.rl_unit.destroyed
        all_opp_dead = all(o.destroyed for o in self.opp_units)

        if rl_dead and all_opp_dead:
            self.terminated = True
            self.game_outcome = "DRAW"
            return True
        elif rl_dead:
            self.terminated = True
            self.game_outcome = "LOSS"
            return True
        elif all_opp_dead:
            self.terminated = True
            self.game_outcome = "WIN"
            return True

        return False

    # ------------------------------------------------------------------
    # Observation building
    # ------------------------------------------------------------------

    def _build_observation(self) -> dict:
        """Build observation dict and cache legal moves."""
        rl_moves = enumerate_moves(self.rl_unit, self.board, self.opp_units,
                                   allow_sprint=self.allow_sprint)

        # Add per-enemy LOS and partial cover info to moves (under
        # obs_los_rule: the firing rule's values at the units' heights, obs_los)
        if self.obs_los_rule:
            obs_los.annotate_moves(self, rl_moves)
        table = self.obs_los_table
        for m in (() if self.obs_los_rule else rl_moves):
            dx, dy = m["dest_x"], m["dest_y"]
            per_enemy = [
                table.has_los(dx, dy, o.x, o.y)
                if (not o.destroyed and o.deployed) else False
                for o in self.opp_units
            ]
            m["has_los"] = any(per_enemy)
            m["has_los_per_enemy"] = per_enemy
            # Partial cover: asymmetric between two hexes
            # Defensive: enemy→dest (harder for enemy to hit RL at dest)
            m["defensive_partial_cover_per_enemy"] = [
                table.has_partial_cover(o.x, o.y, dx, dy)
                if (not o.destroyed and o.deployed) else False
                for o in self.opp_units
            ]
            # Offensive: dest→enemy (harder for RL at dest to hit enemy)
            m["offensive_partial_cover_per_enemy"] = [
                table.has_partial_cover(dx, dy, o.x, o.y)
                if (not o.destroyed and o.deployed) else False
                for o in self.opp_units
            ]

        # LOS from current position (per-enemy and OR'd)
        has_los_current, has_los_current_per_enemy = self._los_from_rl()

        # Cache for step()
        self._cached_rl_moves = rl_moves

        obs = {
            "type": "observation",
            "round": self.round,
            "phase": "MOVEMENT",
            "active_entity_id": self.rl_unit.entity_id,
            "board": {
                "width": self.board.width,
                "height": self.board.height,
                "hexes": self.board_hexes,
            },
            "units": [self.rl_unit.to_obs_dict()] + [o.to_obs_dict() for o in self.opp_units],
            "legal_moves": rl_moves,
            "has_los_current": has_los_current,
            "has_los_current_per_enemy": has_los_current_per_enemy,
            "rl_moves_first": self.rl_moves_first,
            "prev_round_enemy_x": self.prev_round_enemy_x,
            "prev_round_enemy_y": self.prev_round_enemy_y,
            "prev_round_enemy_facing": self.prev_round_enemy_facing,
            "prev_round_enemy_id": [o.entity_id for o in self.opp_units],
            "reward": 0.0,
            "terminated": False,
            "truncated": False,
        }
        if self._last_firing_report is not None:
            obs["firing_report"] = self._last_firing_report
        return obs

    def _build_terminal_observation(self) -> dict:
        """The observation that ends the game.  Its ``has_los_current`` stays
        False (the observation vector's terminal value); the line of sight the
        game ended with goes to the reward in ``round_end`` (``MegaMekSimEnv.
        _reward_view``), and the step's firing report, when it had a firing
        phase, rides along as on every other step, so the last step is paid
        by the same rule (CoverReward with ``cover_requires_los``,
        ExpectedDamageReward).

        Every unit's damage is applied first (``Unit.apply_damage_marks``):
        Java ends a game in its END phase, after ``resetEntityPhase``
        (``Entity.applyDamage``) and before ``victory()``
        (TWPhaseEndManager.java:277-290), so the units it ends with read
        every hit as applied (weapons destroyed, jets lost, MP)."""
        for unit in (self.rl_unit, *self.opp_units):
            unit.apply_damage_marks()
        self._cached_rl_moves = []
        obs = {
            "type": "observation",
            "round": self.round,
            "phase": "END",
            "active_entity_id": self.rl_unit.entity_id,
            "board": {
                "width": self.board.width,
                "height": self.board.height,
                "hexes": self.board_hexes,
            },
            "units": [self.rl_unit.to_obs_dict()] + [o.to_obs_dict() for o in self.opp_units],
            "legal_moves": [],
            "has_los_current": False,
            "has_los_current_per_enemy": [False] * len(self.opp_units),
            "rl_moves_first": self.rl_moves_first,
            "prev_round_enemy_x": self.prev_round_enemy_x,
            "prev_round_enemy_y": self.prev_round_enemy_y,
            "prev_round_enemy_facing": self.prev_round_enemy_facing,
            "prev_round_enemy_id": [o.entity_id for o in self.opp_units],
            "reward": 0.0,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "game_outcome": self.game_outcome,
            "round_end": dict(zip(("has_los_current", "has_los_current_per_enemy"),
                                  self._los_from_rl())),
        }
        if self._last_firing_report is not None:
            obs["firing_report"] = self._last_firing_report
        return obs
