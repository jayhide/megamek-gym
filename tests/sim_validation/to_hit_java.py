"""To-hit components read from Java's own to-hit descriptions (docs/TODO.md T-073).

Every stored firing report with the RL unit's weapons (``rl_weapons``, the
bridge's ``ToHitData`` per weapon: ``to_hit_value`` and ``to_hit_desc``, the
modifiers as Java assembled them, ``ToHitData.getDesc``) carries, next to it,
the attacker's and the target's state at the firing phase (``rl_entity`` /
``opp_entity``: heat, hexes moved, movement type). That is a Java-sourced case
for each to-hit component that depends on those numbers alone:

* **heat**: Java's ``heat`` modifier (``Entity.getHeatFiringModifier``,
  Entity.java:4889-4912) at the attacker's heat, against the sim's
  ``Unit.gunnery_modifier``; absent from the description = 0.
* **target movement**: Java's ``target moved a-b hexes`` + ``target jumped``
  (``Compute.getTargetMovementModifier``, Compute.java:3218-3263) at the
  target's ``delta_distance`` and ``moved == MOVE_JUMP``, against the sim's
  ``firing.target_movement_modifier``.
* **target movement type**: Java's ``target sprinted`` (-1) and ``target
  skidded`` (+2) (``Compute.getTargetMovementModifier(Game, int)``,
  Compute.java:3192-3201) at the target's ``moved``, against the sim's
  ``firing.target_movement_type_modifier`` (``compute_to_hit`` and
  ``melee`` add it) at the same movement type.

The whole to-hit number is compared elsewhere (``corpus.compare_fire``,
``fire_exchange``); this isolates the components the hand-typed rules table
(``tests/test_to_hit_rules_table.py``) states, so that one is no longer the
only check of them. ``scan`` reads every ``tests/data/*.json.gz``.
"""

from __future__ import annotations

import gzip
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"

# "4 (gunnery skill) + 1 (heat) - 4 (target immobile) + 1 (target moved 3-4 hexes)"
_TERM = re.compile(r"(?:^|\s([+-])\s)(\d+) \(((?:[^()]|\([^()]*\))*)\)")


def terms(desc: str) -> list[tuple[int, str]]:
    """Java's ``ToHitData`` description as (signed value, description) pairs."""
    return [(-int(n) if sign == "-" else int(n), d) for sign, n, d in _TERM.findall(desc)]


def java_heat_mod(ts) -> int:
    return sum(v for v, d in ts if d == "heat")


def java_tmm(ts) -> int:
    return sum(v for v, d in ts if d.startswith("target moved ") or d == "target jumped")


def java_move_type_mod(ts) -> int:
    return sum(v for v, d in ts if d in ("target sprinted", "target skidded"))


# Java's EntityMovementType -> the sim's Unit.movement_type
SIM_MOVE_TYPE = {"MOVE_NONE": "none", "MOVE_WALK": "walk", "MOVE_RUN": "run",
                 "MOVE_JUMP": "jump", "MOVE_SPRINT": "sprint", "MOVE_SKID": "skid"}


@dataclass
class Case:
    file: str
    weapon: str
    heat: int               # the attacker's heat
    hexes: int              # the target's delta_distance
    jumped: bool
    terms: list
    moved: str = "MOVE_NONE"    # the target's EntityMovementType


@dataclass
class Scan:
    cases: list = field(default_factory=list)
    files: set = field(default_factory=set)


def _reports(o):
    if isinstance(o, dict):
        if "rl_weapons" in o and "rl_entity" in o and "opp_entity" in o:
            yield o
        for v in o.values():
            yield from _reports(v)
    elif isinstance(o, list):
        for v in o:
            yield from _reports(v)


def scan(data_dir: Path = DATA) -> Scan:
    """Every weapon of every stored firing report with a to-hit description
    (not impossible), with the inputs of the components."""
    out = Scan()
    for path in sorted(data_dir.glob("*.json.gz")):
        with gzip.open(path, "rt") as f:
            data = json.load(f)
        for fr in _reports(data):
            a, t = fr["rl_entity"], fr["opp_entity"]
            for w in fr["rl_weapons"]:
                desc = w.get("to_hit_desc")
                if not desc or w.get("impossible") or not w.get("can_fire", True):
                    continue
                out.files.add(path.name)
                out.cases.append(Case(path.name, w["weapon_name"], int(a["heat"]),
                                      int(t["delta_distance"]), t.get("moved") == "MOVE_JUMP",
                                      terms(desc), t["moved"]))
    return out


def heat_mismatches(cases, sim_heat_mod) -> list[str]:
    """Cases whose Java heat modifier differs from ``sim_heat_mod(heat)``."""
    return [f"{c.file} {c.weapon}: heat {c.heat}: sim {sim_heat_mod(c.heat)} java {java_heat_mod(c.terms)}"
            for c in cases if sim_heat_mod(c.heat) != java_heat_mod(c.terms)]


def tmm_mismatches(cases, sim_tmm) -> list[str]:
    """Cases whose Java target-movement modifier differs from
    ``sim_tmm(hexes, jumped)``."""
    return [f"{c.file} {c.weapon}: moved {c.hexes}{' jumped' if c.jumped else ''}: "
            f"sim {sim_tmm(c.hexes, c.jumped)} java {java_tmm(c.terms)}"
            for c in cases if sim_tmm(c.hexes, c.jumped) != java_tmm(c.terms)]


def move_type_mismatches(cases, sim_mod) -> list[str]:
    """Cases whose Java sprint / skid term differs from ``sim_mod`` at the
    target's movement type (``SIM_MOVE_TYPE``: a type not in it is an error)."""
    return [f"{c.file} {c.weapon}: {c.moved}: sim {sim_mod(SIM_MOVE_TYPE[c.moved])} "
            f"java {java_move_type_mod(c.terms)}"
            for c in cases if sim_mod(SIM_MOVE_TYPE[c.moved]) != java_move_type_mod(c.terms)]
