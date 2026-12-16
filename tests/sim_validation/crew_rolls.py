"""Java's pilot rolls from the bridge's ``roll_log.crew_rolls`` (a field the
pilot-damage entry specifies; docs/experiments/2026-11-26-pilot-damage.md,
"Java cross-validation"): one record per 2d6 of the crew rules, in Java's order
within an observation -- ``{"entity_id", "kind", "hit", "target", "roll",
"passed"}`` with ``kind`` one of ``consciousness`` (``hit`` = the hit it is
for), ``fall_avoid``, ``wake_up``, ``eject``; ``roll`` -1 marks a record the
rules settle without dice (megamek branch ``pilot-bridge``: a fall-avoid roll of
an unconscious pilot, ``IMPOSSIBLE``; a hit on a crew already out or a unit no
longer targetable, and the hits after the one that knocked the pilot out; the
wake-up of a pilot knocked out this round); and ``roll_log.crew_damage``:
``{"entity_id", "hits", "total"}`` per ``TWGameManager.damageCrew`` application."""

import pytest


def _split(total):
    """Two d6 values that sum to *total*."""
    a = min(6, total - 1)
    return [a, total - a]


def crew_rolls_of(obs_list, entity_id):
    """The entity's pilot rolls (``roll_log.crew_rolls``: kind, target, roll,
    passed), in Java's order, from consecutive observations."""
    if not any("crew_rolls" in (o.get("roll_log") or {}) for o in obs_list):
        pytest.fail("the bridge's roll_log has no crew_rolls (RollLog.recordCrewRoll, "
                    "docs/experiments/2026-11-26-pilot-damage.md 'Java cross-validation')")
    return [c for o in obs_list for c in (o.get("roll_log") or {}).get("crew_rolls", [])
            if c["entity_id"] == entity_id]


def crew_events_of(obs_list, entity_id):
    """The entity's pilot rolls and pilot damage (``crew_damage`` records, kind
    ``damage``), in the roll log's order (``seq``)."""
    crew_rolls_of(obs_list, entity_id)            # fails clearly without the bridge fields
    ev = [c for o in obs_list for c in (o.get("roll_log") or {}).get("crew_rolls", [])
          if c["entity_id"] == entity_id]
    ev += [dict(d, kind="damage") for o in obs_list
           for d in (o.get("roll_log") or {}).get("crew_damage", []) if d["entity_id"] == entity_id]
    return sorted(ev, key=lambda c: c["seq"])


def pilot_dice_after_fall(events, psr, next_seq=None):
    """Dice of the pilot rolls one fall causes, in Java's order (``seq``, the
    roll log's single sequence; megamek branch ``pilot-bridge``). *events* are
    ``crew_events_of`` records; the window starts at the failed piloting roll
    *psr* and ends at *next_seq* (the entity's next piloting roll; None: open).
    Taken from it: the consciousness rolls of a head hit in the fall damage
    (``damage`` source ``head`` before the avoid roll), the roll to avoid pilot
    damage (no dice when automatic, roll -1) and the consciousness rolls of
    its hit (``damage`` source ``fall``); anything after that is another
    event's. Asserts that exactly one ``fall_avoid`` is in the window."""
    lo = psr["seq"]
    hi = float("inf") if next_seq is None else next_seq
    window = [c for c in events if lo < c["seq"] < hi]
    assert [c["kind"] for c in window].count("fall_avoid") == 1, (psr, window)
    dice, source, avoided = [], None, False
    for c in window:
        if c["kind"] == "damage":
            if avoided and c["source"] != "fall":
                break
            assert c["source"] in ("head", "fall"), c
            source = c["source"]
            continue
        if c["kind"] == "fall_avoid":
            avoided, source = True, None
        elif c["kind"] == "consciousness":
            if avoided and source is None:
                break                              # a later hit's roll
            assert source == ("fall" if avoided else "head"), (c, window)
        else:
            assert avoided, (c, window)            # nothing else between the fall and its roll
            break
        if c["roll"] >= 0:
            dice += _split(c["roll"])
    return dice


def explosion_pilot_states(events, unconscious):
    """Per ammo explosion in *events* (``crew_events_of``, one observation),
    the pilot as it finds him: (hits before its damage -- its record's total
    less its hits, the total of a record not applied --, unconscious), *unconscious* being the state at the start
    of the observation; a failed consciousness roll knocks him out, a
    successful wake-up roll brings him back."""
    out = []
    for c in events:
        if c["kind"] == "damage":
            if c["source"] == "explosion":       # one per record, as explosion_dice
                out.append((c["total"] - c["hits"] if c["applied"] else c["total"],
                            unconscious))
        elif c["kind"] == "consciousness" and c["roll"] >= 0 and not c["passed"]:
            unconscious = True
        elif c["kind"] == "wake_up" and c["passed"]:
            unconscious = False
    return out


def explosion_dice(events):
    """Per ammo explosion in *events* (``crew_events_of``), the dice of its pilot
    rolls in Java's order: the consciousness rolls of its two hits (damage
    source ``explosion``), the ejection roll, the consciousness rolls of the
    ejection's hits (source ``eject``)."""
    out, cur = [], None
    for c in events:
        if c["kind"] == "damage":
            if c["source"] == "explosion":
                cur = []
                out.append(cur)
            elif c["source"] != "eject":
                cur = None
            continue
        if cur is None:
            continue
        if c["kind"] in ("consciousness", "eject"):
            if c["roll"] >= 0:
                cur += _split(c["roll"])
        else:
            cur = None
    return out
