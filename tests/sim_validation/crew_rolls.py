"""Java's pilot rolls from the bridge's ``roll_log.crew_rolls`` (a field the
pilot-damage entry specifies; docs/experiments/2026-11-26-pilot-damage.md,
"Java cross-validation"): one record per 2d6 of the crew rules, in Java's order
within an observation -- ``{"entity_id", "kind", "hit", "target", "roll",
"passed"}`` with ``kind`` one of ``consciousness`` (``hit`` = the hit it is
for), ``fall_avoid`` (``roll`` -1: automatic, ``IMPOSSIBLE``), ``wake_up``,
``eject``; and ``roll_log.crew_damage``: ``{"entity_id", "hits", "total"}`` per
``TWGameManager.damageCrew`` call."""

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


def pilot_dice_after_fall(crew, it_state):
    """Dice of the pilot rolls that follow one fall: the roll to avoid damage
    (none when it is automatic, roll -1) and, after a hit, the consciousness
    rolls Java made. ``it_state`` is a one-element list holding the index of
    the next unread record of ``crew``."""
    i = it_state[0]
    rec = crew[i]
    assert rec["kind"] == "fall_avoid", rec
    dice = [] if rec["roll"] < 0 else _split(rec["roll"])
    i += 1
    while i < len(crew) and crew[i]["kind"] == "consciousness":
        dice += _split(crew[i]["roll"])
        i += 1
    it_state[0] = i
    return dice


