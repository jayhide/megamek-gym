"""Which sources a build of the compiled pathfinder belongs to.

``_pathfind.c`` re-implements Python code: the search body of
``movement._facing_bfs_deque`` and ``movement._step_target``, the Pareto check
(``_candidate_is_worse``), the output choice (``_is_better_output``), Java's
HashMap order (``_java_node_order`` / ``_java_hash_coords_facing``), the depth
cap of ``water_psr_modifier``, the step constants, and ``Board.on_bridge_deck``
(as ``bridge_cf > 0``); ``movement._compiled_search`` builds its arguments from
``Board``'s tables; and since T-772 the queue of ``inside.search`` and the
choice of ``inside.best_paths`` / ``sprint_paths`` (with the skid factors of
``movement._SkidFactors`` / ``skid_probability``). A build is therefore valid
only for the exact bytes of ``_pathfind.c``, ``movement.py``, ``board.py`` and
``inside.py`` it was compiled from: the fingerprint below covers all four
files whole, so any edit to them (a rule in
``_step_target``, a tie-break, a table, even a comment) makes an existing build
stale and ``movement`` runs the Python body until it is rebuilt.

Whole files rather than a list of functions: a list would be one more thing to
keep in step with the C code, and a helper the C code starts to mirror would be
missed silently. The price is a rebuild after any edit to the two Python files.

The fingerprint is content, not location: a build made in another checkout or
worktree is used only when its three files are byte-identical to the ones beside
the ``movement`` being imported, in which case it is the same program.

This module imports nothing from the package, so ``tools/build_pathfind.py``
loads it by path for the tree it builds.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

#: The files a build belongs to, relative to megamek_gym/sim/.
MIRRORED_SOURCES = ("_pathfind.c", "movement.py", "board.py", "inside.py")
_VERSION = b"megamek-pathfind-fingerprint-v1"


def source_fingerprint(sim_dir: str | Path | None = None) -> str:
    """SHA-256 over the bytes of :data:`MIRRORED_SOURCES` in *sim_dir*
    (default: the directory of this file). Raises ``OSError`` when one is missing."""
    d = Path(sim_dir) if sim_dir is not None else Path(__file__).resolve().parent
    h = hashlib.sha256(_VERSION)
    for name in MIRRORED_SOURCES:
        data = (d / name).read_bytes()
        h.update(b"\0" + name.encode() + b"\0" + str(len(data)).encode() + b"\0")
        h.update(data)
    return h.hexdigest()
