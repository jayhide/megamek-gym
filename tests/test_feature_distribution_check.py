"""The smoke tests' feature-distribution rule (tools/validation/smoke_test_all.py), no JVM.

Per-move features the Java bridge does not emit (``JAVA_UNEMITTED_MOVE_FEATURES``)
are held to exactly 0 instead of the within-step variance rule; every other
feature keeps the dead-weight rule.
"""
from __future__ import annotations

import numpy as np

from megamek_gym.observation import MOVE_FEATURE_NAMES, MOVE_FEATURES, OBS_SIZE
from tools.validation.smoke_test_all import (
    JAVA_UNEMITTED_MOVE_FEATURES,
    feature_distribution_failures,
    flat_move_matrix,
    tally_move_matrix,
)

UNEMITTED = [MOVE_FEATURE_NAMES.index(n) for n in JAVA_UNEMITTED_MOVE_FEATURES]


def _java_like_matrix(rng, n=6):
    """Rows varying in every feature but the unemitted ones, which are 0."""
    m = rng.random((n, MOVE_FEATURES)).astype(np.float32)
    m[:, UNEMITTED] = 0.0
    return m


def _run(matrices):
    constant_count = [0] * MOVE_FEATURES
    nonzero: dict = {}
    for m in matrices:
        tally_move_matrix(m, constant_count, nonzero)
    return feature_distribution_failures(constant_count, len(matrices), nonzero)


def test_listed_names_exist_and_are_the_partial_cover_pair():
    assert set(JAVA_UNEMITTED_MOVE_FEATURES) == {
        "defensive_partial_cover", "offensive_partial_cover"}
    assert all(JAVA_UNEMITTED_MOVE_FEATURES.values())


def test_java_like_observations_pass():
    rng = np.random.default_rng(0)
    assert _run([_java_like_matrix(rng) for _ in range(5)]) == []


def test_third_dead_feature_fails():
    rng = np.random.default_rng(1)
    mats = [_java_like_matrix(rng) for _ in range(5)]
    f = MOVE_FEATURE_NAMES.index("has_los")
    for m in mats:
        m[:, f] = m[0, f]
    failures = _run(mats)
    assert len(failures) == 1 and "Dead weight" in failures[0]
    assert "has_los" in failures[0]
    assert not any(n in failures[0] for n in JAVA_UNEMITTED_MOVE_FEATURES)


def test_dead_on_some_steps_only_passes():
    rng = np.random.default_rng(2)
    mats = [_java_like_matrix(rng) for _ in range(5)]
    f = MOVE_FEATURE_NAMES.index("has_los")
    for m in mats[:4]:
        m[:, f] = m[0, f]
    assert _run(mats) == []


def test_unemitted_feature_nonzero_on_one_row_fails():
    rng = np.random.default_rng(3)
    mats = [_java_like_matrix(rng) for _ in range(5)]
    mats[3][2, UNEMITTED[1]] = 0.5
    failures = _run(mats)
    assert len(failures) == 1
    assert "offensive_partial_cover on 1 rows" in failures[0]


def test_unemitted_feature_constant_nonzero_fails():
    # Emitted but constant: not dead weight under the list, still not 0.
    rng = np.random.default_rng(4)
    mats = [_java_like_matrix(rng) for _ in range(5)]
    for m in mats:
        m[:, UNEMITTED[0]] = 1.0
    failures = _run(mats)
    assert len(failures) == 1 and "defensive_partial_cover on 30 rows" in failures[0]


def test_flat_move_matrix_reads_block_at_obs_size():
    n = 3
    obs = np.zeros(OBS_SIZE + 5 * MOVE_FEATURES, dtype=np.float32)
    block = np.arange(n * MOVE_FEATURES, dtype=np.float32) + 1
    obs[OBS_SIZE: OBS_SIZE + n * MOVE_FEATURES] = block
    np.testing.assert_array_equal(
        flat_move_matrix(obs, n), block.reshape(n, MOVE_FEATURES))
