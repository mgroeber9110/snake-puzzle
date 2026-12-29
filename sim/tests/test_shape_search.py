import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
sys.path.insert(0, str(Path(__file__).parent.parent / "train"))
from rubiksnake.notation import parse_notation  # noqa: E402
from rubiksnake.robot import PhysicalSnake  # noqa: E402
from shape_search import can_spin, candidates, lie_down, snapshot, spin, worst_heading  # noqa: E402


def test_worst_heading():
    assert worst_heading([{"v": [3, 0]}]) == 0                       # one direction only
    assert worst_heading([{"v": v} for v in ([2, 0], [-2, 0], [0, 2], [0, -2])]) == pytest.approx(2 ** 0.5, abs=0.03)


def test_spin_returns_to_the_shape_and_repeats():
    s, a = PhysicalSnake(), parse_notation("3L1-6L3-7R1-11L1-12L1")
    assert can_spin(a, 13, 1) and lie_down(s, a, 0)
    snap = snapshot(s)
    r1, r2 = spin(s, snap, 13, 1, 1), spin(s, snap, 13, 1, 1)
    assert r1 == r2 and np.array_equal(s.angles, a)


def test_candidates_are_distinct():
    c = candidates(40)
    assert len({x.tobytes() for _, x in c}) == len(c) == 49
