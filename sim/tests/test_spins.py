import math

import numpy as np
import pytest

pytest.importorskip("mujoco")
from rubiksnake.notation import parse_notation  # noqa: E402
from rubiksnake.spins import Clearance, SpinTable, locate, plan  # noqa: E402


@pytest.fixture(scope="module")
def table():
    return SpinTable(parse_notation("3L1-6L3-7R1-11L1-12L1"), max_rests=2)


def test_table(table):
    assert len(table.rests) == 2 and all(len(x) > 10 for x in table.spins)
    for sp in table.spins[0]:
        assert sp["path"].shape == (4, 2) and sp["rest"] in (0, 1)
    c, s = math.cos(0.7), math.sin(0.7)
    k, h = locate(table.rests, np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ table.rests[1])
    assert k == 1 and h == pytest.approx(0.7)


def test_clearance():
    c = Clearance(1.0).add_rect(0.2, -0.1, 0.4, 0.1)
    assert c.at(np.array([0.0, 0.0])) == pytest.approx(0.2, abs=0.03)
    assert c.at(np.array([0.3, 0.0])) < 0 and c.at(np.array([-0.9, 0.0])) == pytest.approx(0.1, abs=0.03)


def _follow(table, seq, pose, clear, margin):
    x, y, h, k = pose
    for j, d in seq:
        sp = next(q for q in table.spins[k] if (q["joint"], q["dir"]) == (j, d))
        rot = np.array([[math.cos(h), math.sin(h)], [-math.sin(h), math.cos(h)]])
        assert clear.at(sp["swept"] @ rot + (x, y)).min() > margin
        path = sp["path"] @ rot + (x, y)
        (x, y), h, k = path[-1], h + sp["turn"], sp["rest"]
    return path


def test_plan_goes_through_a_gap_without_touching(table):
    clear = Clearance(1.3).add_rect(0.35, 0.42, 3, 0.47).add_rect(-3, 0.42, 0.0, 0.47)
    goal = (0.2, 0.8)
    seq, ok = plan(table, (0.0, 0.0, 0.3, 0), goal, clear, margin=0.01, max_nodes=6000)
    assert ok
    path = _follow(table, seq, (0.0, 0.0, 0.3, 0), clear, 0.01)
    assert np.hypot(*(path - goal).T).min() < 0.08


def test_no_plan_through_a_closed_wall(table):
    clear = Clearance(1.3).add_rect(-3, 0.42, 3, 0.47)
    seq, ok = plan(table, (0.0, 0.0, 0.3, 0), (0.0, 0.8), clear, max_nodes=300)
    assert not ok
