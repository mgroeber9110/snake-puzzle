"""Shape changes (4.17) and fast gaits (4.18) of docs/real-tasks.md."""

import numpy as np

from rubiksnake.gait_env import GaitEnv
from rubiksnake.gait_steer import SpinSteer
from rubiksnake.gait_table import GaitTable, action
from rubiksnake.kinematics import is_valid, twist
from rubiksnake.notation import parse_notation
from rubiksnake.shape_change import orders, turns_apart

V = parse_notation("4R2")


def test_turns_apart():
    assert turns_apart(V, V) == 0
    assert turns_apart(parse_notation("3R2"), V) == turns_apart(V, parse_notation("3R2")) == 4
    assert turns_apart(parse_notation("3R1"), parse_notation("3R3")) == 2


def test_orders_lead_to_the_other_shape():
    b = parse_notation("3R2")
    seq = orders(V, b, np.random.default_rng(0), 1)[0]
    a = V
    for j, d in seq:
        a = twist(a, j, d)
        assert is_valid(a)
    assert np.array_equal(a, b)


def env(**kw):
    e = GaitEnv(("4R2",), timestep=0.002, **kw)
    e.reset(seed=0, options=dict(direction=0.0))
    return e


def test_full_turn_ends_in_the_same_shape():
    e = env()
    for _ in range(4):
        obs, r, broken, done, _ = e.step(action(((1, 1), (9, 1)), 3))
        assert not broken and (e.last != 0).sum() == 2
    assert np.array_equal(e.snake.angles, V) and e.jams == 0
    assert np.hypot(*(e.pos - e.start)) > 0.05
    assert obs.shape == e.observation_space.shape


def test_nothing_turns_when_nothing_is_asked():
    e = env()
    e.step([0, 0, 0])
    assert not e.last.any() and np.array_equal(e.snake.angles, V)
    assert np.hypot(*(e.pos - e.start)) < 0.005


def test_episode_ends_and_reports():
    e = env(seconds=0.8)
    assert not e.step([0, 0, 0])[3]
    assert e.step([0, 0, 0])[3] and e.k == 2


def test_steering_runs_in_the_wanted_direction():
    class Table:                          # one resting side, a turn 10 cm ahead and one 10 cm to the left
        angles, rests = V, [np.eye(3)]
        spins = [[dict(joints=((1, 1),), path=np.array([[0.1, 0.0]]), turn=0.0, rest=0),
                  dict(joints=((2, 1), (5, -1)), path=np.array([[0.0, 0.1]]), turn=0.0, rest=0)]]
    s = SpinSteer(Table, depth=2)
    assert s._best(0, 0.0) == ((1, 1),)
    assert s._best(0, -np.pi / 2) == ((2, 1), (5, -1))


def test_gait_table_single_joints():
    t = GaitTable(V, joints=1, max_rests=1, workers=2)
    assert len(t.spins) == len(t.rests) == 1 and len(t.spins[0]) > 0
    assert all(len(sp["joints"]) == 1 and sp["rest"] == 0 for sp in t.spins[0])
