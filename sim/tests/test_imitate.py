import math
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).parent.parent / "train"))
from rubiksnake.imitate import PATCH, SpinDriver, SpinNet, joint_features, patches, spin_mask  # noqa: E402
from rubiksnake.notation import parse_notation  # noqa: E402
from rubiksnake.spins import Clearance  # noqa: E402

A = parse_notation("2L3-2R1-7L3-7R1-8L1-9R3-11L3-11R1-12R3")


def test_patches_turn_with_the_goal():
    c = Clearance(1.3).add_rect(-3, 0.3, 3, 0.35)
    ahead, side = patches(c, (0, 0), math.pi / 2)[1], patches(c, (0, 0), 0.0)[1]        # wall ahead / to the left
    assert ahead.shape == (PATCH, PATCH)
    assert ahead[-5].max() < 80 and ahead[5].min() > 200        # first index: x, ahead
    assert side[:, -5].max() < 80 and side[:, 5].min() > 200


def test_same_scene_turned_gives_the_same_scores():
    torch.manual_seed(0)
    d = SpinDriver(SpinNet())
    rng = np.random.default_rng(0)
    chain = rng.normal(0, 0.1, (23, 6))
    turned = chain.copy()
    turned[:, 0], turned[:, 1], turned[:, 3], turned[:, 4] = -chain[:, 1], chain[:, 0], -chain[:, 4], chain[:, 3]
    a = d.scores(A, chain, (0.0, 0.0), (0.5, 0.0), Clearance(1.3).add_rect(0.3, -3, 0.35, -0.1))
    b = d.scores(A, turned, (0.0, 0.0), (0.0, 0.5), Clearance(1.3).add_rect(0.1, 0.3, 3, 0.35))
    m = spin_mask(A).reshape(-1)
    assert np.allclose(a[m], b[m], atol=0.02) and (a[~m] < -1e8).all()


def test_blocked_spins_are_not_chosen():
    d = SpinDriver(SpinNet())
    args = (A, np.zeros((23, 6)), (0, 0), (0.5, 0.0), Clearance(1.3))
    j = int(np.argmax(d.scores(*args)))
    assert np.argmax(d.scores(*args, banned={(j // 2, 1 - 2 * (j % 2))})) != j


def test_joint_features_scale():
    f = joint_features(np.array([[0.1, 0.0, 0.05, 0, 1, 0]]), math.pi / 2)
    assert np.allclose(f, [[0, -1, 0.5, 1, 0, 0]], atol=1e-6)


def test_layout_is_free_at_the_start():
    from teach_data import known_map, layout
    rng = np.random.default_rng(0)
    for _ in range(20):
        rects, start, goal = layout(rng, ["gap", "open"], (0.28, 0.5))
        assert np.abs(start).max() <= 1.1 and np.abs(goal).max() <= 1.1
        assert known_map(rng, rects, start).at(start) > 0


def test_measurement_turns_with_the_robot():
    from rubiksnake.imitate import RAYS, turn_measurement

    class T:
        angles, rests = np.zeros(23), [0]
        spins = [[dict(joint=2, dir=-1, path=np.array([[0.1, 0.0]]), turn=0.5, swept=np.array([[0.3, 0.0], [0.0, 0.1], [0.0, 0.0]]))]]
    from rubiksnake.imitate import measurement
    m = measurement(T)
    assert m.shape == (1, 46, 5 + RAYS) and m[0, 5, 4] == 1 and m[0, :, 4].sum() == 1
    x = turn_measurement(torch.as_tensor(m), torch.tensor([math.pi / 2]))[0, 5].numpy()      # robot turned to the left
    assert np.allclose(x[:2], [0, 1], atol=1e-5) and np.allclose(x[2:5], [math.cos(0.5), math.sin(0.5), 1], atol=1e-5)
    assert np.allclose(x[5:][[0, 2, 4, 6]], [0, 3, 1, 0], atol=1e-4)                        # ahead, left, back, right


def test_network_with_measurement_runs():
    from rubiksnake.imitate import RAYS
    d = SpinDriver(SpinNet(measured=True))
    s = d.scores(A, np.zeros((23, 6)), (0, 0), (0.5, 0.0), Clearance(1.3), meas=np.zeros((46, 5 + RAYS), np.float32), heading=0.3)
    assert s.shape == (46,)
