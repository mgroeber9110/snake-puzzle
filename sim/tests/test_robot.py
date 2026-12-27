"""Physics v2: the robot lying on the floor (docs/continuous-control.md)."""

import numpy as np

from rubiksnake.kinematics import straight
from rubiksnake.mjcf import Physics, build_model, robot_physics
from rubiksnake.robot import PhysicalSnake


def test_default_physics_unchanged():
    m = build_model(24, Physics())
    assert m.nq == 23 and m.opt.gravity[2] == 0  # wedge 0 fixed, no gravity, no floor


def test_stick_lies_on_the_floor():
    s = PhysicalSnake()
    s.reset(straight())
    assert s.lifted_wedges() == 0
    assert s.joint_error() < 0.02
    assert abs(s.data.qvel).max() < 0.05


def test_move_and_wrap_around():
    """3 quarter turns + 1 is 0 in the integer state, but the servo turns on to 2 pi, not back."""
    s = PhysicalSnake(physics=robot_physics(torque_limit=1.5))
    s.reset(straight())
    for _ in range(4):
        r = s.move(20, 1)
        assert r.done, r
    assert s.angles[20] == 0
    assert s.joint_error() < 0.05
    assert abs(s.joint_q()[20] - 2 * np.pi) < 0.05


def test_weak_servo_cannot_twist():
    s = PhysicalSnake(physics=robot_physics(torque_limit=0.02))
    s.reset(straight())
    r = s.move(11, 1)
    assert not r.done and s.angles[11] == 0


def test_robot_executor_in_env():
    from rubiksnake.env import RubikSnakeEnv
    from rubiksnake.kinematics import twist
    env = RubikSnakeEnv(executor="robot", max_steps=5)
    target = twist(twist(straight(), 5, 1), 12, -1)
    env.reset(seed=0, options={"target": target})
    assert env.executor.log == []  # reset with a given target executes nothing
    for action in (10, 25):  # joint 5 +1, joint 12 -1
        _, _, term, _, info = env.step(action)
        assert not info["blocked"]
    assert term
    assert env.executor.rescues == 0 and env.executor.snake.joint_error() < 0.05
