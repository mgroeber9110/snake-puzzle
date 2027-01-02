"""Fast gaits: run in a given direction, several joints at once, no pause between moves (docs/real-tasks.md, section 4.18).

One step takes `period` seconds. In it up to `picks` joints turn by a quarter turn and the others hold (with a free choice for
all 23 joints, the training only learned to stand still); the servo targets ramp at
constant speed and the next step follows at once, so a joint that keeps its direction turns without stopping. After a
step all joints are at quarter turns again (or on their way), so at any time the robot can stop in a shape on the lattice and go on
with planned spins. Moves that would end in an overlap are left out (checked one after the other).

Reward: way along the direction minus a share of the way sideways, small costs for every turning joint, for being
spread out and for jams.
"""

from __future__ import annotations

import math

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from .kinematics import is_valid, twist
from .mjcf import robot_physics
from .notation import parse_notation
from .robot import QUARTER, PhysicalSnake
from .spins import com

FEATURES = 4 + 1 + 2 + 6 + 3      # angle, error, last turn, place and axis of the hinge, velocity of the robot


class GaitEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, shapes=("3L1-6L3-7R1-11L1-12L1",), period: float = 0.4, seconds: float = 16.0, sideways: float = 0.25, picks: int = 3,
                 radius: float = 0.24, joint_cost: float = 0.0, turning: float = 0.0, timestep: float = 0.001, physics=None):
        self.shapes = [parse_notation(s) if isinstance(s, str) else np.asarray(s) for s in shapes]
        self.period, self.steps_max = period, int(round(seconds / period))
        self.sideways, self.radius, self.joint_cost = sideways, radius, joint_cost
        self.turning = turning       # chance per step that the wanted direction changes (by up to 90 degrees)
        self.snake = PhysicalSnake(physics=physics or robot_physics(timestep=timestep))
        self.n = n = self.snake.num_joints
        self.action_space = spaces.MultiDiscrete([1 + 2 * n] * picks)          # each: 0 none, 1 + 2 * joint (+), 2 + 2 * joint (-)
        self.observation_space = spaces.Box(-20, 20, (n, FEATURES), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        o, rng, s = options or {}, self.np_random, self.snake
        angles = o.get("angles")
        s.reset(self.shapes[int(rng.integers(len(self.shapes)))] if angles is None else angles, settle=0.3)
        self.dir = float(o.get("direction", rng.uniform(-math.pi, math.pi)))
        self.last = np.zeros(self.n, int)
        self.k, self.jams = 0, 0
        self.pos = self.start = com(s)[:2].copy()
        self.vel, self.way = np.zeros(3), np.zeros(2)
        return self._obs(), {}

    def _frame(self, v):
        c, s = math.cos(self.dir), math.sin(self.dir)
        return v @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    def _obs(self):
        s, d = self.snake, self.snake.data
        p = d.xipos[s.wedge_body]
        axis = d.xmat[s.wedge_body[1:]].reshape(-1, 3, 3)[:, :, 1]
        mid = 0.5 * (p[:-1] + p[1:]) - p.mean(0)
        x = np.zeros((self.n, FEATURES), np.float32)
        x[np.arange(self.n), s.angles] = 1
        x[:, 4] = (d.qpos[s.jq] - s.target) / 0.2
        x[:, 5], x[:, 6] = self.last == 1, self.last == -1
        x[:, 7:10], x[:, 10:13] = self._frame(mid) / 0.1, self._frame(axis)
        x[:, 13:16] = self.vel
        return np.clip(x, -20, 20)

    def step(self, action):
        s, d = self.snake, self.snake.data
        turn, new = np.zeros(self.n, int), s.angles.copy()
        for a in np.asarray(action):
            j, dr = (int(a) - 1) // 2, 1 - 2 * ((int(a) - 1) % 2)
            if a and not turn[j]:
                t = twist(new, j, dr)
                if is_valid(t):
                    new, turn[j] = t, dr
        old, target = s.target.copy(), s.target + turn * QUARTER
        steps = int(round(self.period / s.p.timestep))
        for k in range(1, steps + 1):
            d.ctrl[:] = old + (target - old) * (k / steps)
            s._step()
        s.time += self.period
        s.angles, s.target = new, target
        err = np.abs(d.qpos[s.jq] - target)
        jam = np.flatnonzero((err > 0.6) & (turn != 0))
        for j in jam:                                                          # did not get there: back where it came from
            s.target[j] -= turn[j] * QUARTER
            s.angles = twist(s.angles, int(j), -int(turn[j]))
        self.jams += len(jam)
        self.last = turn
        self.k += 1
        c = com(s)[:2].copy()
        move = self._frame(np.array([*(c - self.pos), 0.0]))
        self.pos, self.vel = c, move / 0.1
        p = d.xipos[s.wedge_body]
        spread = float(np.sqrt(((p - p.mean(0)) ** 2).sum(1)).max())
        broken = bool(err[turn == 0].max(initial=0) > 0.6 or not np.isfinite(d.qpos).all())
        r = 10 * (move[0] - self.sideways * abs(move[1])) - self.joint_cost * np.abs(turn).sum() \
            - 2 * max(0.0, spread - self.radius) - 0.2 * len(jam) - 2.0 * broken
        info = {}
        done = self.k >= self.steps_max
        self.way += move[:2]
        if done or broken:
            w = self.way
            info = dict(along=w[0] / (self.k * self.period), side=w[1] / (self.k * self.period), jams=self.jams, broken=broken, spread=spread)
        if self.turning and self.np_random.uniform() < self.turning:
            self.dir += float(self.np_random.uniform(-math.pi / 2, math.pi / 2))
        return self._obs(), float(r), broken, done and not broken, info
