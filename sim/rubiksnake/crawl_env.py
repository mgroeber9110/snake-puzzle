"""Move-by-move crawling on the robot (docs/real-tasks.md, section 4.6).

`CrawlEnv`: the robot (PhysicalSnake, free on the floor of a walled arena) starts folded into a compact base
shape at a random heading and has to bring its centre of mass to a goal point. One action is one quarter
turn of one joint, as in RubikSnakeEnv. A compactness rule masks every move that would put a wedge further than
`compact_cells` cells from the centre of the shape, so the robot stays small enough for gaps.

The observation follows the chain: per joint its angle, which moves are allowed and which were blocked here,
and where the joint is in the goal frame (x toward the goal, y to the left, z up): position relative to the
centre of mass and the direction of its hinge axis. The distance to the goal is broadcast to every joint.
"""

from __future__ import annotations

import math

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from .kinematics import forward_kinematics, twist, valid_move_mask
from .mjcf import robot_physics
from .notation import parse_notation
from .robot import PhysicalSnake

C_SHAPE = "3L2-6R2-9L2"


def compact_ok(angles, limit_cells: float) -> bool:
    cells, _ = forward_kinematics(angles)
    c = cells - cells.mean(0)
    return float(np.sqrt((c * c).sum(1)).max()) <= limit_cells


class CrawlEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, start: str = C_SHAPE, arena: float = 1.0, goal_dist=(0.3, 0.6), tol: float = 0.1,
                 compact_cells: float | None = 4.5, max_steps: int = 120, obstacles=(), physics=None,
                 progress_scale: float = 10.0, goal_fn=None):
        self.start = parse_notation(start) if start else np.zeros(23, dtype=np.int64)
        self.arena = arena
        self.goal_dist = goal_dist
        self.tol = tol
        self.compact_cells = compact_cells
        self.max_steps = max_steps
        self.progress_scale = progress_scale
        self.goal_fn = goal_fn       # rng, (x, y) of the robot -> goal; default: random direction, goal_dist away
        self.snake = PhysicalSnake(physics=physics or robot_physics(arena=arena, obstacles=tuple(obstacles)))
        n = self.snake.num_joints
        self.num_joints = n
        self.observation_space = spaces.Dict({
            "angles": spaces.MultiDiscrete([4] * n),
            "action_mask": spaces.MultiBinary(2 * n),
            "blocked": spaces.MultiBinary(2 * n),
            "geo": spaces.Box(-10.0, 10.0, (n, 6), np.float32),
            "goal": spaces.Box(0.0, 10.0, (1,), np.float32),
        })
        self.action_space = spaces.Discrete(2 * n)
        self.goal = (0.0, 0.0)

    # --- helpers ---------------------------------------------------------------------------
    def com(self):
        s = self.snake
        w = s.model.body_mass[s.wedge_body]
        return (s.data.xipos[s.wedge_body] * w[:, None]).sum(0) / w.sum()

    def goal_distance(self) -> float:
        c = self.com()
        return math.hypot(c[0] - self.goal[0], c[1] - self.goal[1])

    def _mask_now(self):
        m = valid_move_mask(self.snake.angles)
        if self.compact_cells is not None:
            for a in np.flatnonzero(m):
                if not compact_ok(twist(self.snake.angles, a // 2, 1 - 2 * (a % 2)), self.compact_cells):
                    m[a] = False
        return m

    def _obs(self):
        s, d = self.snake, self.snake.data
        c = self.com()
        gx, gy = self.goal[0] - c[0], self.goal[1] - c[1]
        h = math.atan2(gy, gx)
        cs, sn = math.cos(-h), math.sin(-h)
        rot = np.array([[cs, -sn, 0], [sn, cs, 0], [0, 0, 1]])
        pos = d.xipos[s.wedge_body]
        mid = 0.5 * (pos[:-1] + pos[1:]) - c                                # joint k between wedges k and k+1
        axis = d.xmat[s.wedge_body[1:]].reshape(-1, 3, 3)[:, :, 1]          # hinge axis y of wedge k+1, in world
        geo = np.concatenate([(mid @ rot.T) / 0.1, axis @ rot.T], 1).astype(np.float32)
        return {"angles": s.angles.copy(), "action_mask": self._mask.astype(np.int8),
                "blocked": self._blocked.astype(np.int8), "geo": geo,
                "goal": np.array([math.hypot(gx, gy) / 0.5], np.float32)}

    def action_masks(self):
        return self._mask & ~self._blocked if (self._mask & ~self._blocked).any() else self._mask

    # --- gym API ---------------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        s = self.snake
        s.reset(self.start, settle=0.3)
        # random heading: turn the whole robot about the vertical through the origin, then let it settle
        yaw = float(self.np_random.uniform(0, 2 * math.pi))
        q = np.zeros(4)
        mujoco.mju_axisAngle2Quat(q, np.array([0.0, 0.0, 1.0]), yaw)
        q0 = s.data.qpos[3:7].copy()
        mujoco.mju_mulQuat(s.data.qpos[3:7], q, q0)
        x, y = s.data.qpos[0], s.data.qpos[1]
        s.data.qpos[0], s.data.qpos[1] = math.cos(yaw) * x - math.sin(yaw) * y, math.sin(yaw) * x + math.cos(yaw) * y
        s.data.qvel[:] = 0
        mujoco.mj_forward(s.model, s.data)
        s._run(0.5)
        c = self.com()
        if options and "goal" in options:
            self.goal = tuple(options["goal"])
        elif self.goal_fn is not None:
            self.goal = self.goal_fn(self.np_random, (c[0], c[1]))
        else:
            for _ in range(100):
                ang = self.np_random.uniform(0, 2 * math.pi)
                r = self.np_random.uniform(*self.goal_dist)
                g = (c[0] + r * math.cos(ang), c[1] + r * math.sin(ang))
                if max(abs(g[0]), abs(g[1])) < self.arena - 0.2:
                    break
            self.goal = g
        self.steps = 0
        self._blocked = np.zeros(2 * self.num_joints, dtype=bool)
        self._blocked_at = {}
        self._mask = self._mask_now()
        self._dist = self.goal_distance()
        self.start_dist = self._dist
        return self._obs(), {"distance": self._dist}

    def step(self, action):
        a = int(action)
        j, dr = a // 2, 1 - 2 * (a % 2)
        s = self.snake
        self.steps += 1
        reward = -0.01
        info = {"blocked": False, "rescue": False}
        if not self._mask[a]:
            reward -= 1.0
        else:
            r = s.move(j, dr)
            if r.done:
                self._mask = self._mask_now()
                self._blocked = self._blocked_at.setdefault(s.angles.tobytes(), np.zeros(2 * self.num_joints, bool))
            else:
                self._blocked[a] = True
                info["blocked"] = True
                reward -= 0.05
        terminated = False
        if s.joint_error() > s.p.max_drift:   # the robot lost its shape: end the episode
            info["rescue"] = True
            reward -= 1.0
            terminated = True
        d = self.goal_distance()
        reward += self.progress_scale * (self._dist - d)
        self._dist = d
        success = d < self.tol
        if success:
            reward += 1.0
            terminated = True
        info.update(distance=d, success=success, sim_time=s.time)
        truncated = not terminated and self.steps >= self.max_steps
        return self._obs(), float(reward), terminated, truncated, info
