"""Move-by-move crawling on the robot (docs/real-tasks.md, section 4.6).

`CrawlEnv`: the robot (PhysicalSnake, free on the floor of a walled arena) starts folded into a compact base
shape at a random heading and has to bring its centre of mass to a goal point. One action is one quarter
turn of one joint, as in RubikSnakeEnv. A compactness rule masks every move that would put a wedge further than
`compact_cells` cells from the centre of the shape, so the robot stays small enough for gaps.

The observation follows the chain: per joint its angle, which moves are allowed and which were blocked here,
and where the joint is in the goal frame (x toward the goal, y to the left, z up): position relative to the
centre of mass and the direction of its hinge axis. The distance to the goal is broadcast to every joint.
On a real robot these come from an overhead camera (position, goal), servo angles and IMUs.

Wall sensing (`sense`, docs/real-tasks.md section 4.8) uses onboard sensors only:
  None    no "sense" entry (the networks of sections 4.6 and 4.7)
  "none"  the entry is there but all zero (control with the same network size)
  "load"  per joint: servo torque at rest and the peak during the last move, 5 % noise
  "all"   load plus 12 laser distance sensors (one beam, 1 cm to 1 m, 1 cm noise) in the middle of the sloped
          face of wedges 0, 1, 4, 5, 8, 9, ...; they also see the floor and the snake itself, as real ones would

With `gap=(narrowest, widest)` a share of the episodes has a wall with a gap between robot and goal. The robot gets
three waypoints one after the other: 20 cm in front of the gap, 20 cm behind it, the goal 30 cm behind the wall.

That is `nav="given"`. Without this hint (section 4.9) the robot is only told the final goal:
  nav="goal"  the observation points straight to the goal, wall or not; the reward still counts the way through the gap
  nav="map"   a planner on the robot's own echo map (echo_map.py, needs sense="all") sets the next point to go to
`scan=True` adds the echo map around the robot to the observation (empty unless sense="all"). The distance sensors
are then read ten times a second, also during moves.
"""

from __future__ import annotations

import math

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from .echo_map import SCAN_CHANNELS, EchoMap
from .errors import rotate
from .kinematics import forward_kinematics, twist, valid_move_mask
from .mjcf import robot_physics
from .notation import parse_notation
from .robot import PhysicalSnake

C_SHAPE = "3L2-6R2-9L2"
TOF_WEDGES = [w for w in range(24) if w % 4 < 2]
TOF_RANGE = 1.0
TOF_NOISE = 0.01
LOAD_NOISE = 0.05
SENSE_CHANNELS = 7   # torque at rest, peak torque; sensor present and echo, distance, beam direction (3)
SLOPE_NORMAL = np.array([0.0, 1.0, 1.0]) / math.sqrt(2.0)


def compact_ok(angles, limit_cells: float) -> bool:
    cells, _ = forward_kinematics(angles)
    c = cells - cells.mean(0)
    return float(np.sqrt((c * c).sum(1)).max()) <= limit_cells


class CrawlEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, start: str = C_SHAPE, arena: float = 1.0, goal_dist=(0.3, 0.6), tol: float = 0.1,
                 compact_cells: float | None = 4.5, max_steps: int = 120, obstacles=(), physics=None,
                 progress_scale: float = 10.0, goal_fn=None,
                 sense: str | None = None, gap: tuple | None = None, gap_share: float = 1.0,
                 gap_distance=(0.33, 0.55), map_error: float = 0.0, nav: str = "given", gap_side=(0.0, 0.3),
                 scan: bool = False, look_ahead: float | None = None, robot=None):
        assert nav in ("given", "goal", "map")
        self.nav = nav
        self.gap_side = gap_side     # m; how far the gap is to the left or right of the robot
        self.scan = scan
        self.look_ahead = look_ahead     # m; a goal farther away is shown as a point this far ahead
        self.echoes = EchoMap(arena) if scan or nav == "map" else None
        assert sense in (None, "none", "load", "all")
        self.sense = sense
        self.gap = gap
        self.gap_share = gap_share
        self.map_error = map_error   # m; the waypoints are off sideways by up to this much
        self.gap_distance = gap_distance
        self.start = parse_notation(start) if start else np.zeros(23, dtype=np.int64)
        self.arena = arena
        self.goal_dist = goal_dist
        self.tol = tol
        self.compact_cells = compact_cells
        self.max_steps = max_steps
        self.progress_scale = progress_scale
        self.goal_fn = goal_fn       # rng, (x, y) of the robot -> goal; default: random direction, goal_dist away
        self.robot = robot           # errors.Robot: differs from the ideal robot and is wrong about its pose
        self.snake = PhysicalSnake(physics=physics or robot_physics(arena=arena, obstacles=tuple(obstacles),
                                                                       gap_walls=gap is not None, **(robot.physics if robot else {})))
        if robot:
            robot.bend(self.snake.model)
        n = self.snake.num_joints
        self.num_joints = n
        self.observation_space = spaces.Dict({
            "angles": spaces.MultiDiscrete([4] * n),
            "action_mask": spaces.MultiBinary(2 * n),
            "blocked": spaces.MultiBinary(2 * n),
            "geo": spaces.Box(-10.0, 10.0, (n, 6), np.float32),
            "goal": spaces.Box(0.0, 10.0, (1,), np.float32),
        })
        if sense is not None:
            self.observation_space["sense"] = spaces.Box(-10.0, 10.0, (n, SENSE_CHANNELS), np.float32)
        if scan:
            self.observation_space["scan"] = spaces.Box(0.0, 10.0, (SCAN_CHANNELS,), np.float32)
        if self.echoes is not None and sense == "all":
            self.snake.sample_every = max(1, int(round(0.1 / self.snake.p.timestep)))
        self._peaks = np.zeros(n)
        self.wall = None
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
        goal = self.shown_goal(c)
        gx, gy = goal[0] - c[0], goal[1] - c[1]
        h = math.atan2(gy, gx)
        cs, sn = math.cos(-h), math.sin(-h)
        rot = np.array([[cs, -sn, 0], [sn, cs, 0], [0, 0, 1]])
        pos = d.xipos[s.wedge_body]
        mid = 0.5 * (pos[:-1] + pos[1:]) - c                                # joint k between wedges k and k+1
        axis = d.xmat[s.wedge_body[1:]].reshape(-1, 3, 3)[:, :, 1]          # hinge axis y of wedge k+1, in world
        geo = np.concatenate([(mid @ rot.T) / 0.1, axis @ rot.T], 1).astype(np.float32)
        o = {"angles": s.angles.copy(), "action_mask": self._mask.astype(np.int8),
                "blocked": self._blocked.astype(np.int8), "geo": geo,
                "goal": np.array([math.hypot(gx, gy) / 0.5], np.float32)}
        if self.sense is not None:
            o["sense"] = self._sense(rot)
        if self.scan:
            o["scan"] = self.echoes.scan(c, h)
        return o

    def shown_goal(self, c):
        """The point the network is sent to."""
        if self.nav == "given":
            r = math.hypot(self.goal[0] - c[0], self.goal[1] - c[1])
            if self.look_ahead and r > self.look_ahead:
                k = self.look_ahead / r
                return (c[0] + k * (self.goal[0] - c[0]), c[1] + k * (self.goal[1] - c[1]))
            return self.goal
        return self.waypoints[-1] if self.nav == "goal" else self.echoes.carrot(c, self.waypoints[-1])

    def _listen(self):
        s, d = self.snake, self.snake.data
        wedges = d.xpos[s.wedge_body].copy()
        turn = 0.0
        if self.robot is not None:                  # the echoes go where the robot believes to be
            dx, dy, turn = self.robot.look()
            c = self.com()
            wedges = rotate(wedges - c, turn) + c + (dx, dy, 0)
        for w, r, n in self.read_tof():
            self.echoes.add(wedges[w], rotate(n, turn) if turn else n, r, wedges, TOF_RANGE)

    def way_left(self) -> float:
        """Distance the reward counts. Without the waypoint hint: the way through the middle of the gap."""
        c = self.com()
        g = self.waypoints[-1]
        if self.nav == "given" or self.wall is None or c[1] > self.wall[1]:
            g = self.goal if self.nav == "given" else g
            return math.hypot(c[0] - g[0], c[1] - g[1])
        gx, wy, _ = self.wall
        return math.hypot(c[0] - gx, c[1] - wy) + math.hypot(g[0] - gx, g[1] - wy)

    def read_tof(self):
        """[(wedge, distance or None, beam direction in the world)] of the distance sensors, with noise."""
        s, d = self.snake, self.snake.data
        out = []
        hit = np.zeros(1, np.int32)
        for w in TOF_WEDGES:
            b = s.wedge_body[w]
            n = d.xmat[b].reshape(3, 3) @ SLOPE_NORMAL
            r = mujoco.mj_ray(s.model, d, d.xpos[b] + 1e-3 * n, n, None, 1, b, hit)
            r = None if r < 0 or r > TOF_RANGE else float(np.clip(r + self.np_random.normal(0, TOF_NOISE), 0.01, TOF_RANGE))
            out.append((w, r, n))
        return out

    def _sense(self, rot):
        x = np.zeros((self.num_joints, SENSE_CHANNELS), np.float32)
        if self.sense in ("load", "all"):
            lim = self.snake.p.torque_limit
            noise = self.np_random.normal(0, LOAD_NOISE, (self.num_joints, 2))
            x[:, 0] = self.snake.data.actuator_force / lim + noise[:, 0]
            x[:, 1] = self._peaks / lim + noise[:, 1]
        if self.sense == "all":
            for w, r, n in self.read_tof():       # sensor of wedge w is listed at the joint after it
                x[w, 2] = r is not None
                x[w, 3] = (TOF_RANGE if r is None else r) / 0.25
                x[w, 4:7] = rot @ n
        return x

    def _place_gap(self, c):
        """Wall across the arena beyond the robot, facing +y (the heading of the robot is random)."""
        rng = self.np_random
        width = float(rng.uniform(*self.gap))
        lo, hi = self.gap_side
        u = float(rng.uniform(-1, 1))
        gx = float(c[0] + math.copysign(lo + (hi - lo) * abs(u), u))
        wy = float(c[1] + rng.uniform(*self.gap_distance))
        self._set_walls(gx, wy, width)
        off = float(rng.uniform(-1, 1)) * self.map_error if self.map_error else 0.0
        self.waypoints = [(gx + off, wy - 0.2), (gx + off, wy + 0.2), (gx + off + float(rng.uniform(-0.3, 0.3)), wy + 0.3)]

    def _set_walls(self, gx, wy, width):
        d = self.snake.data
        for i, sg in enumerate((-1, 1)):
            b = self.snake.model.body_mocapid[self.snake.model.body(f"gapw{i}").id]
            d.mocap_pos[b] = (gx + sg * (width / 2 + 1.2), wy, 0.15)
        self.wall = (gx, wy, width)
        mujoco.mj_forward(self.snake.model, d)

    def waypoint_reached(self) -> bool:
        """In front of the gap and at the goal: within `tol`. Behind the gap: past the wall by 15 cm."""
        if self.wall is not None and len(self.waypoints) == 2:
            return self.com()[1] > self.wall[1] + 0.15
        return self.goal_distance() < self.tol

    def action_masks(self):
        return self._mask & ~self._blocked if (self._mask & ~self._blocked).any() else self._mask

    # --- gym API ---------------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        s = self.snake
        s.on_sample = None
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
        self.wall = None
        self._peaks[:] = 0
        if self.gap is not None and self.np_random.uniform() < self.gap_share:
            self._place_gap(c)
            self.goal = self.waypoints[0]
        elif options and "goal" in options:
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
        if self.wall is None:
            self.waypoints = [self.goal]
        self.has_gap = self.wall is not None
        if self.nav != "given":
            self.waypoints = self.waypoints[-1:]
            self.goal = self.waypoints[0]
        if self.echoes is not None:
            self.echoes.clear()
            if self.sense == "all":
                s.on_sample = self._listen
                for _ in range(3):
                    self._listen()
        self.steps = 0
        self._blocked = np.zeros(2 * self.num_joints, dtype=bool)
        self._blocked_at = {}
        self._mask = self._mask_now()
        self._dist = self.way_left()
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
            self._peaks = r.info.get("joint_peaks", self._peaks * 0)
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
        d = self.way_left()
        reward += self.progress_scale * (self._dist - d)
        self._dist = d
        success = False
        if not terminated and self.waypoint_reached():
            reward += 1.0
            if len(self.waypoints) == 1:
                success = terminated = True
            else:
                self.waypoints = self.waypoints[1:]
                self.goal = self.waypoints[0]
                self._dist = self.way_left()
        info.update(distance=d, success=success, sim_time=s.time, gap=self.has_gap,
                    waypoints_left=len(self.waypoints) - success
                    + (self.nav != "given" and self.has_gap and self.com()[1] < self.wall[1]))
        truncated = not terminated and self.steps >= self.max_steps
        return self._obs(), float(reward), terminated, truncated, info
