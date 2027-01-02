"""The snake as a robot lying on the floor (physics v2, docs/continuous-control.md).

`PhysicalSnake` keeps one running simulation: moves are executed one after the
other, so the pose of the snake on the floor carries over from move to move.
`move()` is the scripted low-level controller of step A: the target of the
twisted joint ramps by 90 degrees, every other servo holds its quarter turn.
A failed move is driven back, and the result says why it failed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

from .kinematics import is_valid, twist
from .mjcf import Physics, build_model, robot_physics

QUARTER = math.pi / 2


@dataclass
class MoveResult:
    done: bool
    cause: str                 # "ok", "torque", "collision", "drift", "settle" (pushed off after the move), "invalid"
    sim_time: float            # s until arrival or the time limit
    peak_torque: float         # N m, largest servo torque during the move (all joints)
    joint_torque: float        # N m, largest torque of the twisted joint
    tilt_change: float         # rad, rotation of the wedge that turned least (the snake rolled or tipped)
    max_drift: float           # rad, largest deviation of another joint
    wedge_contact: bool        # wedge-wedge contact force across the twisted joint during the move
    lifted: int = 0            # wedges off the floor at the end
    info: dict = field(default_factory=dict)


class PhysicalSnake:
    def __init__(self, num_wedges: int = 24, physics: Physics | None = None, all_contacts: bool = True):
        self.p = physics or robot_physics()
        self.all_contacts = all_contacts
        assert self.p.free_base, "PhysicalSnake needs a free base (robot_physics)"
        self.model = build_model(num_wedges, self.p)
        self.data = mujoco.MjData(self.model)
        self.num_wedges = num_wedges
        self.num_joints = num_wedges - 1
        m = self.model
        self.jq = np.array([m.jnt_qposadr[m.joint(f"j{j}").id] for j in range(self.num_joints)])
        self.jv = np.array([m.jnt_dofadr[m.joint(f"j{j}").id] for j in range(self.num_joints)])
        self.wedge_geoms = np.array([m.geom(f"g{k}").id for k in range(num_wedges)])
        self.floor_geom = m.geom("floor").id
        self.wedge_body = np.array([m.body(f"w{k}").id for k in range(num_wedges)])
        self.angles = np.zeros(self.num_joints, dtype=np.int64)
        self.time = 0.0
        self.frames: list | None = None    # set to [] to record (time, base pos, base quat, joint angles)
        self.on_sample = None        # called every sample_every steps, also during moves (onboard sensors)
        self.sample_every = 50
        self.frame_every = max(1, int(round(1 / (30 * self.p.timestep))))  # 30 frames per second
        self._k = 0

    # --- state -------------------------------------------------------------------------------
    def joint_q(self) -> np.ndarray:
        return self.data.qpos[self.jq].copy()

    def joint_error(self) -> float:
        """Largest deviation of a joint from its quarter turn (modulo a full turn)."""
        e = self.joint_q() - self.angles * QUARTER
        return float(np.abs((e + math.pi) % (2 * math.pi) - math.pi).max())

    def reset(self, angles, settle: float = 1.0):
        """Place the snake with these angles above the floor and let it settle."""
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        q = np.asarray(angles, dtype=float) * QUARTER
        d.qpos[self.jq] = q
        d.ctrl[:] = q
        self.target = q.copy()   # continuous servo targets: a joint at 3 quarter turns twisted by +1 goes to 2 pi, not 0
        mujoco.mj_forward(m, d)
        # lift so that the lowest vertex is just above the floor
        lowest = min(d.geom_xpos[g][2] for g in self.wedge_geoms) - 0.75 * self.p.length_unit
        d.qpos[2] -= lowest - 0.002
        mujoco.mj_forward(m, d)
        self.angles = np.asarray(angles, dtype=np.int64).copy()
        self._set_wedge_contacts(None)
        if self.frames is not None:
            self.record({"reset": [int(x) for x in self.angles]})
        self._run(settle)

    def _set_wedge_contacts(self, joint):
        """joint None: all wedge pairs collide, as in a real snake (the servos are soft, so parts on
        the same side of the twisted joint can move against each other too). Otherwise only pairs
        across the twisted joint, as MujocoExecutor with its rigid holding springs. Bit 8 = floor."""
        m = self.model
        g = self.wedge_geoms
        if joint is None or self.all_contacts:
            m.geom_contype[g] = 9
            m.geom_conaffinity[g] = 1
            return
        m.geom_contype[g[: joint + 1]] = 8
        m.geom_conaffinity[g[: joint + 1]] = 1
        m.geom_contype[g[joint + 1:]] = 9
        m.geom_conaffinity[g[joint + 1:]] = 0

    def _step(self):
        mujoco.mj_step(self.model, self.data)
        self._k += 1
        if self.frames is not None and self._k % self.frame_every == 0:
            self.record()
        if self.on_sample is not None and self._k % self.sample_every == 0:
            self.on_sample()

    def record(self, event=None):
        d = self.data
        f = [round(self._k * self.p.timestep, 4), [round(float(x), 5) for x in d.qpos[:3]],
             [round(float(x), 5) for x in d.qpos[3:7]], [round(float(x), 4) for x in d.qpos[self.jq]]]
        if event is not None:
            f.append(event)
        self.frames.append(f)

    def _run(self, seconds: float):
        for _ in range(int(round(seconds / self.p.timestep))):
            self._step()
        self.time += seconds

    def wedge_rots(self) -> np.ndarray:
        return self.data.xmat[self.wedge_body].reshape(-1, 3, 3).copy()

    def wedge_penetration(self) -> float:
        """Deepest overlap between two wedges right now (m, 0 if none)."""
        d = self.data
        worst = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            if c.geom1 != self.floor_geom and c.geom2 != self.floor_geom:
                worst = max(worst, -c.dist)
        return worst

    def wedge_contact_force(self) -> float:
        d, m = self.data, self.model
        f = np.zeros(6)
        worst = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            if c.geom1 == self.floor_geom or c.geom2 == self.floor_geom:
                continue
            mujoco.mj_contactForce(m, d, i, f)
            worst = max(worst, abs(f[0]))
        return worst

    def lifted_wedges(self) -> int:
        """Wedges whose centre is more than one cell above the floor."""
        z = self.data.geom_xpos[self.wedge_geoms][:, 2]
        return int((z > self.p.length_unit).sum())

    # --- the scripted controller (step A) ----------------------------------------------------
    def move(self, joint: int, direction: int, contact_threshold: float = 0.5) -> MoveResult:
        """Twist `joint` by `direction` quarter turns; on failure drive it back."""
        m, d, p = self.model, self.data, self.p
        new = twist(self.angles, joint, direction)
        if not is_valid(new):
            return MoveResult(False, "invalid", 0.0, 0.0, 0.0, 0.0, 0.0, False)
        self._set_wedge_contacts(joint)
        hold = self.target.copy()
        start = d.qpos[self.jq[joint]]
        goal = hold[joint] + direction * QUARTER
        others = np.ones(self.num_joints, dtype=bool)
        others[joint] = False
        rot0 = self.wedge_rots()
        ramp = max(1, int(round(p.twist_time / p.timestep)))
        steps = int(round(p.time_limit / p.timestep))
        peak = jpeak = drift = pen = 0.0
        peaks = np.zeros(self.num_joints)
        contact = False
        arrived = False
        k_done = steps
        for k in range(1, steps + 1):
            d.ctrl[:] = hold
            d.ctrl[joint] = start + (goal - start) * min(1.0, k / ramp)
            self._step()
            if k % 5 == 0:
                tq = np.abs(d.actuator_force)
                np.maximum(peaks, tq, out=peaks)
                peak = max(peak, tq.max())
                jpeak = max(jpeak, tq[joint])
                drift = max(drift, np.abs(d.qpos[self.jq][others] - hold[others]).max())
                pen = max(pen, self.wedge_penetration())
                if not contact and self.wedge_contact_force() > contact_threshold:
                    contact = True
            if k >= ramp and abs(d.qpos[self.jq[joint]] - goal) < p.tolerance \
                    and abs(d.qvel[self.jv[joint]]) < 1.0:
                arrived = True
                k_done = k
                break
        self.time += k_done * p.timestep
        # Contact between wedges is allowed (parts may rest on each other under gravity);
        # it only explains a move that did not arrive.
        done = arrived and drift <= p.max_drift
        if done:
            cause = "ok"
        elif not arrived:
            cause = "collision" if contact else "torque"
        else:
            cause = "drift"
        if done:
            self.angles = new
            self.target[joint] = goal
            d.ctrl[:] = self.target
        else:
            d.ctrl[:] = hold  # drive back
        self._run(0.5)
        self._set_wedge_contacts(None)
        # After the move the snake settles (it may roll or fall over). If that pushes a joint off its
        # quarter turn, the robot is no longer in the shape it thinks it is in.
        settle_err = self.joint_error()
        if settle_err > p.max_drift:
            done, cause = False, "settle"
        # Roll: rotation of the wedge that turned least. One side of the joint should stay where it
        # is; if every wedge turned, the snake rolled or tipped over.
        rel = np.einsum("kji,kjl->kil", rot0, self.wedge_rots())
        tilt = float(np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2) - 1) / 2, -1, 1)).min())
        return MoveResult(bool(done), cause, k_done * p.timestep, float(peak), float(jpeak), tilt,
                          float(drift), bool(contact), self.lifted_wedges(), dict(settle_error=settle_err, penetration=pen, joint_peaks=peaks))


class RobotExecutor:
    """`PhysicalSnake` behind the executor interface of RubikSnakeEnv (`execute(angles, joint, direction)`).

    The robot keeps its pose on the floor between moves. If the environment asks for a move from other angles
    than the robot has (new episode), the robot is put down afresh in that shape. A move that fails and leaves
    a joint off its quarter turn afterwards also puts the robot down afresh (counted in `rescues`).
    """

    def __init__(self, num_wedges: int = 24, physics: Physics | None = None, check_exact: bool = True):
        from .executor import KinematicExecutor, TwistResult
        self.snake = PhysicalSnake(num_wedges, physics)
        self.TwistResult = TwistResult
        self.exact = KinematicExecutor() if check_exact else None
        self.placed = False
        self.rescues = 0
        self.through_blocked = 0   # moves done physically although the exact sweep blocks them
        self.log: list = []

    def execute(self, angles, joint: int, direction: int):
        angles = np.asarray(angles, dtype=np.int64)
        if not self.placed or not np.array_equal(angles, self.snake.angles):
            self.placed = True
            self.snake.reset(angles)
        r = self.snake.move(joint, direction)
        exact_free = None if self.exact is None else self.exact.execute(angles, joint, direction).done
        if r.done and exact_free is False:
            self.through_blocked += 1
        if not r.done and self.snake.joint_error() > self.snake.p.max_drift:
            self.rescues += 1
            self.snake.reset(angles)
        if self.snake.frames is not None:
            self.snake.record({"move": [joint, direction], "done": r.done, "cause": r.cause})
        self.log.append(dict(joint=joint, direction=direction, done=r.done, cause=r.cause, exact_free=exact_free,
                             roll=round(r.tilt_change, 3), joint_torque=round(r.joint_torque, 3),
                             drift=round(r.max_drift, 3), penetration=round(r.info["penetration"], 5)))
        return self.TwistResult(done=r.done, blocked=not r.done, sim_time=r.sim_time)
