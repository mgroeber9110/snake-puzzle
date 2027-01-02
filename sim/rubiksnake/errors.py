"""Errors of a real robot, added to the simulation (docs/real-tasks.md, section 4.15).

The spin table and the map describe an ideal robot. `Errors` says how the robot that is driven differs from it, and how
badly it knows its own position. Every run draws its own robot (`draw`).

pose      standard deviation of the position (m) and heading (rad) the robot believes it has. Half of the variance stays
          for the whole run (camera badly aligned with the map), the other half is new at every look.
measure   standard deviation of the measured effect of a spin: shift (m) and turn (rad), once per spin and run; the swept
          floor is off by as much as the shift.
offset    standard deviation (rad) of the true zero of each servo from the assumed one. The servo does not notice.
physics   fields of mjcf.Physics with another value, or a pair (low, high) to draw from.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

D = math.radians(1)


@dataclass
class Errors:
    pose: tuple = (0.0, 0.0)
    measure: tuple = (0.0, 0.0)
    offset: float = 0.0
    physics: dict = field(default_factory=dict)


WEAK = dict(torque_limit=1.0, kp=15.0, wedge_mass=0.06)
LEVELS = {
    "none": Errors(),
    "pose1": Errors(pose=(0.01, 3 * D)),
    "pose2": Errors(pose=(0.03, 10 * D)),
    "pose3": Errors(pose=(0.05, 20 * D)),
    "measure1": Errors(measure=(0.01, 4 * D)),
    "measure2": Errors(measure=(0.03, 12 * D)),
    "measure3": Errors(measure=(0.06, 25 * D)),
    "slippery": Errors(physics=dict(floor_friction=0.3)),
    "grippy": Errors(physics=dict(floor_friction=1.0)),
    "rubbing": Errors(physics=dict(friction=0.2)),
    "offset1": Errors(offset=1 * D),
    "offset2": Errors(offset=2 * D),
    "offset3": Errors(offset=4 * D),
    "weak": Errors(physics=WEAK),
    "mild": Errors((0.01, 3 * D), (0.01, 4 * D), 1 * D,
                   dict(floor_friction=(0.4, 0.7), friction=0.1, kp=25.0, wedge_mass=0.055)),
    "strong": Errors((0.03, 10 * D), (0.03, 12 * D), 2 * D, dict(floor_friction=(0.3, 1.0), friction=0.2, **WEAK)),
}


class Robot:
    """One robot drawn from `errors`: physics for its model, offsets of its servos, what it believes about its pose."""

    def __init__(self, errors: Errors, seed: int, num_joints: int = 23):
        self.e = errors
        self.rng = np.random.default_rng([77, seed])
        self.physics = {k: float(self.rng.uniform(*v)) if isinstance(v, tuple) else v for k, v in errors.physics.items()}
        self.offsets = self.rng.normal(0, 1, num_joints) * errors.offset
        self.bias = self.rng.normal(0, 1, 3) * self._sd()
        self.measure_rng = np.random.default_rng([78, seed])

    def _sd(self):
        p, h = self.e.pose
        return np.array([p, p, h]) / math.sqrt(2)

    def bend(self, model):
        """Put the servo offsets into the model: the encoders still read quarter turns, the wedges stand askew."""
        for j, o in enumerate(self.offsets):
            b = model.body(f"w{j + 1}").id
            q = np.zeros(4)
            mujoco.mju_mulQuat(q, model.body_quat[b].copy(), np.array([math.cos(o / 2), 0.0, math.sin(o / 2), 0.0]))
            model.body_quat[b] = q

    def look(self):
        """(dx, dy, turn) between the true pose and the one the robot believes it has, new at every look."""
        return self.bias + self.rng.normal(0, 1, 3) * self._sd()

    def measured(self, table):
        """The spin table as this robot would measure it."""
        p, h = self.e.measure
        t = copy.copy(table)
        t.__dict__.pop("_flat", None)
        t.spins = []
        for spins in table.spins:
            out = []
            for sp in spins:
                shift, turn, edge = self.measure_rng.normal(0, p, 2), self.measure_rng.normal(0, h), self.measure_rng.normal(0, p, 2)
                n = np.arange(1, len(sp["path"]) + 1)[:, None] / len(sp["path"])
                out.append(dict(sp, path=sp["path"] + n * shift, turn=sp["turn"] + turn, swept=sp["swept"] + edge))
            t.spins.append(out)
        return t


def learn(table, k, joint, d, before, after, count):
    """Correct spin (joint, d) from resting position k by what the robot just saw: poses (x, y, heading) before and after.
    `count`: dict with the number of observations per spin; the value the robot started with counts as one."""
    for sp in table.spins[k]:
        if (sp["joint"], sp["dir"]) == (joint, d):
            n = count[k, joint, d] = count.get((k, joint, d), 1) + 1
            seen = rotate(np.subtract(after[:2], before[:2]), -before[2])
            turn = (after[2] - before[2] - sp["turn"] + math.pi) % (2 * math.pi) - math.pi
            fix = (seen - sp["path"][-1]) / n
            m = len(sp["path"])
            sp["path"] = sp["path"] + np.arange(1, m + 1)[:, None] / m * fix
            sp["turn"] = sp["turn"] + turn / n
            table.__dict__.pop("_flat", None)
            return True
    return False


def rotate(v, a):
    """Rows (x, y, ...) turned by `a` about the vertical."""
    v = np.array(v, float)
    c, s = math.cos(a), math.sin(a)
    x, y = v[..., 0].copy(), v[..., 1].copy()
    v[..., 0], v[..., 1] = c * x - s * y, s * x + c * y
    return v
