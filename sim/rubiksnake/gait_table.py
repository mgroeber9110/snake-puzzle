"""What full turns of one, two or three joints at the same time do to the robot, without pauses (section 4.18).

Same form as SpinTable (spins.py), so SpinSteer can use it: rests, and per resting side a list of dicts with joints, path,
turn and rest. All single joints and pairs are measured; third joints only on top of the `best` furthest pairs per side.
"""

from __future__ import annotations

import itertools
import math
from multiprocessing import Pool

import numpy as np

from .gait_env import GaitEnv
from .spins import com, locate

ENV = {}


def action(joints, picks):
    a = np.zeros(picks, int)
    for i, (j, d) in enumerate(joints):
        a[i] = 1 + 2 * j + (d < 0)
    return a


def _turn(job):
    """(way x, way y, rotation of wedge 0, state) after one full turn from `start`, or None if it doesn't work."""
    angles, start, joints, period = job
    e = ENV.setdefault(period, GaitEnv(period=period, seconds=1e9, picks=3, radius=9, timestep=0.002))
    e.reset(seed=0, options=dict(angles=angles, direction=0.0))
    s = e.snake
    if start is not None:
        s.data.qpos[:], s.data.qvel[:], s.target = start[0], 0, start[1].copy()
        s.data.ctrl[:] = s.target
        s._run(0.05)
    c = com(s)[:2].copy()
    for _ in range(4 if joints else 0):
        _, _, broken, _, _ = e.step(action(joints, 3))
        if broken or e.jams or (e.last != 0).sum() != len(joints):
            return None
    s._run(0.2)
    R = s.data.xmat[s.wedge_body[0]].reshape(3, 3).copy()
    return *(com(s)[:2] - c), R, (s.data.qpos.copy(), s.target.copy())


class GaitTable:
    def __init__(self, angles, period: float = 0.4, joints: int = 3, best: int = 15, max_rests: int = 8, workers: int = 4):
        self.angles, self.period = np.asarray(angles), period
        one = [((j, d),) for j in range(len(self.angles)) for d in (1, -1)]
        two = [(a[0], b[0]) for a, b in itertools.combinations(one, 2) if a[0][0] != b[0][0]]
        self.rests, self.spins, starts = [], [], [None]
        R, st = _turn((self.angles, None, (), period))[2:]
        self.rests, starts = [R], [st]
        with Pool(workers) as p:
            while len(self.spins) < len(starts):
                k, out = len(self.spins), []

                def measure(sets):
                    for js, r in zip(sets, p.map(_turn, [(self.angles, starts[k], js, period) for js in sets], chunksize=8)):
                        if r is None:
                            continue
                        rest, turn = locate(self.rests, r[2])
                        if rest is None:
                            if len(self.rests) >= max_rests:
                                continue
                            self.rests.append(r[2])
                            starts.append(r[3])
                            rest, turn = len(self.rests) - 1, 0.0
                        out.append(dict(joints=js, path=np.array([r[:2]]), turn=turn, rest=rest))

                measure(one + (two if joints > 1 else []))
                if joints > 2:
                    far = sorted((sp for sp in out if len(sp["joints"]) == 2), key=lambda sp: -math.hypot(*sp["path"][-1]))[:best]
                    measure(sorted({tuple(sorted((*sp["joints"], o[0]))) for sp in far for o in one if o[0][0] not in [j for j, _ in sp["joints"]]}))
                self.spins.append(out)
