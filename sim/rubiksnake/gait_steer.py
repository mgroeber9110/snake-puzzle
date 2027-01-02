"""Running in a given direction with full turns, one after the other without a pause (section 4.18).

The choice comes from a spin table (spins.py, one joint at a time) or a gait table (gait_table.py, up to three at once): at the end of every full turn the next joint is the first of the sequence of `depth` turns that
brings the robot furthest along the direction. The mark for the learned gaits, and their first teacher.
"""

from __future__ import annotations

import math

import numpy as np

from .spins import locate


class SpinSteer:
    def __init__(self, table, depth: int = 3, sideways: float = 0.25):
        self.table, self.depth = table, depth
        self.sets = []
        for spins in table.spins:
            self.sets.append((np.array([(*sp["path"][-1], sp["turn"]) for sp in spins]).reshape(-1, 3), np.array([sp["rest"] for sp in spins], int)))
        self.sideways = sideways

    def choose(self, env):
        """Action of GaitEnv. Call it every step; it only decides anew when the robot is in its base shape."""
        s = env.snake
        if np.array_equal(s.angles, self.table.angles):
            R = s.data.xmat[s.wedge_body[0]].reshape(3, 3)
            k, h = locate(self.table.rests, R)
            if k is None:
                k = int(np.argmax([R[2] @ R0[2] for R0 in self.table.rests]))
                D = R @ self.table.rests[k].T
                h = math.atan2(D[1, 0] - D[0, 1], D[0, 0] + D[1, 1])
            self.now = self._best(k, h - env.dir)
        a = np.zeros(len(env.action_space.nvec), int)
        for i, (j, d) in enumerate(self.now or ()):
            a[i] = 1 + 2 * j + (d < 0)
        return a

    def _best(self, k, h):
        # beam search over sequences: (gain along, side, rest, heading, first)
        beam = [(0.0, 0.0, 0.0, k, h, None)]
        for _ in range(self.depth):
            new = []
            for _, x, y, k, h, first in beam:
                e, rest = self.sets[k]
                if not len(e):
                    continue
                c, s = math.cos(h), math.sin(h)
                X, Y = x + c * e[:, 0] - s * e[:, 1], y + s * e[:, 0] + c * e[:, 1]
                v = X - self.sideways * np.abs(Y)
                for i in np.argsort(-v)[:12]:
                    sp = self.table.spins[k][i]
                    new.append((float(v[i]), float(X[i]), float(Y[i]), int(rest[i]), h + float(e[i, 2]), first or sp.get("joints") or ((sp["joint"], sp["dir"]),)))
            if not new:
                break
            beam = sorted(new, key=lambda b: -b[0])[:40]
        return beam[0][5]
