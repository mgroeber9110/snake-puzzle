"""What the robot has seen so far: a grid of the floor built from its distance sensors (docs/real-tasks.md, 4.9).

Every beam marks the cells it passes at wall height as free and the cell of its echo as a hit. The robot knows its own
pose (overhead camera) and shape (servos), so echoes from itself or from the floor are dropped. `scan` turns the grid
into a fixed-size observation, `carrot` plans a path to the goal (cells never seen count as free) and returns a
point a little ahead on it.
"""

from __future__ import annotations

import heapq
import math

import numpy as np

CELL = 0.05
SECTORS = 24
SCAN_RANGE = 1.0
SCAN_CHANNELS = 2 * SECTORS
Z_MIN, Z_MAX = 0.015, 0.28      # heights at which an echo or a free beam says something about walls
SELF = 0.045                    # echoes closer than this to a wedge centre are the robot itself


class EchoMap:
    def __init__(self, arena: float):
        self.half = arena + CELL
        self.n = int(math.ceil(2 * self.half / CELL))
        x = (np.arange(self.n) + 0.5) * CELL - self.half
        self.cx, self.cy = np.meshgrid(x, x, indexing="ij")
        self.clear()

    def clear(self):
        self.hit = np.zeros((self.n, self.n), np.int32)
        self.free = np.zeros((self.n, self.n), np.int32)

    def _ij(self, p):
        return np.clip(((np.asarray(p)[..., :2] + self.half) / CELL).astype(int), 0, self.n - 1)

    def add(self, origin, direction, r, wedges, max_range: float):
        """One beam; r None = no echo. `wedges`: centres of the robot's wedges."""
        end = max_range if r is None else r - 0.06
        t = np.arange(0.03, end, CELL / 2)
        if len(t):
            p = origin + t[:, None] * direction
            p = p[(p[:, 2] > 0) & (p[:, 2] < Z_MAX)]
            if len(p):
                ij = np.unique(self._ij(p), axis=0)
                self.free[ij[:, 0], ij[:, 1]] += 1
        if r is not None:
            p = origin + r * direction
            if Z_MIN < p[2] < Z_MAX and np.sqrt(((wedges - p) ** 2).sum(1)).min() > SELF:
                i, j = self._ij(p)
                self.hit[i, j] += 1

    def walls(self):
        return (self.hit >= 2) & (self.hit > 0.2 * self.free)

    def scan(self, pos, heading: float):
        """Per 15 degree sector around `pos`, first sector centred on `heading`: distance of the nearest wall seen
        and of the farthest free cell seen (in units of 25 cm; nothing seen: 4 and 0)."""
        dx, dy = self.cx - pos[0], self.cy - pos[1]
        dist = np.hypot(dx, dy)
        sec = np.round((np.arctan2(dy, dx) - heading) / (2 * math.pi / SECTORS)).astype(int) % SECTORS
        near = np.full(SECTORS, SCAN_RANGE)
        far = np.zeros(SECTORS)
        w = self.walls()
        ok = w & (dist < SCAN_RANGE)
        np.minimum.at(near, sec[ok], dist[ok])
        ok = (self.free > 0) & ~w & (dist < SCAN_RANGE)
        np.maximum.at(far, sec[ok], dist[ok])
        return (np.concatenate([near, far]) / 0.25).astype(np.float32)

    def carrot(self, pos, goal, ahead: float = 0.25):
        w = self.walls()
        if not w.any() or math.hypot(goal[0] - pos[0], goal[1] - pos[1]) <= ahead:
            return tuple(goal)
        hx, hy = self.cx[w], self.cy[w]
        clear = np.sqrt(((self.cx[..., None] - hx) ** 2 + (self.cy[..., None] - hy) ** 2).min(-1))
        cost = 1 + 8 * np.clip((0.2 - clear) / 0.2, 0, 1) + 40 * (clear < 0.09) + 400 * w
        s, g = tuple(self._ij(pos)), tuple(self._ij(goal))
        best = np.full(cost.shape, np.inf)
        best[g] = 0
        nxt, heap = {}, [(0.0, g)]
        while heap:                       # from the goal back to the robot
            c, u = heapq.heappop(heap)
            if u == s:
                break
            if c > best[u]:
                continue
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    v = (u[0] + di, u[1] + dj)
                    if v == u or not (0 <= v[0] < self.n and 0 <= v[1] < self.n):
                        continue
                    k = c + math.hypot(di, dj) * 0.5 * (cost[u] + cost[v])
                    if k < best[v]:
                        best[v] = k
                        nxt[v] = u
                        heapq.heappush(heap, (k, v))
        u = s
        while u in nxt and math.hypot(self.cx[u] - pos[0], self.cy[u] - pos[1]) < ahead:
            u = nxt[u]
        return (float(self.cx[u]), float(self.cy[u])) if u != g else tuple(goal)
