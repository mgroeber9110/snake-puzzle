"""Spin table and planner for crawling in one base shape (docs/real-tasks.md, section 4.12).

A spin turns one joint by four quarter turns, so the robot is back in its base shape afterwards but somewhere else.
`SpinTable` measures once in the simulation, for every resting position of the shape and every spin: how far the
centre of mass moves, how much the robot turns, on which side it ends, and which patch of floor it sweeps.
`plan` searches (weighted A*) for a sequence of spins to a goal whose swept patches stay clear of obstacles.
Obstacles are a `Clearance` grid: from the true map (rectangles) or from the robot's own echo map.
"""

from __future__ import annotations

import heapq
import math

import mujoco
import numpy as np

from .kinematics import is_valid, twist
from .robot import PhysicalSnake

SAME_SIDE = math.cos(math.radians(12))
Z_WALL = 0.3


def com(s):
    w = s.model.body_mass[s.wedge_body]
    return (s.data.xipos[s.wedge_body] * w[:, None]).sum(0) / w.sum()


def chain_geometry(s):
    """(joints, 6): middle of each joint relative to the centre of mass (m) and direction of its hinge axis."""
    pos = s.data.xipos[s.wedge_body]
    axis = s.data.xmat[s.wedge_body[1:]].reshape(-1, 3, 3)[:, :, 1]
    return np.concatenate([0.5 * (pos[:-1] + pos[1:]) - com(s), axis], 1)


def can_spin(angles, joint, d):
    a = angles
    for _ in range(3):
        a = twist(a, joint, d)
        if not is_valid(a):
            return False
    return True


class SpinTable:
    """rests[k]: rotation of wedge 0 in the resting position k at heading 0. spins[k]: list of dicts with
    joint, dir, path (4, 2) of the centre after each quarter turn, turn (rad), rest (index after the spin),
    swept (m, 2); all in the frame with the centre of mass at the start as origin."""

    def __init__(self, angles, max_rests: int = 8, cell: float = 0.02):

        self.angles = np.asarray(angles)
        self.cell = cell
        self.rests, self.spins, self.foot, self.chain = [], [], [], []
        s = self.s = PhysicalSnake()
        s.reset(self.angles)
        self.starts = [self._state()]
        self.rests.append(self._rot())
        todo = [(j, d) for j in range(s.num_joints) for d in (1, -1) if can_spin(self.angles, j, d)]
        k = 0
        while k < len(self.starts):
            self._restore(self.starts[k])
            self.foot.append(self._grid(self._corners() - com(s)[:2]))
            self.chain.append(chain_geometry(s))
            self.spins.append([x for x in (self._spin(k, j, d, max_rests) for j, d in todo) if x])
            k += 1
        del self.s

    def _state(self):
        return self.s.data.qpos.copy(), self.s.target.copy()

    def _restore(self, st):
        s, m = self.s, mujoco
        m.mj_resetData(s.model, s.data)
        s.data.qpos[:] = st[0]
        s.angles, s.target = self.angles.copy(), st[1].copy()
        s.data.ctrl[:] = s.target
        s._set_wedge_contacts(None)
        m.mj_forward(s.model, s.data)
        s._run(0.05)

    def _rot(self):
        return self.s.data.xmat[self.s.wedge_body[0]].reshape(3, 3).copy()

    def _corners(self):
        """Floor positions of the corners of all wedges (below the top of a wall)."""
        s = self.s
        u = s.p.length_unit / 2
        c = np.array([[x, y, z] for x in (-u, u) for y, z in ((-u, -u), (-u, u), (u, -u))])
        R = s.data.xmat[s.wedge_body].reshape(-1, 3, 3)
        p = (np.einsum("wij,cj->wci", R, c) + s.data.xpos[s.wedge_body][:, None]).reshape(-1, 3)
        return p[p[:, 2] < Z_WALL, :2]

    def _grid(self, p):
        return np.unique(np.round(p / self.cell).astype(int), axis=0) * self.cell

    def _spin(self, k, j, d, max_rests):
        s = self.s
        self._restore(self.starts[k])
        c0, pts, path = com(s)[:2].copy(), [self._corners()], []
        s.on_sample, s.sample_every = lambda: pts.append(self._corners()), 40
        ok = True
        for _ in range(4):
            if not s.move(j, d).done:
                ok = False
                break
            path.append(com(s)[:2] - c0)
        s.on_sample = None
        if not ok:
            return None
        R = self._rot()
        rest, turn = locate(self.rests, R)
        if rest is None:
            if len(self.rests) >= max_rests:
                return None
            self.rests.append(R)
            self.starts.append(self._state())
            rest, turn = len(self.rests) - 1, 0.0
        elif math.hypot(*path[-1]) < 0.01 and abs(turn) < 0.05 and rest == k:
            return None                # goes nowhere
        return dict(joint=j, dir=d, path=np.array(path), turn=turn, rest=rest, swept=self._grid(np.concatenate(pts) - c0))


def locate(rests, R):
    """(resting position, heading) of the wedge-0 rotation R; (None, 0) if it lies on a side not in the table."""
    up = np.array([R[2] @ R0[2] for R0 in rests])
    k = int(np.argmax(up))
    if up[k] < SAME_SIDE:
        return None, 0.0
    D = R @ rests[k].T
    return k, math.atan2(D[1, 0] - D[0, 1], D[0, 0] + D[1, 1])


class Clearance:
    """Distance to the nearest obstacle on a 2 cm grid of the arena."""

    def __init__(self, arena: float, cell: float = 0.02):
        self.half, self.cell = arena + 0.1, cell
        self.n = int(math.ceil(2 * self.half / cell))
        x = (np.arange(self.n) + 0.5) * cell - self.half
        self.x, self.y = np.meshgrid(x, x, indexing="ij")
        self.d = np.minimum(arena - np.abs(self.x), arena - np.abs(self.y))      # the arena walls are always known

    def add_rect(self, x0, y0, x1, y1):
        dx = np.maximum(np.maximum(x0 - self.x, self.x - x1), 0)
        dy = np.maximum(np.maximum(y0 - self.y, self.y - y1), 0)
        inside = np.minimum(np.minimum(self.x - x0, x1 - self.x), np.minimum(self.y - y0, y1 - self.y))
        self.d = np.minimum(self.d, np.where(inside > 0, -inside, np.hypot(dx, dy)))
        self._way = (None,)
        return self

    def add_points(self, px, py, radius=0.02):
        p = np.unique(np.stack([px, py], 1), axis=0) if len(px) else np.zeros((0, 2))
        for x, y in p:
            self.d = np.minimum(self.d, np.hypot(self.x - x, self.y - y) - radius)
        self._way = (None,)
        return self

    def at(self, p):
        ij = np.clip(((p + self.half) / self.cell).astype(int), 0, self.n - 1)
        return self.d[ij[..., 0], ij[..., 1]]

    def distance_map(self, goal, room: float, step: int = 2):
        """Way to the goal for the centre of the robot, over cells with `room` around them if possible."""
        d = self.d[::step, ::step]
        n = d.shape[0]
        cost = 1 + 6 * np.clip((room - d) / room, 0, 1) + 200 * (d < 0.03)
        best = np.full((n, n), np.inf)
        g = tuple(np.clip(((np.asarray(goal) + self.half) / (self.cell * step)).astype(int), 0, n - 1))
        best[g] = 0
        heap = [(0.0, g)]
        nb = [(a, b, math.hypot(a, b) * self.cell * step * 0.5) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]
        cost, bl = cost.tolist(), best.tolist()
        while heap:
            c, (i, j) = heapq.heappop(heap)
            if c > bl[i][j]:
                continue
            ci = cost[i][j]
            for a, b, w in nb:
                u, v = i + a, j + b
                if 0 <= u < n and 0 <= v < n:
                    k = c + w * (ci + cost[u][v])
                    if k < bl[u][v]:
                        bl[u][v] = k
                        heapq.heappush(heap, (k, (u, v)))
        bl = np.array(bl)
        return lambda p: bl[tuple(np.clip(((np.asarray(p) + self.half) / (self.cell * step)).astype(int), 0, n - 1).T)]


def plan(table: SpinTable, pose, goal, clear: Clearance, tol=0.08, margin=0.01, max_nodes=1500, banned=(), weight=2.0,
         per_spin=0.15, room=0.16):
    """pose = (x, y, heading, rest). Returns (list of (joint, dir), reached). If the goal is not reached within
    `max_nodes`, the spins toward the most promising pose found."""
    key = (float(goal[0]), float(goal[1]), room)
    if getattr(clear, "_way", (None,))[0] != key:
        clear._way = (key, clear.distance_map(goal, room))
    way = clear._way[1]
    if not hasattr(table, "_flat"):
        table._flat = []
        for sp in table.spins:
            lens = [len(x["swept"]) for x in sp]
            table._flat.append((np.concatenate([x["swept"] for x in sp]), np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(int),
                                np.array([x["path"] for x in sp])) if sp else None)
    goal = np.asarray(goal, float)
    h0 = float(way(np.array(pose[:2])))
    heap = [(h0, 0, 0.0, tuple(pose), None, None)]
    seen, parent, count = {}, {}, 0
    best = (h0, None)

    def seq(node):
        out = []
        while node is not None:
            node, act = parent[node]
            if act:
                out.append(act)
        return out[::-1]

    nodes = 0
    while heap and nodes < max_nodes:
        f, _, g, (x, y, h, k), par, act = heapq.heappop(heap)
        key = (round(x / 0.04), round(y / 0.04), round(h / 0.26) % 24, k)
        if key in seen:
            continue
        me = nodes
        nodes += 1
        seen[key] = me
        parent[me] = (par, act)
        hh = float(way(np.array([x, y])))
        if hh < best[0] - 1e-6:
            best = (hh, me)
        if table._flat[k] is None:
            continue
        swept, first, paths = table._flat[k]
        c, sn = math.cos(h), math.sin(h)
        rot = np.array([[c, sn], [-sn, c]])
        ok = np.minimum.reduceat(clear.at(swept @ rot + (x, y)), first) > margin
        world = paths @ rot + (x, y)
        for i in np.flatnonzero(ok):
            sp = table.spins[k][i]
            a = (sp["joint"], sp["dir"])
            if par is None and me == 0 and a in banned:
                continue
            if (np.hypot(*(world[i] - goal).T) < tol).any():
                parent[-1] = (me, a)
                return seq(-1), True
            nx, ny = world[i, -1]
            ng = g + sp.get("cost", per_spin)
            count += 1
            heapq.heappush(heap, (ng + weight * float(way(np.array([nx, ny]))), count, ng, (nx, ny, h + sp["turn"], sp["rest"]), me, a))
    return (seq(best[1]) if best[1] is not None else []), False
