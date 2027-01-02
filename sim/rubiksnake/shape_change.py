"""Changing the base shape on the way (docs/real-tasks.md, section 4.17).

`ShapeLibrary` joins the spin tables of several base shapes into one table that `spins.plan` can search. Every resting
position of every shape is one state; besides the spins there are changes: a list of quarter turns that leads from one
shape to another. Their effect is measured once in the simulation like that of a spin.
An action is (joint, direction) for a spin and (-1 - number, 0) for a change.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from .kinematics import is_valid, twist
from .robot import PhysicalSnake
from .spins import Z_WALL, com, locate

PER_MOVE = 0.15 / 4      # cost of a quarter turn in the search, as for the spins


def turns_apart(a, b):
    d = (np.asarray(a) - np.asarray(b)) % 4
    return int(np.minimum(d, 4 - d).sum())


def orders(a, b, rng, want: int, tries: int = 200):
    """Up to `want` different lists of quarter turns (joint, dir) from shape a to b without overlap in between."""
    out = []
    for _ in range(tries):
        todo = []
        for j, d in enumerate((np.asarray(b) - np.asarray(a)) % 4):
            if d:
                s = 1 if d == 1 or (d == 2 and rng.uniform() < 0.5) else -1
                todo += [(j, s)] * (2 if d == 2 else 1)
        q, seq = np.asarray(a).copy(), []
        while todo:
            free = [m for m in dict.fromkeys(todo) if is_valid(twist(q, *m))]
            if not free:
                break
            m = free[int(rng.integers(len(free)))]
            todo.remove(m)
            q = twist(q, *m)
            seq.append(m)
        if not todo and seq not in out:
            out.append(seq)
            if len(out) == want:
                break
    return out


class ShapeLibrary:
    def __init__(self, tables, max_turns: int = 8, want: int = 3, seed: int = 0, changes=None):
        """changes: list from `measure` (slow) instead of measuring here."""
        self.tables = tables
        self.first = np.concatenate([[0], np.cumsum([len(t.rests) for t in tables])]).astype(int)
        self.shape_of = [i for i, t in enumerate(tables) for _ in t.rests]
        self.rests = [R for t in tables for R in t.rests]
        self.foot = [f for t in tables for f in t.foot]
        self.spins = [[dict(sp, rest=sp["rest"] + int(self.first[i]), cost=4 * PER_MOVE) for sp in spins]
                      for i, t in enumerate(tables) for spins in t.spins]
        self.moves = []
        if changes is None:
            changes = [c for i in range(len(tables)) for c in measure(tables, i, max_turns, want, seed)]
        self.changes = changes
        for c in changes:
            self.moves.append(c["moves"])
            self.spins[self.first[c["a"]] + c["k"]].append(
                dict(joint=-len(self.moves), dir=0, path=c["path"], turn=c["turn"], rest=int(self.first[c["b"]] + c["rest"]),
                     swept=c["swept"], cost=PER_MOVE * len(c["moves"])))

    def locate(self, shape, R):
        """(state, heading) of the robot in base shape number `shape`; the closest known side if it lies on another one."""
        rests = self.tables[shape].rests
        k, h = locate(rests, R)
        if k is None:
            k = int(np.argmax([R[2] @ R0[2] for R0 in rests]))
            D = R @ rests[k].T
            h = math.atan2(D[1, 0] - D[0, 1], D[0, 0] + D[1, 1])
        return int(self.first[shape] + k), h

    def quarter_turns(self, act):
        return [(act[0], act[1])] * 4 if act[0] >= 0 else self.moves[-1 - act[0]]


def measure(tables, i, max_turns=8, want=3, seed=0):
    """The changes from shape i to all others within `max_turns` quarter turns, from every side it can lie on."""
    rng = np.random.default_rng([seed, i])
    s = PhysicalSnake()
    u = s.p.length_unit / 2
    corner = np.array([[x, y, z] for x in (-u, u) for y, z in ((-u, -u), (-u, u), (u, -u))])

    def corners():
        R = s.data.xmat[s.wedge_body].reshape(-1, 3, 3)
        p = (np.einsum("wij,cj->wci", R, corner) + s.data.xpos[s.wedge_body][:, None]).reshape(-1, 3)
        return p[p[:, 2] < Z_WALL, :2]

    a, out = tables[i], []
    for b, tb in enumerate(tables):
        if not 0 < turns_apart(a.angles, tb.angles) <= max_turns:
            continue
        for seq in orders(a.angles, tb.angles, rng, want):
            for k, (qpos, target) in enumerate(a.starts):
                mujoco.mj_resetData(s.model, s.data)
                s.data.qpos[:] = qpos
                s.angles, s.target = np.array(a.angles).copy(), target.copy()
                s.data.ctrl[:] = s.target
                s._set_wedge_contacts(None)
                mujoco.mj_forward(s.model, s.data)
                s._run(0.05)
                c0, pts, path = com(s)[:2].copy(), [corners()], [np.zeros(2)]
                s.on_sample, s.sample_every = lambda: pts.append(corners()), 40
                ok = True
                for m in seq:
                    if not s.move(*m).done:
                        ok = False
                        break
                    path.append(com(s)[:2] - c0)
                s.on_sample = None
                if not ok:
                    continue
                rest, turn = locate(tb.rests, s.data.xmat[s.wedge_body[0]].reshape(3, 3))
                if rest is None:
                    continue
                path = np.array(path)
                at = np.linspace(0, len(path) - 1, 5)[1:]           # four points like a spin
                path = np.stack([np.interp(at, np.arange(len(path)), path[:, x]) for x in (0, 1)], 1)
                swept = np.unique(np.round((np.concatenate(pts) - c0) / a.cell).astype(int), axis=0) * a.cell
                out.append(dict(a=i, k=k, b=b, moves=seq, path=path, turn=turn, rest=rest, swept=swept))
    return out
