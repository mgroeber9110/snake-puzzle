"""How many spins of a base shape still work when the servo zeros are off, for several clearances between the wedges?
(docs/real-tasks.md, section 4.15)

    python train/offset_clearance.py --shape "3L1-6L3-7R1-11L1-12L1" --offset 2 --gap 0.1 1 2

Draws --robots robots with servo offsets (standard deviation in degrees) and tries --spins random spins that work on the
ideal robot, each from a fresh start. --gap: every wedge face moved inward by this many mm.
"""

from __future__ import annotations

import argparse
import collections
import json

import numpy as np

from rubiksnake.errors import D, Errors, Robot
from rubiksnake.mjcf import robot_physics
from rubiksnake.notation import parse_notation
from rubiksnake.robot import PhysicalSnake
from rubiksnake.spins import can_spin


def trial(angles, offset, gap, seed, spins, **physics):
    r = Robot(Errors(offset=offset * D), seed)
    s = PhysicalSnake(physics=robot_physics(shrink=gap / 40, **physics))
    r.bend(s.model)
    todo = [(j, d) for j in range(s.num_joints) for d in (1, -1) if can_spin(angles, j, d)]
    rng = np.random.default_rng(seed)
    causes = []
    for i in rng.choice(len(todo), min(spins, len(todo)), replace=False):
        s.reset(angles, settle=0.5)
        cause = "ok" if s.joint_error() < s.p.max_drift else "start"
        for _ in range(4):
            if cause == "ok":
                m = s.move(*todo[i])
                cause = "ok" if m.done else m.cause
        causes.append(cause)
    return causes


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", required=True)
    ap.add_argument("--offset", type=float, nargs="+", default=[2.0])
    ap.add_argument("--gap", type=float, nargs="+", default=[0.08])
    ap.add_argument("--robots", type=int, default=6)
    ap.add_argument("--spins", type=int, default=8)
    ap.add_argument("--out")
    a = ap.parse_args()
    rows = []
    for o in a.offset:
        for g in a.gap:
            c = collections.Counter(x for k in range(a.robots) for x in trial(parse_notation(a.shape), o, g, k, a.spins))
            rows.append(dict(shape=a.shape, offset=o, gap=g, **c))
            print(f"{a.shape}  offset {o} deg  gap {g} mm: {c['ok']}/{sum(c.values())} spins work  {dict(c)}", flush=True)
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=0)
