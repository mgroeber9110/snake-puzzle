"""Two joints turning without stopping at the same time: faster than one? (docs/real-tasks.md, section 4.18)

    python train/pair_speed.py --out pairs.json SHAPE ...

Every pair of joints and directions, started together: 20 quarter turns of --period s, speed over the last 16.
"""

from __future__ import annotations

import argparse
import itertools
import json
from multiprocessing import Pool

import numpy as np

from rubiksnake.gait_env import GaitEnv
from rubiksnake.kinematics import is_valid, twist
from rubiksnake.notation import parse_notation

ENV = {}


def valid(angles, acts):
    a = np.asarray(angles)
    for _ in range(4):
        for j, d in acts:
            a = twist(a, j, d)
        if not is_valid(a):
            return False
    return True


def speed(job):
    shape, acts, period = job
    e = ENV.setdefault(period, GaitEnv(period=period, seconds=999, radius=9, timestep=0.002, picks=2))
    e.reset(seed=0, options=dict(angles=parse_notation(shape), direction=0.0))
    act = [1 + 2 * j + (d < 0) for j, d in acts] + [0] * (2 - len(acts))
    for k in range(20):
        _, _, broken, _, _ = e.step(act)
        if k == 3:
            p0 = e.pos
        if broken or e.jams or (e.last != 0).sum() != len(acts):
            return None
    return float(np.hypot(*(e.pos - p0))) / (16 * period)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("shapes", nargs="+")
    ap.add_argument("--period", type=float, default=0.4)
    ap.add_argument("--out")
    a = ap.parse_args()
    out = []
    with Pool(4) as p:
        for s in a.shapes:
            ang = parse_notation(s)
            one = [(j, d) for j in range(23) for d in (1, -1)]
            jobs = [(s, c, a.period) for c in [(x,) for x in one] + [c for c in itertools.combinations(one, 2) if c[0][0] != c[1][0]] if valid(ang, c)]
            v = p.map(speed, jobs, chunksize=8)
            r = sorted(((round(x, 4), c) for x, (_, c, _) in zip(v, jobs) if x is not None), key=lambda x: -x[0])
            out.append(dict(shape=s, tried=len(jobs), worked=len(r), best=r[:10]))
            single, pair = [x for x in r if len(x[1]) == 1], [x for x in r if len(x[1]) == 2]
            print(f"{s:45s} {len(r)}/{len(jobs)} work  one joint {100 * single[0][0]:.1f} cm/s {single[0][1]}   two joints " +
                  "  ".join(f"{100 * x:.1f} {c}" for x, c in pair[:3]), flush=True)
    if a.out:
        json.dump(out, open(a.out, "w"), indent=0)
