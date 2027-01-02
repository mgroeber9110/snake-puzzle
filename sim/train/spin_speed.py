"""How fast is each base shape if one joint turns without stopping? (docs/real-tasks.md, section 4.18)

    python train/spin_speed.py --tables DIR --out speed.json SHAPE ...

Every spin of the table, from the first resting position: 24 quarter turns of --period s without a pause. Speed over the last 20.
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool

import numpy as np

from rubiksnake.gait_env import GaitEnv
from rubiksnake.notation import parse_notation

from spin_tables import load_table

ENV = {}


def one(job):
    shape, folder, period = job
    e = ENV.setdefault(period, GaitEnv(period=period, seconds=999, radius=9, timestep=0.002))
    out = []
    for sp in load_table(shape, folder).spins[0]:
        e.reset(seed=0, options=dict(angles=parse_notation(shape), direction=0.0))
        act = [1 + 2 * sp["joint"] + (sp["dir"] < 0)]
        pts, ok = [], True
        for k in range(24):
            _, _, broken, _, _ = e.step(act)
            pts.append(e.pos)
            if broken or e.jams:
                ok = False
                break
        if ok:
            out.append((round(float(np.hypot(*(pts[-1] - pts[3]))) / (20 * period), 4), sp["joint"], sp["dir"]))
    return dict(shape=shape, period=period, best=sorted(out, reverse=True)[:6])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("shapes", nargs="+")
    ap.add_argument("--tables", required=True)
    ap.add_argument("--period", type=float, default=0.4)
    ap.add_argument("--out")
    a = ap.parse_args()
    with Pool(4) as p:
        res = p.map(one, [(s, a.tables, a.period) for s in a.shapes], chunksize=1)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=0)
    for r in sorted(res, key=lambda r: -(r["best"] or [(0,)])[0][0])[:25]:
        print(f"{r['shape']:55s}", "  ".join(f"{100 * v:.1f} (joint {j} {d:+d})" for v, j, d in r["best"][:4]), flush=True)
