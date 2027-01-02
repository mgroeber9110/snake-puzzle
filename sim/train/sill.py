"""Which base shapes get over a sill, a 5 cm deep bar across the whole floor? (docs/real-tasks.md, section 4.17)

    python train/sill.py --tables DIR --height 0.04 0.08 --runs 6 --out sill.json SHAPE ...

No planner: the robot starts right in front of the sill and takes, with some chance, one of the spins that by the spin
table of the flat floor bring it furthest ahead; a blocked spin is not repeated from the same place.
"""

from __future__ import annotations

import argparse
import json
import math
from multiprocessing import Pool

import numpy as np

from rubiksnake.crawl_env import CrawlEnv
from rubiksnake.notation import parse_notation
from rubiksnake.spins import locate

from spin_tables import load_table


def nearest(rests, R):
    k, h = locate(rests, R)
    if k is None:
        k = int(np.argmax([R[2] @ R0[2] for R0 in rests]))
        D = R @ rests[k].T
        h = math.atan2(D[1, 0] - D[0, 1], D[0, 0] + D[1, 1])
    return k, h


def cross(job):
    shape, folder, height, seed, moves = job
    t, angles = load_table(shape, folder), parse_notation(shape)
    env = CrawlEnv(start=shape, arena=1.3, compact_cells=None, max_steps=10 ** 6,
                   obstacles=((0.0, 0.0, 1.3, 0.025, height),) if height else ())
    rng = np.random.default_rng([9, seed])
    env.reset(seed=seed, options={"goal": (0.0, 1.0)})
    s = env.snake
    import mujoco
    c = env.com()
    s.data.qpos[0] -= c[0]
    s.data.qpos[1] -= 0.09 + s.data.xpos[s.wedge_body][:, 1].max()           # foremost wedge 9 cm before the middle of the sill
    mujoco.mj_forward(s.model, s.data)
    s._run(0.3)
    banned, n = set(), 0
    while n < moves and env.com()[1] < 0.2:
        k, h = nearest(t.rests, s.data.xmat[s.wedge_body[0]].reshape(3, 3))
        x = env.com()[0]
        best = []
        for sp in t.spins[k]:
            dx, dy = sp["path"][-1] @ np.array([[math.cos(h), math.sin(h)], [-math.sin(h), math.cos(h)]])
            if (sp["joint"], sp["dir"]) not in banned and abs(x + dx) < 0.9:
                best.append((dy, sp["joint"], sp["dir"]))
        if not best:
            banned = set()
            n += 4
            continue
        v = np.array([b[0] for b in best])
        p = np.exp((v - v.max()) / 0.03)
        _, j, d = best[int(rng.choice(len(best), p=p / p.sum()))]
        done = 0
        while done < 4 and s.move(j, d).done:
            done += 1
        n += max(done, 1)
        if done < 4:
            banned.add((j, d))
            for _ in range(done):
                n += 1
                s.move(j, -d)
            if not np.array_equal(s.angles, angles) or s.joint_error() > s.p.max_drift:
                return dict(shape=shape, height=height, over=False, moves=n, lost=True)
        else:
            banned = set()
    return dict(shape=shape, height=height, over=bool(env.com()[1] >= 0.2), moves=n, lost=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shapes", nargs="+")
    ap.add_argument("--tables", required=True)
    ap.add_argument("--height", type=float, nargs="+", default=[0.04, 0.08])
    ap.add_argument("--runs", type=int, default=6)
    ap.add_argument("--moves", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out")
    a = ap.parse_args()
    jobs = [(s, a.tables, h, e, a.moves) for s in a.shapes for h in a.height for e in range(a.runs)]
    with Pool(a.workers) as p:
        res = p.map(cross, jobs, chunksize=2)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=0)
    for s in a.shapes:
        line = []
        for h in a.height:
            r = [x for x in res if x["shape"] == s and x["height"] == h]
            ok = [x for x in r if x["over"]]
            line.append(f"{100 * h:.0f} cm {len(ok)}/{len(r)} ({np.mean([x['moves'] for x in ok]) if ok else float('nan'):.0f})")
        print(f"{s:50s} " + "  ".join(line), flush=True)


if __name__ == "__main__":
    main()
