"""Examples for the spin network: random walls, what the planner would do (docs/real-tasks.md, section 4.13).

No physics: positions come from the spin table. An example map is a set of walls of which only a part is known to the
robot, like after a few looks with its own sensors; the planner and the network get the same partial map.
Every plan gives several examples, one per position along the way. With --driver the positions come from
runs of a trained network instead (it makes other mistakes than the planner), still labelled by the planner.

With --errors the network sees the position and heading wrong, by up to 1.5 times the "strong" errors of errors.py (the
size is drawn for every plan); the planner that gives the answer knows the true ones (section 4.16).

    python train/teach_data.py --shapes S1 S2 ... --plans 5000 --seed 0 --out /tmp/d0.npz [--errors] [--layouts gap] [--driver net.pt]
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np

from rubiksnake.errors import LEVELS
from rubiksnake.imitate import RAYS, SpinDriver, load_net, measurement, patches
from rubiksnake.spins import Clearance, plan

from spin_tables import load_table

ARENA = 1.3


def wall_cells(rects):
    """Echo cells (5 cm) along the outlines the robot could see."""
    out = []
    for x0, y0, x1, y1 in rects:
        x0, x1, y0, y1 = max(x0, -ARENA), min(x1, ARENA), max(y0, -ARENA), min(y1, ARENA)
        if x1 <= x0 or y1 <= y0:
            continue
        gx = np.arange(x0 + 0.01, x1, 0.05)
        gy = np.arange(y0 + 0.01, y1, 0.05)
        for y in (y0, y1):
            out += [(x, y) for x in gx]
        for x in (x0, x1):
            out += [(x, y) for y in gy]
    p = np.array(out).reshape(-1, 2)
    return (np.floor(p / 0.05) + 0.5) * 0.05


def layout(rng, kinds, gaps):
    """(rectangles, start, goal) turned to a random one of 4 directions."""
    kind = rng.choice(kinds)
    rects = []
    if kind == "open":
        start = rng.uniform(-0.9, 0.9, 2)
        goal = rng.uniform(-1.1, 1.1, 2)
    elif kind == "gap":
        wy, gx, w = rng.uniform(-0.3, 0.5), rng.uniform(-0.8, 0.8), rng.uniform(*gaps)
        rects = [(gx + w / 2, wy - 0.025, 9, wy + 0.025), (-9, wy - 0.025, gx - w / 2, wy + 0.025)]
        start = np.array([gx + rng.uniform(-0.7, 0.7), wy - rng.uniform(0.2, 0.7)])
        goal = np.array([gx + rng.uniform(-0.4, 0.4), wy + rng.uniform(0.2, 0.5)])
    else:
        raise ValueError(kind)
    k = rng.integers(4)
    R = np.round(np.array([[math.cos(k * math.pi / 2), -math.sin(k * math.pi / 2)], [math.sin(k * math.pi / 2), math.cos(k * math.pi / 2)]]))
    turned = []
    for x0, y0, x1, y1 in rects:
        a, b = R @ (x0, y0), R @ (x1, y1)
        turned.append((min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])))
    lim = ARENA - 0.2
    return turned, np.clip(R @ start, -lim, lim), np.clip(R @ goal, -lim, lim)


def known_map(rng, rects, start):
    """What the robot knows: everything, the true rectangles (a given map), or echo cells near it with holes."""
    c = Clearance(ARENA)
    if not rects:
        return c
    u = rng.uniform()
    if u < 0.35:
        for r in rects:
            c.add_rect(*r)
        return c
    p = wall_cells(rects)
    if u < 0.9:
        eye = start + rng.normal(0, 0.25, 2)
        p = p[np.hypot(*(p - eye).T) < rng.uniform(0.2, 1.3)]
        p = p[rng.uniform(size=len(p)) > rng.choice([0.0, 0.3, 0.6])]
        return c.add_points(p[:, 0], p[:, 1])
    return c


def teacher(table, pose, goal, clear):
    for margin in (0.01, -0.01, -0.04):
        seq, ok = plan(table, pose, goal, clear, margin=margin, max_nodes=800)
        if ok:
            break
    return seq, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", nargs="+", required=True)
    ap.add_argument("--plans", type=int, default=1000)
    ap.add_argument("--layouts", nargs="+", default=["gap", "gap", "gap", "open"])
    ap.add_argument("--gaps", type=float, nargs=2, default=(0.28, 0.5))
    ap.add_argument("--driver")
    ap.add_argument("--errors", action="store_true")
    ap.add_argument("--tables", help="folder with tables from spin_tables.py")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    rng = np.random.default_rng(a.seed)
    err, size = np.random.default_rng([79, a.seed]), 0.0        # own generator: the plans stay the same with and without errors
    worst = 1.5 * np.array([LEVELS["strong"].pose[i] for i in (0, 0, 1)])
    tables = [load_table(s, a.tables) for s in a.shapes]
    driver = None
    if a.driver:
        driver = SpinDriver(load_net(a.driver))
    rows = dict(shape=[], rest=[], rel=[], dist=[], maps=[], act=[], clear=[], reached=[])

    def add(i, pose, goal, clear, act, ok):
        table = tables[i]
        x, y, h, k = pose
        hg = math.atan2(goal[1] - y, goal[0] - x)
        c, s = math.cos(h), math.sin(h)
        rot = np.array([[c, s], [-s, c]])
        cl = np.full(2 * len(table.angles), 2, np.uint8)               # 2 = spin not in the table
        for sp in table.spins[k]:
            cl[2 * sp["joint"] + (1 - sp["dir"]) // 2] = clear.at(sp["swept"] @ rot + (x, y)).min() > 0.0
        if size:
            x, y, h = (x, y, h) + err.normal(0, 1, 3) * size * worst              # what the network sees
            hg = math.atan2(goal[1] - y, goal[0] - x)
        rows["shape"].append(i); rows["rest"].append(k); rows["rel"].append(h - hg); rows["dist"].append(math.dist((x, y), goal))
        rows["maps"].append(patches(clear, (x, y), hg)); rows["act"].append(2 * act[0] + (1 - act[1]) // 2)
        rows["clear"].append(cl); rows["reached"].append(ok)

    def step(table, pose, act):
        x, y, h, k = pose
        sp = next((q for q in table.spins[k] if (q["joint"], q["dir"]) == tuple(act)), None)
        if sp is None:
            return None, None
        path = sp["path"] @ np.array([[math.cos(h), math.sin(h)], [-math.sin(h), math.cos(h)]]) + (x, y)
        noise = rng.normal(0, [0.01, 0.01, 0.03])
        return (path[-1, 0] + noise[0], path[-1, 1] + noise[1], h + sp["turn"] + noise[2], sp["rest"]), path

    t, done = time.time(), 0
    while done < a.plans:
        i = int(rng.integers(len(tables)))
        table = tables[i]
        rects, start, goal = layout(rng, a.layouts, a.gaps)
        k, h = int(rng.integers(len(table.rests))), rng.uniform(-math.pi, math.pi)
        true = Clearance(ARENA)
        for r in rects:
            true.add_rect(*r)
        c, s = math.cos(h), math.sin(h)
        if true.at(table.foot[k] @ np.array([[c, s], [-s, c]]) + start).min() < -0.01:
            continue
        clear = known_map(rng, rects, start)
        pose = (start[0], start[1], h, k)
        done += 1
        size = err.uniform() if a.errors else 0.0
        if driver is None:
            for _ in range(12):                                         # plan again from a slightly wrong position each time
                if math.dist(pose[:2], goal) < 0.08:
                    break
                seq, ok = teacher(table, pose, goal, clear)
                if not seq:
                    break
                n = min(len(seq), int(rng.integers(1, 4)))
                for act in seq[:n]:
                    add(i, pose, goal, clear, act, ok)
                    pose, path = step(table, pose, act)
                    if pose is None or np.hypot(*(path - goal).T).min() < 0.08:
                        break
                if pose is None or np.hypot(*(path - goal).T).min() < 0.08:
                    break
        else:
            for _ in range(10):
                c, s = math.cos(pose[2]), math.sin(pose[2])
                chain = table.chain[pose[3]].copy()
                R = np.array([[c, -s], [s, c]])
                chain[:, :2], chain[:, 3:5] = chain[:, :2] @ R.T, chain[:, 3:5] @ R.T
                sc = driver.scores(table.angles, chain, pose[:2], goal, clear, meas=measurement(table)[pose[3]], heading=pose[2])
                seq, ok = teacher(table, pose, goal, clear)
                if not seq:
                    break
                add(i, pose, goal, clear, seq[0], ok)
                b = int(np.argmax(sc))
                pose, path = step(table, pose, (b // 2, 1 - 2 * (b % 2)))
                if pose is None or np.hypot(*(path - goal).T).min() < 0.08 or np.abs(pose[:2]).max() > ARENA - 0.1:
                    break
        if done % 200 == 0:
            print(f"{done} plans, {len(rows['act'])} examples, {time.time() - t:.0f} s", flush=True)
    n = max(len(t.rests) for t in tables)
    J = len(tables[0].angles)
    chain, effect = np.zeros((len(tables), n, J, 6), np.float32), np.zeros((len(tables), n, 2 * J, 5 + RAYS), np.float32)
    for i, tb in enumerate(tables):
        for k in range(len(tb.rests)):
            chain[i, k] = tb.chain[k]
        effect[i, :len(tb.rests)] = measurement(tb)
    np.savez(a.out, notations=np.array(a.shapes), angles=np.array([t.angles for t in tables]), chain=chain, effect=effect,
             **{k: np.array(v, dtype={"rel": np.float32, "dist": np.float32}.get(k)) for k, v in rows.items()})
    print("saved", len(rows["act"]), "examples;", f"goal reached in the plan: {np.mean(rows['reached']):.2f}")


if __name__ == "__main__":
    main()
