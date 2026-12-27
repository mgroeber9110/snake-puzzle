"""Macro moves for crawling: move cycles that start and end at the stick (docs/real-tasks.md, section 5).

A macro repeats a cycle of quarter turns until every joint is back where it was (a cycle that turns each joint once
by +-1 runs 4 times). Its effect is measured in the stick frame: origin at the centre of mass on the floor,
x from wedge 0 toward the last wedge, y to the left. Each macro is measured from the stick as placed by
reset() and again after random other macros, to see whether its effect repeats.

A base shape other than the stick (--base, e.g. 3L2-6R2-9L2) works the same way: its macros start and end in
that shape, and its frame is described in stick_frame().

    python train/gait_macros.py [--base NOTATION] [--pairs 120] [--repeats 3] [--out runs/gaits/macros.json]
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np

from rubiksnake.mjcf import robot_physics
from rubiksnake.notation import parse_notation
from rubiksnake.robot import PhysicalSnake

from gait_search import com


def stick_frame(s: PhysicalSnake):
    """(x, y, heading) of the robot on the floor, in its current base shape.

    Stick: heading from wedge 0 toward the last wedge. Any other shape: heading from the centre of mass toward
    the first four wedges (the stick's axis is not defined there, and the two ends of a folded shape can lie
    side by side).
    """
    c = com(s)
    if s.angles.any():
        ax = s.data.xipos[s.wedge_body[:4]].mean(0) - c
    else:
        ax = s.data.xipos[s.wedge_body[-1]] - s.data.xipos[s.wedge_body[0]]
    return float(c[0]), float(c[1]), math.atan2(ax[1], ax[0])


_UP: dict = {}


def side(s: PhysicalSnake) -> int:
    """Which face of the base shape is down: +1 as placed by reset(), -1 turned over.

    A macro often turns a flat shape over; seen from above it is then mirrored, and the same macro moves it
    differently. The reference is the vertical in wedge 0's frame after reset() in the same shape.
    """
    key = tuple(int(x) for x in s.angles)
    if key not in _UP:
        ref = PhysicalSnake(s.num_wedges, s.p)
        ref.reset(s.angles)
        _UP[key] = ref.data.xmat[ref.wedge_body[0]].reshape(3, 3)[2].copy()
    up = s.data.xmat[s.wedge_body[0]].reshape(3, 3)[2]
    return 1 if float(up @ _UP[key]) >= 0 else -1


def macro_moves(cycle):
    return [tuple(m) for m in cycle] * 4


def apply_macro(s: PhysicalSnake, cycle):
    """Run the macro; returns (ok, dx, dy, dheading, (side before, side after)) in the robot's frame at the start."""
    base = s.angles.copy()
    s0 = side(s)
    x0, y0, h0 = stick_frame(s)
    for j, d in macro_moves(cycle):
        if not s.move(j, d).done:
            return False, 0.0, 0.0, 0.0, (s0, s0)
    if not np.array_equal(s.angles, base) or s.joint_error() > s.p.max_drift:
        return False, 0.0, 0.0, 0.0, (s0, s0)
    x1, y1, h1 = stick_frame(s)
    c, sn = math.cos(-h0), math.sin(-h0)
    dx, dy = x1 - x0, y1 - y0
    dh = (h1 - h0 + math.pi) % (2 * math.pi) - math.pi
    return True, c * dx - sn * dy, sn * dx + c * dy, dh, (s0, side(s))


def candidates(n_joints: int, pairs: int, rng):
    out = [[(j, d)] for j in range(n_joints) for d in (1, -1)]
    seen = set()
    while len(seen) < pairs:
        a, b = sorted(rng.choice(n_joints, 2, replace=False).tolist())
        da, db = (int(x) for x in rng.choice([-1, 1], 2))
        if (a, da, b, db) not in seen:
            seen.add((a, da, b, db))
            out.append([(a, da), (b, db)])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=120)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base", default="", help="base shape in Wolter notation (default: the stick)")
    ap.add_argument("--out", default=None, help="default runs/gaits/macros.json, or macros_<base>.json")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    s = PhysicalSnake(physics=robot_physics())
    base = parse_notation(a.base) if a.base else np.zeros(s.num_joints, dtype=np.int64)
    out = a.out or ("runs/gaits/macros_" + a.base + ".json" if a.base else "runs/gaits/macros.json")
    cands = candidates(s.num_joints, a.pairs, rng)
    lib = []
    for cyc in cands:
        s.reset(base)
        ok, dx, dy, dh, sd = apply_macro(s, cyc)
        if ok:
            lib.append(dict(cycle=[list(m) for m in cyc], moves=4 * len(cyc), fresh=[dx, dy, dh, *sd], runs=[]))
    print(f"macros that return to the base shape: {len(lib)} of {len(cands)}", flush=True)
    # repeatability: after 1-2 random library macros
    for m in lib:
        for _ in range(a.repeats):
            s.reset(base)
            for k in rng.choice(len(lib), int(rng.integers(1, 3))):
                apply_macro(s, [tuple(x) for x in lib[k]["cycle"]])
            if not np.array_equal(s.angles, base):
                continue
            ok, dx, dy, dh, sd = apply_macro(s, [tuple(x) for x in m["cycle"]])
            if ok:
                m["runs"].append([dx, dy, dh, *sd])
    for m in lib:
        r = np.array([m["fresh"]] + m["runs"])
        m["mean"] = r[:, :3].mean(0).tolist()
        m["spread_m"] = float(np.linalg.norm(r[:, :2] - r[:, :2].mean(0), axis=1).max())
        m["spread_rad"] = float(np.abs(r[:, 2] - r[:, 2].mean()).max())
        m["n"] = len(r)
        m["sides"] = {}
        for sd in (1, -1):
            q = r[r[:, 3] == sd]
            if len(q):
                m["sides"][str(sd)] = dict(
                    mean=q[:, :3].mean(0).tolist(), n=len(q), flip=float((q[:, 4] != sd).mean()),
                    spread_m=float(np.linalg.norm(q[:, :2] - q[:, :2].mean(0), axis=1).max()),
                    spread_rad=float(np.abs(q[:, 2] - q[:, 2].mean()).max()))
    lib.sort(key=lambda m: -math.hypot(*m["mean"][:2]) / m["moves"])
    for m in lib[:12]:
        dx, dy, dh = m["mean"]
        print(f"{str(m['cycle']):22} moves {m['moves']:2}  dx {100 * dx:6.1f} dy {100 * dy:6.1f} cm  turn {math.degrees(dh):6.1f} deg"
              f"  spread {100 * m['spread_m']:.1f} cm / {math.degrees(m['spread_rad']):.0f} deg  n {m['n']}")
    sp = np.array([m["spread_m"] for m in lib if m["n"] > 1])
    print(f"spread over repeats: median {100 * np.median(sp):.1f} cm, 90th pct {100 * np.percentile(sp, 90):.1f} cm")
    ss = np.array([v["spread_m"] for m in lib for v in m["sides"].values() if v["n"] > 1])
    if len(ss):
        print(f"spread per side (face down): median {100 * np.median(ss):.1f} cm, 90th pct {100 * np.percentile(ss, 90):.1f} cm, "
              f"macros that turn the shape over: {np.mean([v['flip'] for m in lib for v in m['sides'].values()]):.0%}")
    with open(out, "w") as f:
        json.dump(dict(base=a.base, angles=base.tolist(), macros=lib) if a.base else lib, f, indent=1)


if __name__ == "__main__":
    main()
