"""Which base shapes move well? (docs/real-tasks.md, section 4.10)

The fast gait of the learned C is one joint spun round and round, so this tries exactly that on many shapes: put the
robot down in the shape, spin one joint by quarter turns in one direction, measure where the centre of mass goes.
After every full turn the robot is back in the same shape. No learning.

  screen   ~1000 generated shapes plus the named ones: every joint, 2 full turns (1 if slow), one direction (the mirror
           image of a shape turned the other way moves alike, and both occur equally often among the generated ones)
  detail   the best shapes: every joint, both directions, 4 full turns, from up to 4 resting positions
  robust   the best again with other friction, mass and servo strength

    python train/shape_search.py screen --part 0/4 --out runs/shapes/screen_0.jsonl
    python train/shape_search.py detail --shapes "3L2-6R2-9L2" ... --out runs/shapes/detail_0.jsonl

One JSON line per shape (and resting position or physics setting); shapes already in --out are skipped.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import mujoco
import numpy as np

from rubiksnake.kinematics import is_valid, twist
from rubiksnake.mjcf import robot_physics
from rubiksnake.notation import parse_notation, to_notation
from rubiksnake.robot import PhysicalSnake
from rubiksnake.shapes import NAMED, compact_walk, flat_walk, gyration, near_shape

from gait_search import com

KNOWN = {"stick": "", "L": "7L2", "U": "5R2-8L2", "C": "3L2-6R2-9L2", **NAMED}
ROBUST = [{}, {"floor_friction": 0.3}, {"floor_friction": 1.0}, {"wedge_mass": 0.035}, {"wedge_mass": 0.07},
          {"torque_limit": 1.0}, {"torque_limit": 0.7}]


def periodic(rng, n=23):
    """A pattern of 2-8 joints repeated along the chain (rings, helices, zigzags)."""
    while True:
        p = rng.choice(4, size=int(rng.integers(2, 9)), p=[0.55, 0.15, 0.15, 0.15])
        a = np.resize(p, n).astype(np.int64)
        if a.any() and is_valid(a):
            return a


def candidates(count, seed=0):
    rng = np.random.default_rng(seed)
    out = [(k, parse_notation(v)) for k, v in KNOWN.items()]
    seen = {a.tobytes() for _, a in out}
    kinds = ["walk", "flat", "compact", "periodic"]
    i = 0
    while len(out) < count + len(KNOWN):
        kind = kinds[i % 4]
        i += 1
        a = {"walk": lambda: near_shape(rng, int(rng.integers(3, 30))),
             "flat": lambda: flat_walk(rng, int(rng.integers(1, 12))),
             "compact": lambda: compact_walk(rng, steps=int(rng.integers(25, 60))),
             "periodic": lambda: periodic(rng)}[kind]()
        if a.tobytes() not in seen:
            seen.add(a.tobytes())
            out.append((kind, a))
    return out


def snapshot(s):
    return s.data.qpos.copy(), s.angles.copy(), s.target.copy()


def restore(s, snap):
    mujoco.mj_resetData(s.model, s.data)
    s.data.qpos[:] = snap[0]
    s.angles, s.target = snap[1].copy(), snap[2].copy()
    s.data.ctrl[:] = s.target
    s._set_wedge_contacts(None)
    mujoco.mj_forward(s.model, s.data)
    s._run(0.05)


def can_spin(angles, joint, d):
    a = angles
    for _ in range(3):
        a = twist(a, joint, d)
        if not is_valid(a):
            return False
    return True


def spin(s, snap, joint, d, turns, go_on=0.0):
    """`turns` full turns, or only one if that one was slower than `go_on` cm/s. None if a move fails; else speed, straightness and direction of the way of the centre of mass."""
    restore(s, snap)
    t0, pts = s.time, [com(s)[:2]]
    for _ in range(turns):
        for _ in range(4):
            if not s.move(joint, d).done:
                return None
        pts.append(com(s)[:2])
        if 100 * np.linalg.norm(pts[-1] - pts[0]) / (s.time - t0) < go_on:
            break
    pts = np.array(pts)
    v = pts[-1] - pts[0]
    path = np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()
    return dict(joint=joint, dir=d, v=[round(float(100 * x / (s.time - t0)), 3) for x in v],
                speed=round(float(100 * np.linalg.norm(v) / (s.time - t0)), 3),
                straight=round(float(np.linalg.norm(v) / max(path, 1e-9)), 3))


def worst_heading(spins):
    """cm/s: speed toward the heading that this shape serves worst with a single spin (0 = cannot go there)."""
    v = np.array([g["v"] for g in spins]).reshape(-1, 2)
    if not len(v):
        return 0.0
    h = np.linspace(0, 2 * math.pi, 360, endpoint=False)
    return float(max(0.0, (v @ np.stack([np.cos(h), np.sin(h)])).max(0).min()))


def lie_down(s, angles, k):
    """Resting position number k: dropped after a turn about the x or y axis (0 = as is)."""
    s.reset(angles)
    if k:
        ax, ang = [((1, 0, 0), math.pi), ((1, 0, 0), math.pi / 2), ((0, 1, 0), math.pi / 2)][k - 1]
        q = np.zeros(4)
        mujoco.mju_axisAngle2Quat(q, np.array(ax, float), ang)
        q0 = s.data.qpos[3:7].copy()
        mujoco.mju_mulQuat(s.data.qpos[3:7], q, q0)
        s.data.qvel[:] = 0
        mujoco.mj_forward(s.model, s.data)
        s.data.qpos[2] -= s.data.xpos[s.wedge_body][:, 2].min() - 0.04
        mujoco.mj_forward(s.model, s.data)
        s._run(1.5)
    return s.joint_error() <= s.p.max_drift


def measure(s, angles, turns, dirs, rest=0, go_on=0.0):
    ok = lie_down(s, angles, rest)
    snap = snapshot(s)
    todo = [(j, d) for j in range(s.num_joints) for d in dirs if can_spin(angles, j, d)] if ok else []
    spins = [r for r in (spin(s, snap, j, d, turns, go_on) for j, d in todo) if r]
    spins.sort(key=lambda r: -r["speed"])
    return dict(stands=ok, tried=len(todo), ok=len(spins), best=spins[0]["speed"] if spins else 0.0,
                worst_heading=round(worst_heading(spins), 3), spins=spins)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["screen", "detail", "robust"])
    ap.add_argument("--count", type=int, default=1000)
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--shapes", nargs="*", default=[], help="notations or names (detail, robust)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    i, n = map(int, a.part.split("/"))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    have = {(r["shape"], r["rest"], json.dumps(r["physics"])) for r in map(json.loads, open(a.out))} if os.path.exists(a.out) else set()
    if a.mode == "screen":
        jobs = [(k, x, 0, {}) for k, x in candidates(a.count)]
    else:
        shapes = [(k if k in KNOWN else "", parse_notation(KNOWN.get(k, k))) for k in a.shapes]
        jobs = [(k, x, r, {}) for k, x in shapes for r in range(4)] if a.mode == "detail" else \
               [(k, x, 0, p) for k, x in shapes for p in ROBUST]
    turns, dirs = (2, (1,)) if a.mode == "screen" else (4, (1, -1))
    jobs = jobs[i::n]
    snakes = {}
    t = time.time()
    with open(a.out, "a") as f:
        for q, (kind, x, rest, phys) in enumerate(jobs):
            name = to_notation(x)
            key = json.dumps(phys)
            if (name, rest, key) in have:
                continue
            s = snakes.setdefault(key, PhysicalSnake(physics=robot_physics(**phys)) if key not in snakes else None)
            both = kind in KNOWN
            r = dict(shape=name, kind=kind, rest=rest, physics=phys, gyration=round(gyration(x), 3),
                     **measure(s, x, turns, (1, -1) if both else dirs, rest, 1.5 if a.mode == 'screen' else 0.0))
            f.write(json.dumps(r) + "\n")
            f.flush()
            if q % 20 == 0:
                print(f"{q + 1}/{len(jobs)}  {time.time() - t:.0f} s  {kind} {name}: {r['ok']}/{r['tried']} spins, best {r['best']:.1f} cm/s", flush=True)


if __name__ == "__main__":
    main()
