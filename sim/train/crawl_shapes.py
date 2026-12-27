"""Crawling in base shapes other than the stick, and switching between them (docs/real-tasks.md, section 4.4).

Base shapes (flat, a few half turns from the stick): L = 7L2, U = 5R2-8L2, C = 3L2-6R2-9L2. Each has its own
macro library from gait_macros.py --base. The robot always starts as the stick in the middle of the arena;
a task is a list of stages (base shape, target point, tolerance). Between stages the robot folds into the next
base shape where it stands, one quarter turn at a time.

Scenarios (--scenario):
  open-<base>  crawl 50 cm in one base shape, after folding into it at the start
  corner       goal 15 cm from both walls of a corner: stick to 60 cm from the corner, fold into --corner-base
               (default U), crawl in. Closest possible centre of mass: stick 25 cm, L 18, U 10, C 9 cm
  corner-stick the same goal with the stick only (for comparison)
  gap          a wall across the arena (--arena 1.3: 0.6 m from the far wall) with a gap of --gap m; goal behind
               it: stick to the gap, fold into C, crawl through, unfold to the stick, crawl to the goal
  gap-stick    the same with the stick only (for comparison)

    python train/crawl_shapes.py --scenario gap [--gap 0.35] [--episodes 20] [--record ../src/replays/robot-crawl-gap.json]
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np

from rubiksnake.kinematics import is_valid, twist
from rubiksnake.mjcf import robot_physics
from rubiksnake.notation import parse_notation, to_notation
from rubiksnake.robot import PhysicalSnake

from crawl_steer import Steering, run_macro, touching, rect_dist
from gait_macros import side, stick_frame

BASES = {"stick": "", "L": "7L2", "U": "5R2-8L2", "C": "3L2-6R2-9L2"}


def load_lib(name, max_spread):
    if name == "stick":
        raw = json.load(open("runs/gaits/macros.json"))
    else:
        raw = json.load(open(f"runs/gaits/macros_{BASES[name]}.json"))["macros"]
    if name == "stick":
        return [m for m in raw if m["spread_m"] <= max_spread and m["n"] > 1]
    return raw   # filtered per face down in Steering


def footprint(s: PhysicalSnake, angles):
    """Wedge centres (n, 2) in the robot frame of stick_frame(), measured on the floor."""
    s.reset(angles)
    x, y, h = stick_frame(s)
    p = s.data.xipos[s.wedge_body][:, :2] - (x, y)
    c, sn = math.cos(-h), math.sin(-h)
    return np.stack([c * p[:, 0] - sn * p[:, 1], sn * p[:, 0] + c * p[:, 1]], axis=1)


def transform(s: PhysicalSnake, target) -> tuple[bool, int]:
    """Fold from the current shape into `target`, joint by joint (shortest way round), checking each step."""
    target = np.asarray(target, dtype=np.int64)
    moves = 0
    for _ in range(4 * s.num_joints):
        diff = (target - s.angles) % 4
        if not diff.any():
            return True, moves
        for j in np.nonzero(diff)[0]:
            d = 1 if diff[j] <= 2 else -1
            if is_valid(twist(s.angles, int(j), d)):
                r = s.move(int(j), d)
                moves += 1
                if s.frames is not None:
                    s.record({"move": [int(j), d], "done": r.done, "cause": r.cause})
                if r.done:
                    break
        else:
            return False, moves
    return False, moves


def run_stage(s, ctrl, target, tol, max_macros, stats, adapt=False):
    """Crawl to `target`. A macro that fails is not used again in this stage with the same face down: the
    library was measured from a few placements, and some macros fail once the shape has moved. With `adapt`, what
    a macro really did is blended into its estimate (for this face down), so systematic errors fade."""
    pose = stick_frame(s)
    failed: dict = {1: set(), -1: set()}
    for _ in range(max_macros):
        if math.hypot(pose[0] - target[0], pose[1] - target[1]) < tol:
            return True
        sd = side(s)
        i = ctrl.choose(pose, target, failed[sd], sd)
        ok, n, cause = run_macro(s, ctrl.lib[i]["cycle"])
        if ok and adapt:
            x1, y1, h1 = stick_frame(s)
            c, sn = math.cos(-pose[2]), math.sin(-pose[2])
            dx, dy = x1 - pose[0], y1 - pose[1]
            ctrl.observe(i, sd, (c * dx - sn * dy, sn * dx + c * dy, (h1 - pose[2] + math.pi) % (2 * math.pi) - math.pi), side(s))
        stats["moves"] += n if ok else 2 * n + 1
        stats["macros"] += 1
        if not ok:
            stats["failed"] += 1
            failed[sd].add(i)
        stats["touching"] += touching(s)
        if s.joint_error() > s.p.max_drift:
            stats["rescues"] += 1
            return False
        pose = stick_frame(s)
    return math.hypot(pose[0] - target[0], pose[1] - target[1]) < tol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="gap")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--arena", type=float, default=1.0)
    ap.add_argument("--corner-base", default="U", choices=["L", "U", "C"])
    ap.add_argument("--gap-base", default="C", choices=["L", "U", "C"])
    ap.add_argument("--gap", type=float, default=0.35, help="width of the gap in the wall, m")
    ap.add_argument("--tol", type=float, default=0.1)
    ap.add_argument("--clearance", type=float, default=0.03)
    ap.add_argument("--max-spread", type=float, default=0.08, help="per face down, base shapes")
    ap.add_argument("--max-macros", type=int, default=30, help="per stage")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--adapt", action="store_true", help="blend what each macro really did into its estimate")
    ap.add_argument("--record", default=None)
    ap.add_argument("--record-episode", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    A = a.arena
    boxes = []
    if a.scenario.startswith("gap"):
        # wall across the arena at y = A - 0.6, 5 cm thick, 15 cm high, a gap of a.gap at x = gx (chosen per episode)
        wall_y, t = A - 0.6, 0.025
    probe = PhysicalSnake(physics=robot_physics(arena=A))
    libs = {}
    feet = {}
    for name in BASES:
        libs[name] = load_lib(name, 0.08)
        feet[name] = None if name == "stick" else footprint(probe, parse_notation(BASES[name]) if BASES[name] else np.zeros(23, int))
    print("libraries:", {k: len(v) for k, v in libs.items()}, flush=True)
    res = []
    for e in range(a.episodes):
        probe.reset([0] * 23)
        x0, y0, _ = stick_frame(probe)
        if a.scenario.startswith("open-"):
            base = a.scenario[5:]
            ang = rng.uniform(0, 2 * math.pi)
            stages = [(base, (x0 + 0.5 * math.cos(ang), y0 + 0.5 * math.sin(ang)), a.tol)]
            goal = stages[-1][1]
        elif a.scenario in ("corner", "corner-stick"):
            sx, sy = (float(v) for v in rng.choice([-1, 1], 2))
            goal = (sx * (A - 0.15), sy * (A - 0.15))
            if a.scenario == "corner":
                stages = [("stick", (sx * (A - 0.6), sy * (A - 0.6)), 0.15), (a.corner_base, goal, a.tol)]
            else:
                stages = [("stick", goal, a.tol)]
        elif a.scenario in ("gap", "gap-stick"):
            gx = float(rng.uniform(-0.4, 0.4))
            boxes = [(-A, wall_y - t, gx - a.gap / 2, wall_y + t), (gx + a.gap / 2, wall_y - t, A, wall_y + t)]
            goal = (float(rng.uniform(-0.5, 0.5)), A - 0.3)   # 30 cm behind the wall
            gb = a.gap_base
            stages = [("stick", (gx, wall_y - 0.5), 0.12), (gb, (gx, wall_y - 0.2), 0.08),
                      (gb, (gx, wall_y + 0.25), 0.1), ("stick", goal, a.tol)]
            if a.scenario == "gap-stick":
                stages = [("stick", (gx, wall_y - 0.4), 0.12), ("stick", (gx, wall_y + 0.25), 0.1), ("stick", goal, a.tol)]
        else:
            raise SystemExit(f"unknown scenario {a.scenario}")
        obst = tuple(((r[0] + r[2]) / 2, (r[1] + r[3]) / 2, (r[2] - r[0]) / 2, (r[3] - r[1]) / 2, 0.15) for r in boxes)
        s = PhysicalSnake(physics=robot_physics(arena=A, obstacles=obst))
        rec = a.record and e == a.record_episode
        if rec:
            s.frames = []
            s.frame_every = max(1, int(round(1 / (15 * s.p.timestep))))
        s.reset([0] * 23)
        t0 = s.time
        stats = dict(moves=0, macros=0, failed=0, rescues=0, touching=0, fold_moves=0, fold_failed=0)
        ok = True
        reached_stage = 0
        for base, target, tol in stages:
            angles = parse_notation(BASES[base]) if BASES[base] else np.zeros(23, np.int64)
            if not np.array_equal(s.angles, angles):
                done, n = transform(s, angles)
                stats["fold_moves"] += n
                if not done:
                    stats["fold_failed"] += 1
                    ok = False
                    break
            ctrl = Steering(libs[base], A, boxes, a.clearance, footprint=feet[base],
                            max_spread=None if base == "stick" else a.max_spread)
            if not run_stage(s, ctrl, target, tol, a.max_macros, stats, adapt=a.adapt):
                ok = False
                break
            reached_stage += 1
        pose = stick_frame(s)
        dist = math.hypot(pose[0] - goal[0], pose[1] - goal[1])
        r = dict(goal=list(goal), reached=ok, stages=len(stages), stages_done=reached_stage, end_dist=dist,
                 end_shape=to_notation(s.angles), sim_s=s.time - t0, boxes=boxes, **stats)
        res.append(r)
        if rec:
            t00 = s.frames[0][0]
            for f in s.frames:
                f[0] = round(f[0] - t00, 4)
            ev = [f[4] for f in s.frames if len(f) > 4 and "move" in f[4]]
            replay = dict(num_wedges=24, start=[0] * 23, tried=[[*x["move"], x["done"]] for x in ev],
                          moves=[x["move"] for x in ev if x["done"]], frames=s.frames,
                          physics=dict(cell=s.p.length_unit, torque_limit=s.p.torque_limit, floor_friction=s.p.floor_friction),
                          goal=[round(x, 4) for x in goal], goal_tolerance=a.tol, arena=A, obstacles=[list(o) for o in obst],
                          meta=dict(policy="scripted steering, several base shapes", task="crawl_to_point",
                                    target_name={"gap": f"Through a {100 * a.gap:.0f} cm gap ({a.gap_base} shape)", "gap-stick": f"Through a {100 * a.gap:.0f} cm gap (stick)", "corner": f"Into a corner ({a.corner_base} shape)"}.get(a.scenario, a.scenario),
                                    success=bool(ok)))
            json.dump(replay, open(a.record, "w"), separators=(",", ":"))
            s.frames = None
        print(f"ep {e:2} reached {ok!s:5} stages {reached_stage}/{len(stages)} end {100 * dist:5.1f} cm  macros {stats['macros']:2} "
              f"moves {stats['moves']:3} + fold {stats['fold_moves']:2}  failed {stats['failed']}  touching {stats['touching']}  "
              f"{r['sim_s']:.0f} s  shape {r['end_shape'] or 'stick'}", flush=True)
    okr = [r for r in res if r["reached"]]
    print(f"reached {len(okr)}/{len(res)}; mean time {np.mean([r['sim_s'] for r in okr]) if okr else 0:.0f} s, "
          f"failed macros {sum(r['failed'] for r in res)}, failed folds {sum(r['fold_failed'] for r in res)}")
    json.dump(res, open(a.out or f"runs/gaits/shapes_{a.scenario}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
