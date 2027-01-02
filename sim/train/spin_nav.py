"""Base shapes at walls and gaps, steered by planned spins (docs/real-tasks.md, section 4.12). No learning.

    python train/spin_nav.py --shape "3L1-6L3-7R1-11L1-12L1" --task gap [--gap 0.3] [--gap-side 0 0.3] [--sensed]

Tasks: gap     the seeded walls of gap_eval.py (wall 45 cm beyond the robot, goal 30 cm behind it)
       corner  2 x 2 m arena, goal --corner m from both walls of a random corner
       box     2 x 2 m arena, a 0.3 m box halfway to a goal 0.8 m away
       double  two walls 0.55 m apart, each with a gap of --gap m, the second gap 0.3-0.6 m to the side of the first
--errors: the robot differs from the ideal one of the table and the map (rubiksnake/errors.py, section 4.15).
With --net a trained network picks the spins (train/teach_net.py, section 4.13) instead of the search.
The robot plans a whole sequence of spins (rubiksnake/spins.py), does the first one and plans again. A spin that gets
blocked is turned back and not tried again from there. --sensed: the walls come from the robot's own distance sensors
(echo_map.py) instead of the true map; the walls of the arena are always known. Goal tolerance 10 cm.
"""

from __future__ import annotations

import argparse
import json
import math
import time

import mujoco
import numpy as np

from rubiksnake.crawl_env import CrawlEnv
from rubiksnake.errors import LEVELS, Robot, learn, rotate
from rubiksnake.kinematics import is_valid, twist
from rubiksnake.notation import parse_notation, to_notation
from rubiksnake.shapes import NAMED
from rubiksnake.spins import Clearance, SpinTable, chain_geometry, locate, plan

from spin_tables import load_table

KNOWN = {"stick": "", "L": "7L2", "U": "5R2-8L2", "C": "3L2-6R2-9L2", **NAMED}
ARENA = {"gap": 1.3, "corner": 1.0, "box": 1.0, "double": 1.3}
TURN = {"gap": 0, "corner": 1, "box": 2, "double": 3}


def setup(a, angles, e):
    """(environment after reset, goal, rectangles of the obstacles)"""
    rects, seed = [], 100_000 + e
    kw = dict(start=to_notation(angles), compact_cells=None, max_steps=10_000, sense="all" if a.sensed else None,
              nav="map" if a.sensed else "given", arena=ARENA[a.task], robot=a.robot)
    if a.task == "gap":
        env = CrawlEnv(gap=(a.gap, a.gap), gap_distance=(0.45, 0.45), gap_side=tuple(a.gap_side), **kw)
        env.reset(seed=seed)
        gx, wy, w = env.wall
        rects = [(gx + w / 2, wy - 0.025, 9.0, wy + 0.025), (-9.0, wy - 0.025, gx - w / 2, wy + 0.025)]
        return env, env.waypoints[-1], rects
    rng = np.random.default_rng(seed + 1000 * TURN[a.task])
    if a.task == "corner":
        sx, sy = rng.choice([-1, 1], 2)
        goal = (float(sx * (1.0 - a.corner)), float(sy * (1.0 - a.corner)))
        env = CrawlEnv(**kw)
    elif a.task == "double":
        y1, y2 = -0.35, 0.2
        x1 = float(rng.uniform(-0.4, 0.4))
        x2 = x1 + float(rng.choice([-1, 1]) * rng.uniform(0.3, 0.6))
        goal = (float(np.clip(x2 + rng.uniform(-0.3, 0.3), -1, 1)), 0.65)
        lim = ARENA[a.task]
        for x, y in ((x1, y1), (x2, y2)):
            rects += [(-lim, y - 0.025, x - a.gap / 2, y + 0.025), (x + a.gap / 2, y - 0.025, lim, y + 0.025)]
        env = CrawlEnv(obstacles=tuple(((x0 + x1_) / 2, (y0 + y1_) / 2, (x1_ - x0) / 2, (y1_ - y0) / 2, 0.3)
                                       for x0, y0, x1_, y1_ in rects), **kw)
        env.reset(seed=seed, options={"goal": goal})
        q = env.snake.data.qpos                                    # start 45 cm in front of the first wall
        c = env.com()
        q[0] += x1 + rng.uniform(-0.3, 0.3) - c[0]
        q[1] += y1 - 0.45 - c[1]
        mujoco.mj_forward(env.snake.model, env.snake.data)
        env.snake._run(0.3)
        if a.sensed:
            env.echoes.clear()
            for _ in range(3):
                env._listen()
        return env, goal, rects
    else:
        h = rng.uniform(0, 2 * math.pi)
        mid, goal = 0.45 * np.array([math.cos(h), math.sin(h)]), (0.8 * math.cos(h), 0.8 * math.sin(h))
        env = CrawlEnv(obstacles=((float(mid[0]), float(mid[1]), 0.15, 0.15, 0.3),), **kw)
        rects = [(mid[0] - 0.15, mid[1] - 0.15, mid[0] + 0.15, mid[1] + 0.15)]
    env.reset(seed=seed, options={"goal": goal})
    return env, goal, rects


def clearance(a, env, rects, base):
    if not a.sensed:
        return base
    w = env.echoes.walls()
    return Clearance(ARENA[a.task]).add_points(env.echoes.cx[w], env.echoes.cy[w])


def run(a, table, angles, e, frames=False):
    a.robot = Robot(LEVELS[a.errors], e)
    if a.clearance is not None:
        a.robot.physics["shrink"] = a.clearance / 40
    table = a.robot.measured(table)
    meas = a.measurement(table) if a.driver is not None else None
    env, goal, rects = setup(a, angles, e)
    s = env.snake
    base = Clearance(ARENA[a.task])
    for r in rects:
        base.add_rect(*r)
    if frames:
        s.frames, s.frame_every = [], max(1, int(round(1 / (15 * s.p.timestep))))
        s.record({"reset": [int(x) for x in s.angles]})
    c0, t0, moves = env.com()[:2].copy(), s.time, []
    failed = touch = unplanned = 0
    banned, lost, think = set(), False, 0.0
    k, h = locate(table.rests, s.data.xmat[s.wedge_body[0]].reshape(3, 3))
    c, sn = math.cos(h), math.sin(h)
    start_gap = float(base.at(table.foot[k or 0] @ np.array([[c, sn], [-sn, c]]) + c0).min())

    def turn(j, d):
        nonlocal touch
        ok = s.move(j, d).done
        moves.append([j, d, bool(ok)])
        if s.frames is not None:
            s.record({"move": [j, d], "done": bool(ok), "cause": "ok" if ok else "blocked"})
        touch += any(s.model.geom(g).name.startswith("box") for c in s.data.contact[: s.data.ncon] for g in (c.geom1, c.geom2))
        return ok

    def recover(j):
        """Stuck in the middle of a spin of joint j: wind it back either way round; if it is jammed, first move another joint
        by a quarter turn to make room, and put that one back afterwards."""
        nonlocal recovered

        def home(i):
            for d in (1, -1):
                while s.angles[i] != angles[i] and turn(i, d):
                    pass

        fine = lambda: np.array_equal(s.angles, angles) and s.joint_error() <= s.p.max_drift
        for _ in range(8):
            home(j)
            if fine():
                recovered += 1
                return True
            i, d = int(a.rng.integers(len(angles))), int(a.rng.choice([-1, 1]))
            if i != j and is_valid(twist(s.angles, i, d)):
                turn(i, d)
                home(j)
                home(i)
        return fine()

    recovered = 0
    there = lambda: math.dist(env.com()[:2], goal) < 0.1
    last, count = None, {}
    while len(moves) < a.max_moves and not there() and not lost:
        t = time.time()
        k, h = locate(table.rests, s.data.xmat[s.wedge_body[0]].reshape(3, 3))
        if k is None:                       # an unknown side: take the closest known one
            up = [s.data.xmat[s.wedge_body[0]].reshape(3, 3)[2] @ R[2] for R in table.rests]
            k = int(np.argmax(up))
            D = s.data.xmat[s.wedge_body[0]].reshape(3, 3) @ table.rests[k].T
            h = math.atan2(D[1, 0] - D[0, 1], D[0, 0] + D[1, 1])
        dx, dy, dh = a.robot.look()                     # what the robot believes
        c = env.com() + (dx, dy, 0)
        h += dh
        if a.learn and last and learn(table, *last, (c[0], c[1], h), count) and a.driver is not None:
            meas = a.measurement(table)
        clear = clearance(a, env, rects, base)
        if a.driver is not None:
            sc = a.driver.scores(s.angles, np.concatenate([rotate(x, dh) for x in np.split(chain_geometry(s), 2, 1)], 1), c[:2], goal, clear, banned,
                                 meas[k], h)
            if a.temperature > 0:
                p = np.exp((sc - sc.max()) / a.temperature)
                b = int(a.rng.choice(len(p), p=p / p.sum()))
            else:
                b = int(np.argmax(sc))
            seq, ok = [(b // 2, 1 - 2 * (b % 2))], True
        for margin in () if a.driver is not None else (0.01, -0.01, -0.04):          # tight or touching: allow slight contact
            seq, ok = plan(table, (c[0], c[1], h, k), goal, clear, margin=margin, banned=banned)
            if ok:
                break
        unplanned += not ok
        think += time.time() - t
        if not seq:
            break
        j, d = seq[0]
        done, last = 0, None
        while done < 4 and turn(j, d):
            done += 1
            if there():
                break
        if s.joint_error() > s.p.max_drift:
            lost = not (a.recover and recover(j))
            failed += 1
            banned.add((j, d))
        elif done < 4 and not there():
            failed += 1
            banned.add((j, d))
            for _ in range(done):
                turn(j, -d)
            lost = not np.array_equal(s.angles, angles) and not (a.recover and recover(j))
        elif done == 4:
            banned = set()
            last = k, j, d, (c[0], c[1], h)
    r = dict(episode=e, reached=bool(there() and not lost), moves=len(moves), sim_s=round(s.time - t0, 1), failed_spins=failed,
             touching=touch, no_full_plan=unplanned, lost=bool(lost), recovered=recovered, end_dist=round(math.dist(env.com()[:2], goal), 3),
             start_dist=round(math.dist(c0, goal), 3), start_gap=round(start_gap, 3), think_s=round(think, 1),
             passed=bool(env.com()[1] > env.wall[1]) if env.wall else None)
    if frames:
        fr, t00 = s.frames, s.frames[0][0]
        for f in fr:
            f[0] = round(f[0] - t00, 4)
        boxes = [[max(-ARENA[a.task] - 1.1, x0) / 2 + min(ARENA[a.task] + 1.1, x1) / 2, (y0 + y1) / 2,
                  (min(ARENA[a.task] + 1.1, x1) - max(-ARENA[a.task] - 1.1, x0)) / 2, (y1 - y0) / 2, 0.3] for x0, y0, x1, y1 in rects]
        name = {"gap": f"Through a {100 * a.gap:.0f} cm gap", "corner": "Into a corner", "box": "Around a box", "double": f"Two walls with {100 * a.gap:.0f} cm gaps"}[a.task]
        json.dump(dict(num_wedges=24, start=[int(x) for x in angles], tried=moves, moves=[m[:2] for m in moves if m[2]], frames=fr,
                       physics=dict(cell=s.p.length_unit, torque_limit=s.p.torque_limit), goal=[round(float(x), 4) for x in goal],
                       goal_tolerance=0.1, arena=ARENA[a.task], obstacles=[[round(float(v), 4) for v in b] for b in boxes],
                       meta=dict(policy=("network taught by the planner" if a.net else "planned spins") + (", own sensor map" if a.sensed else ""), task="crawl_to_point",
                                 success=r["reached"], target_name=f"{name} as {to_notation(angles)}")),
                  open(a.record, "w"), separators=(",", ":"))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", required=True)
    ap.add_argument("--task", choices=["gap", "corner", "box", "double"], default="gap")
    ap.add_argument("--gap", type=float, default=0.3)
    ap.add_argument("--gap-side", type=float, nargs=2, default=(0.0, 0.3))
    ap.add_argument("--corner", type=float, default=0.2)
    ap.add_argument("--sensed", action="store_true")
    ap.add_argument("--tables", help="folder with tables from spin_tables.py")
    ap.add_argument("--net", help="weights of a SpinNet")
    ap.add_argument("--temperature", type=float, default=0.0, help="with --net: > 0 samples among the choices")
    ap.add_argument("--errors", choices=list(LEVELS), default="none")
    ap.add_argument("--clearance", type=float, help="mm by which every face of a wedge is moved inward (default 0.08)")
    ap.add_argument("--recover", action="store_true", help="try to get back into the base shape instead of giving up")
    ap.add_argument("--learn", action="store_true", help="correct the table by every spin that was done")
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--max-moves", type=int, default=200)
    ap.add_argument("--record", help="write episode --first as a snake6 replay")
    ap.add_argument("--out")
    a = ap.parse_args()
    angles = parse_notation(KNOWN.get(a.shape, a.shape))
    a.driver, a.rng = None, np.random.default_rng(a.first)
    if a.net:
        import torch
        from rubiksnake.imitate import SpinDriver, load_net, measurement
        torch.set_num_threads(1)
        a.driver, a.measurement = SpinDriver(load_net(a.net)), measurement
    # a network without measurement does not use the table
    table = SpinTable(angles, max_rests=1) if a.net and not a.driver.net.measured else load_table(to_notation(angles), a.tables)
    res = [run(a, table, angles, e, bool(a.record) and e == a.first) for e in range(a.first, a.first + a.episodes)]
    if a.out:
        json.dump(res, open(a.out, "w"), indent=0)
    ok = [r for r in res if r["reached"]]
    m = lambda k, rr=ok: np.mean([r[k] for r in rr]) if rr else float("nan")
    what = {"gap": f"gap {a.gap} side {tuple(a.gap_side)}", "corner": f"corner {a.corner}", "box": "box", "double": f"two walls, gaps {a.gap}"}[a.task]
    print(f"{'NET ' + str(a.temperature) if a.net else 'PLAN'} {a.shape} {what}{' sensed' if a.sensed else ''} errors {a.errors}{'' if a.clearance is None else f' clearance {a.clearance} mm'}{' learn' if a.learn else ''}{' recover' if a.recover else ''}: reached {len(ok)}/{len(res)}  {m('moves'):.0f} moves  {m('sim_s'):.0f} s  "
          f"failed spins/run {m('failed_spins', res):.1f}  moves touching a wall {m('touching', res):.1f}  steps without full plan "
          f"{m('no_full_plan', res):.1f}  lost {sum(r['lost'] for r in res)}  start touching {sum(r['start_gap'] < 0 for r in res)}  "
          f"planning {m('think_s', res):.0f} s/run  not through {sum(r['passed'] is False for r in res)}", flush=True)


if __name__ == "__main__":
    main()
