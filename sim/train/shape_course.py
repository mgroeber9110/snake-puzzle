"""A course that asks for two things: an 8 cm sill and a narrow gap. Does it help to change shape on the way?
(docs/real-tasks.md, section 4.17)

    python train/shape_course.py --tables DIR --shape 3R2-9R2-12R2 [--sill-shape 3R2] [--gap 0.13] [--sill 0.08]

2.6 x 2.6 m arena: start at y = -1.0, sill across the floor at y = -0.3, wall with a gap at y = 0.35, goal at y = 0.85.
Away from the sill the spins come from the planner (spins.py). At the sill, which the spin table knows nothing about, the
robot takes spins that should bring it ahead, with some chance (as in sill.py). With --sill-shape it changes into that
shape in front of the sill and back behind it. With --fast-shape it runs in that shape over the open floor (--run-up m) before
the sill and changes into --shape in front of it (section 4.18). --nonstop: full turns without pauses, 0.4 s per quarter turn;
over the open floor they come from gait_steer.py.
The changes are measured like the spins (rubiksnake/shape_change.py).
"""

from __future__ import annotations

import argparse
import json
import math

import mujoco
import numpy as np

from rubiksnake.crawl_env import CrawlEnv
from rubiksnake.gait_steer import SpinSteer
from rubiksnake.kinematics import twist
from rubiksnake.notation import parse_notation
from rubiksnake.shape_change import ShapeLibrary
from rubiksnake.spins import Clearance, locate, plan

from gait_eval import load_gait
from spin_tables import load_table

SILL, WALL, GOAL = -0.3, 0.35, 0.85
Q = math.pi / 2


def run(a, lib, angles, e, record=None):
    rng = np.random.default_rng([11, e])
    ARENA = max(1.3, 0.6 + a.run_up)
    SINGLE = {0: a.steer[0], 2: a.steer[1]}
    gx = float(rng.uniform(-0.4, 0.4))
    goal = (float(np.clip(gx + rng.uniform(-0.3, 0.3), -0.9, 0.9)), GOAL)
    w = a.gap / 2
    boxes = [((gx - w - ARENA) / 2, WALL, (gx - w + ARENA) / 2, 0.025, 0.3), ((gx + w + ARENA) / 2, WALL, (ARENA - gx - w) / 2, 0.025, 0.3)]
    if a.sill:
        boxes.append((0.0, SILL, ARENA, 0.025, a.sill))
    env = CrawlEnv(start=a.fast_shape or a.shape, arena=ARENA, compact_cells=None, max_steps=10 ** 6, obstacles=tuple(boxes))
    env.reset(seed=e, options={"goal": goal})
    s = env.snake
    c = env.com()
    s.data.qpos[0] += float(rng.uniform(-0.5, 0.5)) - c[0]
    s.data.qpos[1] += SILL - a.run_up - c[1]
    mujoco.mj_forward(s.model, s.data)
    s._run(0.3)
    clear = Clearance(ARENA)
    for x, y, hx, hy, _ in boxes[:2]:
        clear.add_rect(x - hx, y - hy, x + hx, y + hy)
    if record:
        s.frames, s.frame_every = [], max(1, int(round(1 / (15 * s.p.timestep))))
        s.record({"reset": [int(x) for x in s.angles]})
    t0, moves, banned, shape, changes, times, lost = s.time, [], set(), 2 if a.fast_shape else 0, 0, {}, False

    def turn(j, d):
        ok = s.move(j, d).done
        moves.append([j, d, bool(ok)])
        if record:
            s.record({"move": [j, d], "done": bool(ok), "cause": "ok" if ok else "blocked"})
        return ok

    def spin(acts):
        """A full turn of one or more joints without a pause. If it jams, back to where it began. True if done."""
        nonlocal lost
        steps = int(round(a.period / s.p.timestep))
        js, dr = [j for j, _ in acts], np.zeros(len(s.target))
        for j, d in acts:
            dr[j] = d
        others = dr == 0
        for q in range(4):
            old = s.target.copy()
            new = old + dr * Q
            for k in range(1, steps + 1):
                s.data.ctrl[:] = old + (new - old) * (k / steps)
                s._step()
            s.time += a.period
            err = np.abs(s.data.qpos[s.jq] - new)
            ok = err[js].max() < 0.5 and err[others].max() < (0.3 if len(acts) == 1 else 0.6)
            moves.append([*acts[0], bool(ok)])
            if ok:
                for j, d in acts:
                    s.angles = twist(s.angles, j, d)
                s.target = new
                if record:
                    s.record({"move": list(acts[0]), "done": True, "cause": "ok"})
                continue
            s.data.ctrl[:] = old
            s._run(0.5)
            for _ in range(q):                                       # all of them together, slowly
                old = s.target.copy()
                for k in range(1, 501):
                    s.data.ctrl[:] = old - dr * Q * (k / 500)
                    s._step()
                s.target = s.data.ctrl.copy()
                s._run(0.5)
                for j, d in acts:
                    s.angles = twist(s.angles, j, -d)
                moves.append([acts[0][0], -acts[0][1], True])
                if record:
                    s.record({"move": [acts[0][0], -acts[0][1]], "done": True, "cause": "ok"})
            lost = not np.array_equal(s.angles, lib.tables[shape].angles) or s.joint_error() > s.p.max_drift
            banned.add(tuple(acts))
            banned.update(acts if len(acts) == 1 else ())
            return False
        banned.clear()
        return True

    def act(action):
        """Do a spin or a change; if it gets blocked, go back. True if done."""
        nonlocal lost
        if isinstance(action[0], tuple):
            return spin(action)
        if a.nonstop and action[0] >= 0:
            return spin([action])
        if a.nonstop:
            s._run(0.3)
        todo, home = lib.quarter_turns(action), s.angles.copy()
        for n, m in enumerate(todo):
            if not turn(*m):
                for j, d in reversed(todo[:n]):
                    turn(j, -d)
                lost = not np.array_equal(s.angles, home) or s.joint_error() > s.p.max_drift
                banned.add(action)
                return False
        lost = s.joint_error() > s.p.max_drift
        banned.clear()
        return True

    def greedy(options, pos, h, sharp=0.03):
        R = np.array([[math.cos(h), math.sin(h)], [-math.sin(h), math.cos(h)]])
        best = []
        for sp in options:
            end = pos + sp["path"][-1] @ R
            if (sp["joint"], sp["dir"]) not in banned and abs(end[0]) < 1.0 and \
                    clear.at(sp["swept"] @ R + pos).min() > -0.02:
                best.append((end[1], sp["joint"], sp["dir"]))
        if not best:
            return None
        v = np.array([b[0] for b in best])
        p = np.exp((v - v.max()) / sharp)
        return best[int(rng.choice(len(best), p=p / p.sum()))][1:]

    there = lambda: math.dist(env.com()[:2], goal) < 0.1
    while len(moves) < a.max_moves and not there() and not lost:
        pos = env.com()[:2].copy()
        y = s.data.xpos[s.wedge_body][:, 1]
        state, h = lib.locate(shape, s.data.xmat[s.wedge_body[0]].reshape(3, 3))
        before, past = y.max() > SILL - 0.15, y.min() > SILL + 0.02
        zone = "open" if not before or not a.sill else "behind" if past else "sill"
        times.setdefault(zone, s.time - t0)
        if a.fast_shape and zone == "open" and y.max() < SILL - 0.3:
            want = 2
        else:
            want = 1 if zone == "sill" and a.sill_shape and pos[1] < SILL + 0.1 else 0
        if want != shape and shape != 2 and want == 2:
            want = shape                                     # no way back into the fast shape
        if want != shape and (zone != "sill" or want == 1 or shape == 2):
            go = greedy([sp for sp in lib.spins[state] if sp["joint"] < 0 and lib.shape_of[sp["rest"]] == want], pos, h)
            if go is not None:
                if act(go):
                    shape, changes = want, changes + 1
                continue
        if a.nonstop and zone == "open":
            t = SINGLE[shape]
            x = float(np.clip(goal[0], -0.6, 0.6))
            k, dh = t.sides[state - int(lib.first[shape])]
            go = None if k is None else t._best(k, h + dh - math.atan2(SILL + 0.3 - pos[1], x - pos[0]))
            if go is None or go in banned or go and go[0] in banned:
                go = greedy([sp for sp in lib.spins[state] if sp["joint"] >= 0], pos, h)
        elif zone == "sill":
            go = greedy([sp for sp in lib.spins[state] if sp["joint"] >= 0], pos, h)
        else:
            tb = a.only
            for margin in (0.01, -0.01, -0.04):
                seq, ok = plan(tb, (*pos, h, state), goal, clear, margin=margin, banned=banned)
                if ok:
                    break
            go = seq[0] if seq else None
        if go is None:
            if not banned:
                break
            banned.clear()
            moves.append([0, 0, False])
            continue
        act(go)
    r = dict(episode=e, reached=bool(there() and not lost), moves=len(moves), sim_s=round(s.time - t0, 1), lost=bool(lost), changes=changes,
             over_sill=bool(env.com()[1] > SILL + 0.1), through=bool(env.com()[1] > WALL), zones={k: round(v, 1) for k, v in times.items()})
    if record:
        fr, t00 = s.frames, s.frames[0][0]
        for f in fr:
            f[0] = round(f[0] - t00, 4)
        m = [x for x in moves if x[:2] != [0, 0]]
        json.dump(dict(num_wedges=24, start=[int(x) for x in angles], tried=m, moves=[x[:2] for x in m if x[2]], frames=fr,
                       physics=dict(cell=s.p.length_unit, torque_limit=s.p.torque_limit), goal=[round(float(x), 4) for x in goal], goal_tolerance=0.1,
                       arena=ARENA, obstacles=[[round(float(v), 4) for v in b] for b in boxes],
                       meta=dict(policy="planned spins and shape changes", task="crawl_to_point", success=r["reached"],
                                 target_name=f"Over a sill and through a {100 * a.gap:.0f} cm gap, {a.shape}" + (f", at the sill {a.sill_shape}" if a.sill_shape else "") + (f", before it {a.fast_shape}" if a.fast_shape else ""))),
                  open(record, "w"), separators=(",", ":"))
    return r


class Only:
    """The library without its changes, for the planner."""

    def __init__(self, lib):
        self.spins = [[sp for sp in spins if sp["joint"] >= 0] for spins in lib.spins]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", required=True)
    ap.add_argument("--shape", required=True)
    ap.add_argument("--sill-shape")
    ap.add_argument("--fast-shape")
    ap.add_argument("--run-up", type=float, default=0.7)
    ap.add_argument("--nonstop", action="store_true")
    ap.add_argument("--gaits", help="folder of gait tables: several joints at once over the open floor")
    ap.add_argument("--period", type=float, default=0.4)
    ap.add_argument("--gap", type=float, default=0.13)
    ap.add_argument("--sill", type=float, default=0.08, help="height in m, 0 = none")
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--max-moves", type=int, default=300)
    ap.add_argument("--record")
    ap.add_argument("--out")
    a = ap.parse_args()
    names = [a.shape, a.sill_shape or a.shape] + ([a.fast_shape] if a.fast_shape else [])
    lib = ShapeLibrary([load_table(n, a.tables) for n in names], max_turns=12)
    def steer(i):
        # the gait table numbers the resting sides in its own way
        t = load_gait(names[i], a.gaits, a.period, 3) if a.gaits else lib.tables[i]
        g = SpinSteer(t)
        g.sides = [locate(t.rests, R) for R in lib.tables[i].rests]
        return g
    a.steer = steer(0), steer(2) if a.fast_shape else None
    a.only = Only(lib)
    res = [run(a, lib, parse_notation(a.shape), e, a.record if e == a.first else None) for e in range(a.first, a.first + a.episodes)]
    if a.out:
        json.dump(res, open(a.out, "w"), indent=0)
    ok = [r for r in res if r["reached"]]
    print(f"{a.fast_shape + ' then ' if a.fast_shape else ''}{a.shape}{' nonstop' if a.nonstop else ''}{' sill: ' + a.sill_shape if a.sill_shape else ''}  gap {a.gap} sill {a.sill} run-up {a.run_up}: reached {len(ok)}/{len(res)}  "
          f"{np.mean([r['sim_s'] for r in ok]) if ok else float('nan'):.0f} s  over the sill {sum(r['over_sill'] for r in res)}  through the gap {sum(r['through'] for r in res)}  "
          f"lost {sum(r['lost'] for r in res)}  changes {np.mean([r['changes'] for r in res]):.1f}", flush=True)


if __name__ == "__main__":
    main()
