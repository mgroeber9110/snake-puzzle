"""Can a base shape be steered with single-joint spins alone? (docs/real-tasks.md, section 4.10)

Uses the spins measured by `shape_search.py detail` as a table: full turn of joint j -> displacement in the frame of
the robot, one table per resting position. Repeats: find the table whose resting position fits, look two spins ahead,
do the first one. Goals 50 cm (--dist) from the centre of the robot in random directions, tolerance 10 cm, no learning.

    python train/spin_steer.py --shape "3L1-6L3-7R1-11L1-12L1" [--episodes 20] [--record ../src/replays/x.json]
"""

from __future__ import annotations

import argparse
import glob
import json
import math

import mujoco
import numpy as np

from rubiksnake.mjcf import robot_physics
from rubiksnake.notation import parse_notation, to_notation
from rubiksnake.robot import PhysicalSnake

from gait_search import com
from shape_search import KNOWN, lie_down

SPIN_S = 4.16     # simulated seconds of one full turn, four moves


def tables(s, angles):
    """[(orientation of wedge 0, [(joint, dir)], displacements (n, 2) of one full turn in m)] per resting position."""
    out = []
    for f in sorted(glob.glob("runs/shapes/detail_*.jsonl")):
        for r in map(json.loads, open(f)):
            if r["shape"] == to_notation(angles) and r["spins"]:
                lie_down(s, angles, r["rest"])
                R = s.data.xmat[s.wedge_body[0]].reshape(3, 3).copy()
                out.append((R, [(g["joint"], g["dir"]) for g in r["spins"]],
                            np.array([g["v"] for g in r["spins"]]) * SPIN_S / 100))
    return out


def choose(s, tabs, goal, banned):
    R = s.data.xmat[s.wedge_body[0]].reshape(3, 3)
    R0, acts, v = max(tabs, key=lambda t: float(R[2] @ t[0][2]))           # same side down
    D = R @ R0.T
    yaw = math.atan2(D[1, 0] - D[0, 1], D[0, 0] + D[1, 1])
    c, sn = math.cos(yaw), math.sin(yaw)
    v = v @ np.array([[c, sn], [-sn, c]])
    e = np.asarray(goal) - com(s)[:2]
    one = np.linalg.norm(e - v, axis=1)
    two = np.linalg.norm(e - v[:, None] - v[None], axis=2).min(1)
    score = np.where(one < 0.08, one - 1, two)
    for i in np.argsort(score):
        if acts[i] not in banned:
            return acts[i]
    return acts[int(np.argmin(score))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", required=True)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--dist", type=float, default=0.5, help="m; distance of the goals")
    ap.add_argument("--max-moves", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--record")
    ap.add_argument("--out")
    a = ap.parse_args()
    angles = parse_notation(KNOWN.get(a.shape, a.shape))
    s = PhysicalSnake(physics=robot_physics(arena=1.3))
    tabs = tables(s, angles)
    rng = np.random.default_rng(a.seed)
    res = []
    for e in range(a.episodes):
        lie_down(s, angles, 0)
        c0 = com(s)[:2].copy()
        h = rng.uniform(0, 2 * math.pi)
        goal = c0 + a.dist * np.array([math.cos(h), math.sin(h)])
        record = a.record and e == 0
        if record:
            s.frames, s.frame_every = [], max(1, int(round(1 / (15 * s.p.timestep))))
            s.record({"reset": [int(x) for x in s.angles]})
        t0, moves, failed, banned, lost = s.time, [], 0, set(), False
        while len(moves) < a.max_moves and np.linalg.norm(com(s)[:2] - goal) > 0.1 and not lost:
            j, d = choose(s, tabs, goal, banned)
            done = 0
            for _ in range(4):
                ok = s.move(j, d).done
                moves.append([j, d, bool(ok)])
                if s.frames is not None:
                    s.record({"move": [j, d], "done": bool(ok), "cause": "ok" if ok else "blocked"})
                if s.joint_error() > s.p.max_drift:
                    lost = True
                    break
                if not ok:
                    failed += 1
                    break
                done += 1
                if np.linalg.norm(com(s)[:2] - goal) < 0.1:
                    break
            else:
                banned = set()
                continue
            if done < 4 and not lost and np.linalg.norm(com(s)[:2] - goal) > 0.1:     # blocked: turn back, try another
                banned.add((j, d))
                for _ in range(done):
                    ok = s.move(j, -d).done
                    moves.append([j, -d, bool(ok)])
                if not np.array_equal(s.angles, angles):
                    lost = True
        dist = float(np.linalg.norm(com(s)[:2] - goal))
        res.append(dict(reached=dist <= 0.1 and not lost, moves=len(moves), sim_s=s.time - t0, failed=failed, lost=lost,
                        travelled=float(np.linalg.norm(com(s)[:2] - c0))))
        if record:
            fr, t00 = s.frames, s.frames[0][0]
            for f in fr:
                f[0] = round(f[0] - t00, 4)
            json.dump(dict(num_wedges=24, start=[int(x) for x in angles], tried=moves, moves=[m[:2] for m in moves if m[2]],
                           frames=fr, physics=dict(cell=s.p.length_unit, torque_limit=s.p.torque_limit),
                           goal=[round(float(x), 4) for x in goal], goal_tolerance=0.1, arena=1.3, obstacles=[],
                           meta=dict(policy="table of single-joint spins", task="crawl_to_point", success=res[-1]["reached"],
                                     target_name=f"Crawl as {to_notation(angles)}")), open(a.record, "w"), separators=(",", ":"))
            s.frames = None
    ok = [r for r in res if r["reached"]]
    m = lambda k: np.mean([r[k] for r in ok]) if ok else float("nan")
    print(f"{a.shape}: reached {len(ok)}/{len(res)}, {m('moves'):.0f} moves, {m('sim_s'):.0f} s, "
          f"{100 * m('travelled') / m('sim_s'):.1f} cm/s covered, failed moves {sum(r['failed'] for r in res)}, lost shape {sum(r['lost'] for r in res)}")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=0)


if __name__ == "__main__":
    main()
