"""T1 baseline: crawl to a goal point in a walled arena with a scripted steering controller (docs/real-tasks.md).

The controller knows only the macro library of gait_macros.py (mean effect of each macro in the stick frame)
and the robot's pose (x, y, heading of the stick). Before each macro it looks two macros ahead and runs the
first macro of the pair that is predicted to end closest to the goal, then measures where it really ended.
A macro that fails halfway (a wall, a blocked move) is undone move by move, back to the stick, and that macro
is not tried again from this spot.

    python train/crawl_steer.py [--episodes 20] [--arena 1.0] [--goal-dist 0.5] [--record ../src/replays/robot-crawl.json]
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np

from rubiksnake.mjcf import robot_physics
from rubiksnake.robot import PhysicalSnake

from gait_macros import stick_frame


def predict(pose, m):
    x, y, h = pose
    dx, dy, dh = m
    c, s = math.cos(h), math.sin(h)
    return x + c * dx - s * dy, y + s * dx + c * dy, h + dh


class Steering:
    def __init__(self, lib, arena: float, top: int = 40):
        self.lib = lib
        self.eff = [tuple(m["mean"]) for m in lib]
        self.arena = arena
        self.top = top

    def cost(self, p, goal):
        d = math.hypot(p[0] - goal[0], p[1] - goal[1])
        margin = self.arena - max(abs(p[0]), abs(p[1]))     # keep the centre of mass away from the walls
        return d + (2.0 * (0.35 - margin) if margin < 0.35 else 0.0)

    def choose(self, pose, goal, banned=()):
        first = sorted(((self.cost(predict(pose, e), goal), i) for i, e in enumerate(self.eff) if i not in banned))
        best = None
        for _, i in first[: self.top]:
            p1 = predict(pose, self.eff[i])
            c = min(self.cost(p1, goal), min(self.cost(predict(p1, e), goal) for e in self.eff))
            per_move = c + 0.002 * self.lib[i]["moves"]
            if best is None or per_move < best[0]:
                best = (per_move, i)
        return best[1]


def run_macro(s: PhysicalSnake, cycle):
    done = []
    for j, d in [tuple(m) for m in cycle] * 4:
        r = s.move(j, d)
        if s.frames is not None:
            s.record({"move": [j, d], "done": r.done, "cause": r.cause})
        if not r.done:
            for jj, dd in reversed(done):      # undo back to the stick
                r = s.move(jj, -dd)
                if s.frames is not None:
                    s.record({"move": [jj, -dd], "done": r.done, "cause": r.cause})
            return False, len(done)
        done.append((j, d))
    return True, len(done)


def episode(s, ctrl, goal, max_macros, tol):
    s.reset([0] * s.num_joints)
    t0 = s.time
    pose = stick_frame(s)
    start = math.hypot(pose[0] - goal[0], pose[1] - goal[1])
    moves = fails = 0
    banned: set = set()
    for k in range(max_macros):
        if math.hypot(pose[0] - goal[0], pose[1] - goal[1]) < tol:
            break
        i = ctrl.choose(pose, goal, banned)
        ok, n = run_macro(s, ctrl.lib[i]["cycle"])
        moves += n if ok else 2 * n
        if not ok:
            fails += 1
            banned.add(i)
        else:
            banned = set()
        if s.angles.any():   # undo did not get back to the stick: put it down afresh where it is
            s.reset([0] * s.num_joints)
        pose = stick_frame(s)
    dist = math.hypot(pose[0] - goal[0], pose[1] - goal[1])
    return dict(goal=list(goal), start_dist=start, end_dist=dist, reached=dist < tol, macros=k + 1 if dist >= tol else k,
                moves=moves, failed_macros=fails, sim_s=s.time - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default="runs/gaits/macros.json")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--arena", type=float, default=1.0, help="half side of the walled square, m")
    ap.add_argument("--goal-dist", type=float, default=0.5)
    ap.add_argument("--tol", type=float, default=0.1)
    ap.add_argument("--max-macros", type=int, default=30)
    ap.add_argument("--max-spread", type=float, default=0.05, help="leave out macros whose effect does not repeat")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--friction", type=float, default=0.5)
    ap.add_argument("--record", default=None, help="write one episode as a snake6 replay (src/replays/robot-crawl.json)")
    ap.add_argument("--record-episode", type=int, default=0)
    ap.add_argument("--out", default="runs/gaits/crawl_steer.json")
    a = ap.parse_args()
    lib = [m for m in json.load(open(a.lib)) if m["spread_m"] <= a.max_spread and m["n"] > 1]
    print(f"library: {len(lib)} macros", flush=True)
    s = PhysicalSnake(physics=robot_physics(arena=a.arena, floor_friction=a.friction))
    ctrl = Steering(lib, a.arena)
    rng = np.random.default_rng(a.seed)
    res = []
    for e in range(a.episodes):
        s.reset([0] * s.num_joints)
        x0, y0, _ = stick_frame(s)
        for _ in range(100):
            ang = rng.uniform(0, 2 * math.pi)
            goal = (x0 + a.goal_dist * math.cos(ang), y0 + a.goal_dist * math.sin(ang))
            if max(abs(goal[0]), abs(goal[1])) < a.arena - 0.3:
                break
        rec = a.record and e == a.record_episode
        if rec:
            s.frames = []
        r = episode(s, ctrl, goal, a.max_macros, a.tol)
        if rec:
            t0 = s.frames[0][0]
            for f in s.frames:          # frame times count from the start of the simulation; start the replay at 0
                f[0] = round(f[0] - t0, 4)
            ev = [f[4] for f in s.frames if len(f) > 4 and "move" in f[4]]
            replay = dict(num_wedges=s.num_wedges, start=[0] * s.num_joints, tried=[[*x["move"], x["done"]] for x in ev],
                          moves=[x["move"] for x in ev if x["done"]], frames=s.frames,
                          physics=dict(cell=s.p.length_unit, torque_limit=s.p.torque_limit, floor_friction=s.p.floor_friction),
                          goal=[round(x, 4) for x in goal], goal_tolerance=a.tol, arena=a.arena,
                          meta=dict(policy="scripted steering (macro library)", task="crawl_to_point",
                                    target_name=f"Crawl {100 * a.goal_dist:.0f} cm to a point", success=bool(r["reached"])))
            with open(a.record, "w") as f:
                json.dump(replay, f, separators=(",", ":"))
            s.frames = None
        res.append(r)
        print(f"ep {e:2}  goal {math.degrees(ang):4.0f} deg  reached {r['reached']!s:5}  end {100 * r['end_dist']:5.1f} cm  "
              f"macros {r['macros']:2}  moves {r['moves']:3}  failed {r['failed_macros']}  {r['sim_s']:.0f} s", flush=True)
    ok = [r for r in res if r["reached"]]
    print(f"reached {len(ok)}/{len(res)}; mean moves {np.mean([r['moves'] for r in ok]) if ok else 0:.0f}, "
          f"mean time {np.mean([r['sim_s'] for r in ok]) if ok else 0:.0f} s, "
          f"speed {np.mean([r['start_dist'] / r['sim_s'] for r in ok]) * 100 if ok else 0:.2f} cm/s (straight line)")
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
