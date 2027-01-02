"""T1 baseline: crawl to a goal point in a walled arena with a scripted steering controller (docs/real-tasks.md).

The controller knows only the macro library of gait_macros.py (mean effect of each macro in the stick frame),
the robot's pose (x, y, heading of the stick) and a map of the walls and boxes. Before each macro it looks two
macros ahead and runs the first macro of the pair that is predicted to end closest to the goal while the stick
(a segment of 0.7 m) keeps `--clearance` from walls and boxes; then it measures where it really ended. Around
boxes it follows waypoints: the shortest path over the corners of the boxes grown by 0.3 m (less when
the robot is closer than that), planned again before every macro.
A macro that fails halfway (a wall, a blocked move) is undone move by move, back to the stick, and that macro
is not tried again from this spot.

Scenarios (--scenario):
  open    goals `--goal-dist` away in random directions, at least 0.3 m from the walls
  wall    goals 10 cm from a wall (centre of mass), at least 0.45 m from the corners
  corner  goals 10 cm from one wall and 40 cm from the other (a 0.7 m stick cannot get closer to both)
  box     a 0.3 m box (30 cm high) halfway between start and goal, goal `--goal-dist` away

    python train/crawl_steer.py [--scenario open] [--episodes 20] [--arena 1.0] [--goal-dist 0.5]
                                [--record ../src/replays/robot-crawl.json --record-episode 2]
"""

from __future__ import annotations

import argparse
import heapq
import json
import math

import numpy as np

from rubiksnake.mjcf import robot_physics
from rubiksnake.robot import PhysicalSnake

from gait_macros import stick_frame

HALF_STICK = 0.35   # m, centre of mass to the outer face of the end wedge
PLAN_GROW = 0.3     # m, boxes grown by this for the waypoint path
WALL = 0.5          # m, thickness of the wall rectangles in the controller's map (outside the arena)


def predict(pose, m):
    x, y, h = pose
    dx, dy, dh = m
    c, s = math.cos(h), math.sin(h)
    return x + c * dx - s * dy, y + s * dx + c * dy, h + dh


def rect_dist(px, py, r):
    """Distance from a point to an axis-aligned rectangle (xmin, ymin, xmax, ymax), 0 inside."""
    dx = max(r[0] - px, 0.0, px - r[2])
    dy = max(r[1] - py, 0.0, py - r[3])
    return math.hypot(dx, dy)


def segment_clearance(p, rects, n=9):
    x, y, h = p
    c, s = math.cos(h), math.sin(h)
    best = math.inf
    for k in range(n):
        t = HALF_STICK * (2 * k / (n - 1) - 1)
        px, py = x + c * t, y + s * t
        for r in rects:
            best = min(best, rect_dist(px, py, r))
    return best


def seg_hits_rect(a, b, r):
    """Does the segment a-b pass through rectangle r? (sampled, fine for waypoint planning)"""
    n = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) / 0.02))
    return any(rect_dist(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n, r) == 0.0 for k in range(n + 1))


def waypoints(start, goal, boxes, grow):
    """Shortest path from start to goal over the corners of the grown boxes (visibility graph)."""
    if not boxes:
        return [goal]
    grown = [(r[0] - grow, r[1] - grow, r[2] + grow, r[3] + grow) for r in boxes]
    inner = [(r[0] + 1e-6, r[1] + 1e-6, r[2] - 1e-6, r[3] - 1e-6) for r in grown]
    nodes = [tuple(start), tuple(goal)] + [(r[i], r[j]) for r in grown for i in (0, 2) for j in (1, 3)]
    # a start or goal inside a grown box may leave it (the controller's clearance check keeps the stick off the box)
    def free(a, b):
        return not any(seg_hits_rect(a, b, r) for r in inner if rect_dist(*a, r) > 0 and rect_dist(*b, r) > 0)
    dist = {0: 0.0}
    prev = {}
    pq = [(0.0, 0)]
    while pq:
        d, u = heapq.heappop(pq)
        if u == 1:
            break
        if d > dist.get(u, math.inf):
            continue
        for v in range(len(nodes)):
            if v != u and free(nodes[u], nodes[v]):
                nd = d + math.dist(nodes[u], nodes[v])
                if nd < dist.get(v, math.inf):
                    dist[v], prev[v] = nd, u
                    heapq.heappush(pq, (nd, v))
    if 1 not in prev:
        return [goal]
    path, u = [], 1
    while u != 0:
        path.append(nodes[u])
        u = prev[u]
    return path[::-1]


def points_clearance(p, pts, rects, half_wedge=0.02):
    """Clearance of a footprint (wedge centres `pts` in the robot frame, (n, 2)) at pose p."""
    x, y, h = p
    c, s = math.cos(h), math.sin(h)
    best = math.inf
    for u, v in pts:
        px, py = x + c * u - s * v, y + s * u + c * v
        for r in rects:
            best = min(best, rect_dist(px, py, r))
    return best - half_wedge


class Steering:
    """footprint None: the stick (a segment of 2 HALF_STICK); otherwise wedge centres in the robot frame."""

    def __init__(self, lib, arena: float, boxes=(), clearance: float = 0.05, top: int = 40, footprint=None,
                 max_spread: float | None = None):
        self.lib = lib
        self.footprint = footprint
        self.eff = [tuple(m["mean"]) for m in lib]
        # per face down (base shapes, gait_macros.py records it): effect and the face down afterwards
        self.sided = all("sides" in m for m in lib) and max_spread is not None
        self.side_eff = {1: {}, -1: {}}
        if self.sided:
            for i, m in enumerate(lib):
                for key, v in m["sides"].items():
                    sd = int(key)
                    if v["n"] >= 2 and v["spread_m"] <= max_spread:
                        self.side_eff[sd][i] = (tuple(v["mean"]), -sd if v["flip"] > 0.5 else sd)
        a, w = arena, WALL
        walls = [(a, -a - w, a + w, a + w), (-a - w, -a - w, -a, a + w), (-a - w, a, a + w, a + w), (-a - w, -a - w, a + w, -a)]
        self.boxes = list(boxes)
        self.rects = walls + self.boxes
        self.clearance = clearance
        self.top = top

    def observe(self, i, side, effect, new_side, rate: float = 0.5):
        """Blend what macro i really did (in the frame at its start) into its estimate for this face down."""
        if not self.sided:
            return
        old = self.side_eff[side].get(i, (effect, new_side))[0]
        self.side_eff[side][i] = (tuple((1 - rate) * o + rate * e for o, e in zip(old, effect)), new_side)

    def options(self, side):
        """(macro index, effect, face down afterwards) usable with this face down."""
        if not self.sided:
            return [(i, e, side) for i, e in enumerate(self.eff)]
        return [(i, e, nxt) for i, (e, nxt) in self.side_eff[side].items()]

    def cost(self, p, goal):
        d = math.hypot(p[0] - goal[0], p[1] - goal[1])
        c = segment_clearance(p, self.rects) if self.footprint is None else points_clearance(p, self.footprint, self.rects)
        return d + (3.0 * (self.clearance - c) if c < self.clearance else 0.0)

    def choose(self, pose, goal, banned=(), side: int = 1):
        opts = [o for o in self.options(side) if o[0] not in banned] or self.options(side)
        first = sorted(((self.cost(predict(pose, e), goal), i, e, nxt) for i, e, nxt in opts))
        best = None
        second = {sd: self.options(sd) for sd in (1, -1)}
        for _, i, e, nxt in first[: self.top]:
            p1 = predict(pose, e)
            c = min([self.cost(p1, goal)] + [self.cost(predict(p1, e2), goal) for _, e2, _ in second[nxt]])
            per_move = c + 0.002 * self.lib[i]["moves"]
            if best is None or per_move < best[0]:
                best = (per_move, i)
        return best[1]


def run_macro(s: PhysicalSnake, cycle):
    """Run a macro; on a failed move undo the moves done so far. Returns (ok, moves done, failure cause)."""
    done = []
    for j, d in [tuple(m) for m in cycle] * 4:
        r = s.move(j, d)
        if s.frames is not None:
            s.record({"move": [j, d], "done": r.done, "cause": r.cause})
        if not r.done:
            cause = r.cause
            for jj, dd in reversed(done):      # undo back to the stick
                r = s.move(jj, -dd)
                if s.frames is not None:
                    s.record({"move": [jj, -dd], "done": r.done, "cause": r.cause})
            return False, len(done), cause
        done.append((j, d))
    return True, len(done), "ok"


def touching(s: PhysicalSnake) -> bool:
    """Is any wedge in contact with a wall or a box?"""
    m, d = s.model, s.data
    others = {g for g in range(m.ngeom) if m.geom(g).name.startswith(("wall", "box"))}
    wedges = set(s.wedge_geoms.tolist())
    for c in d.contact[: d.ncon]:
        if (c.geom1 in others and c.geom2 in wedges) or (c.geom2 in others and c.geom1 in wedges):
            return True
    return False


def episode(s, ctrl, goal, max_macros, tol, wp_tol=0.15):
    s.reset([0] * s.num_joints)
    t0 = s.time
    pose = stick_frame(s)
    start = math.hypot(pose[0] - goal[0], pose[1] - goal[1])
    moves = fails = rescues = touches = 0
    causes: dict = {}
    banned: set = set()
    k = 0
    for k in range(max_macros):
        if math.hypot(pose[0] - goal[0], pose[1] - goal[1]) < tol:
            break
        # replan from where the robot is; near a box grow it less, so that the robot is outside the grown box
        grow = PLAN_GROW
        if ctrl.boxes:
            grow = max(0.05, min(PLAN_GROW, min(rect_dist(pose[0], pose[1], r) for r in ctrl.boxes) - 0.02))
        path = waypoints(pose[:2], goal, ctrl.boxes, grow)
        while len(path) > 1 and math.hypot(pose[0] - path[0][0], pose[1] - path[0][1]) < wp_tol:
            path.pop(0)
        i = ctrl.choose(pose, path[0], banned)
        ok, n, cause = run_macro(s, ctrl.lib[i]["cycle"])
        moves += n if ok else 2 * n + 1
        if not ok:
            fails += 1
            causes[cause] = causes.get(cause, 0) + 1
            banned.add(i)
        else:
            banned = set()
        touches += touching(s)
        if s.angles.any() or s.joint_error() > s.p.max_drift:   # undo did not get back to the stick
            rescues += 1
            s.reset([0] * s.num_joints)  # put down afresh (at the origin: counts as a failure of the episode)
        pose = stick_frame(s)
    dist = math.hypot(pose[0] - goal[0], pose[1] - goal[1])
    reached = dist < tol and rescues == 0
    return dict(goal=list(goal), start_dist=start, end_dist=dist, reached=reached, macros=k if reached else k + 1,
                moves=moves, failed_macros=fails, causes=causes, rescues=rescues, touching_after=touches,
                sim_s=s.time - t0)


def make_goal(rng, scenario, arena, pose, goal_dist):
    a = arena
    x0, y0 = pose[0], pose[1]
    if scenario == "wall":
        side, along = int(rng.integers(4)), rng.uniform(-(a - 0.45), a - 0.45)
        off = a - 0.10
        return [(off, along), (-off, along), (along, off), (along, -off)][side], None
    if scenario == "corner":
        sx, sy = rng.choice([-1, 1], 2)
        near, far = a - 0.10, a - 0.40
        return ((sx * near, sy * far) if rng.random() < 0.5 else (sx * far, sy * near)), None
    hb = 0.15
    for _ in range(1000):
        ang = rng.uniform(0, 2 * math.pi)
        goal = (x0 + goal_dist * math.cos(ang), y0 + goal_dist * math.sin(ang))
        if max(abs(goal[0]), abs(goal[1])) >= a - 0.3:
            continue
        if scenario != "box":
            return goal, None
        bx, by = x0 + 0.5 * (goal[0] - x0), y0 + 0.5 * (goal[1] - y0)
        if segment_clearance(pose, [(bx - hb, by - hb, bx + hb, by + hb)]) > 0.08:   # box clear of the stick at the start
            return goal, (bx, by, hb, hb, 0.3)
    raise RuntimeError("no goal found")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=["open", "wall", "corner", "box"], default="open")
    ap.add_argument("--lib", default="runs/gaits/macros.json")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--arena", type=float, default=1.0, help="half side of the walled square, m")
    ap.add_argument("--goal-dist", type=float, default=0.5)
    ap.add_argument("--tol", type=float, default=0.1)
    ap.add_argument("--clearance", type=float, default=0.05, help="m the controller keeps the stick from walls and boxes")
    ap.add_argument("--max-macros", type=int, default=30)
    ap.add_argument("--max-spread", type=float, default=0.08, help="leave out macros whose effect does not repeat")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--friction", type=float, default=0.5)
    ap.add_argument("--record", default=None, help="write one episode as a snake6 replay (src/replays/robot-crawl.json)")
    ap.add_argument("--record-episode", type=int, default=0)
    ap.add_argument("--out", default=None, help="default runs/gaits/crawl_<scenario>.json")
    a = ap.parse_args()
    lib = [m for m in json.load(open(a.lib)) if m["spread_m"] <= a.max_spread and m["n"] > 1]
    print(f"library: {len(lib)} macros, scenario {a.scenario}", flush=True)
    rng = np.random.default_rng(a.seed)
    res = []
    s = None
    for e in range(a.episodes):
        probe = PhysicalSnake(physics=robot_physics(arena=a.arena, floor_friction=a.friction)) if s is None else s
        probe.reset([0] * probe.num_joints)
        goal, box = make_goal(rng, a.scenario, a.arena, stick_frame(probe), a.goal_dist)
        boxes = [] if box is None else [box]
        if s is None or boxes:
            s = PhysicalSnake(physics=robot_physics(arena=a.arena, floor_friction=a.friction, obstacles=tuple(boxes)))
        rects = [(b[0] - b[2], b[1] - b[3], b[0] + b[2], b[1] + b[3]) for b in boxes]
        ctrl = Steering(lib, a.arena, rects, a.clearance)
        rec = a.record and e == a.record_episode
        if rec:
            s.frames = []
            s.frame_every = max(1, int(round(1 / (15 * s.p.timestep))))   # 15 frames per second: crawl runs are long
        r = episode(s, ctrl, goal, a.max_macros, a.tol)
        if rec:
            t0 = s.frames[0][0]
            for f in s.frames:          # frame times count from the start of the simulation; start the replay at 0
                f[0] = round(f[0] - t0, 4)
            ev = [f[4] for f in s.frames if len(f) > 4 and "move" in f[4]]
            replay = dict(num_wedges=s.num_wedges, start=[0] * s.num_joints, tried=[[*x["move"], x["done"]] for x in ev],
                          moves=[x["move"] for x in ev if x["done"]], frames=s.frames,
                          physics=dict(cell=s.p.length_unit, torque_limit=s.p.torque_limit, floor_friction=s.p.floor_friction),
                          goal=[round(x, 4) for x in goal], goal_tolerance=a.tol, arena=a.arena, obstacles=boxes,
                          meta=dict(policy="scripted steering (macro library)", task="crawl_to_point",
                                    target_name={"open": f"Crawl {100 * a.goal_dist:.0f} cm to a point",
                                                 "wall": "Crawl to a point by the wall", "corner": "Crawl into a corner",
                                                 "box": "Crawl around a box"}[a.scenario],
                                    success=bool(r["reached"])))
            with open(a.record, "w") as f:
                json.dump(replay, f, separators=(",", ":"))
            s.frames = None
        r["box"] = box
        res.append(r)
        print(f"ep {e:2}  goal ({r['goal'][0]:5.2f},{r['goal'][1]:5.2f})  reached {r['reached']!s:5}  end {100 * r['end_dist']:5.1f} cm  "
              f"macros {r['macros']:2}  moves {r['moves']:3}  failed {r['failed_macros']} {r['causes'] or ''}  "
              f"rescues {r['rescues']}  touching {r['touching_after']}  {r['sim_s']:.0f} s", flush=True)
    ok = [r for r in res if r["reached"]]
    print(f"reached {len(ok)}/{len(res)}; mean moves {np.mean([r['moves'] for r in ok]) if ok else 0:.0f}, "
          f"mean time {np.mean([r['sim_s'] for r in ok]) if ok else 0:.0f} s, "
          f"speed {np.mean([r['start_dist'] / r['sim_s'] for r in ok]) * 100 if ok else 0:.2f} cm/s (straight line), "
          f"failed macros {sum(r['failed_macros'] for r in res)}, rescues {sum(r['rescues'] for r in res)}")
    json.dump(res, open(a.out or f"runs/gaits/crawl_{a.scenario}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
