"""Crawling with two joints turning at the same time instead of one after the other (docs/real-tasks.md, 4.5).

Takes the two-joint macros of the stick library (runs/gaits/macros.json): a macro turns joint a and joint b by a
quarter turn each, four times. Sequential: a, then b (8 moves, as the library). Simultaneous: both servo targets
ramp together (4 double moves). Each version runs from the stick 3 times (after a random other macro for the
2nd and 3rd run); compared are success, distance, time, speed and how well the effect repeats.

    python train/gait_simultaneous.py [--out runs/gaits/simultaneous.json]
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np

from rubiksnake.kinematics import is_valid, twist
from rubiksnake.robot import QUARTER, PhysicalSnake

from gait_macros import stick_frame


def move_together(s: PhysicalSnake, moves) -> bool:
    """Turn several joints by a quarter turn each at the same time (targets ramp together)."""
    m, d, p = s.model, s.data, s.p
    new = s.angles.copy()
    for j, dr in moves:
        new = twist(new, j, dr)
    if not is_valid(new):
        return False
    hold = s.target.copy()
    goal = hold.copy()
    for j, dr in moves:
        goal[j] += dr * QUARTER
    js = [j for j, _ in moves]
    others = np.ones(s.num_joints, dtype=bool)
    others[js] = False
    ramp = max(1, int(round(p.twist_time / p.timestep)))
    steps = int(round(p.time_limit / p.timestep))
    drift = 0.0
    arrived = False
    k = 0
    for k in range(1, steps + 1):
        d.ctrl[:] = hold + (goal - hold) * min(1.0, k / ramp)
        s._step()
        if k % 5 == 0:
            drift = max(drift, np.abs(d.qpos[s.jq][others] - hold[others]).max())
        if k >= ramp and np.all(np.abs(d.qpos[s.jq[js]] - goal[js]) < p.tolerance) \
                and np.all(np.abs(d.qvel[s.jv[js]]) < 1.0):
            arrived = True
            break
    s.time += k * p.timestep
    ok = arrived and drift <= p.max_drift
    if ok:
        s.angles = new
        s.target = goal
    d.ctrl[:] = s.target
    s._run(0.5)
    if s.joint_error() > p.max_drift:
        ok = False
    return ok


def run(s, cycle, together: bool):
    x0, y0, h0 = stick_frame(s)
    t0 = s.time
    for _ in range(4):
        if together:
            if not move_together(s, cycle):
                return None
        else:
            for j, dr in cycle:
                if not s.move(j, dr).done:
                    return None
    if s.angles.any():
        return None
    x1, y1, h1 = stick_frame(s)
    c, sn = math.cos(-h0), math.sin(-h0)
    dx, dy = x1 - x0, y1 - y0
    return [c * dx - sn * dy, sn * dx + c * dy, (h1 - h0 + math.pi) % (2 * math.pi) - math.pi, s.time - t0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default="runs/gaits/macros.json")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/gaits/simultaneous.json")
    a = ap.parse_args()
    lib = json.load(open(a.lib))
    pairs = [m for m in lib if len(m["cycle"]) == 2]
    rng = np.random.default_rng(a.seed)
    s = PhysicalSnake()
    rows = []
    for m in pairs:
        cyc = [tuple(x) for x in m["cycle"]]
        row = dict(cycle=m["cycle"])
        for mode in ("sequential", "together"):
            runs = []
            for r in range(a.repeats):
                s.reset([0] * s.num_joints)
                if r:
                    pre = [tuple(x) for x in lib[int(rng.integers(len(lib)))]["cycle"]]
                    for _ in range(4):
                        for j, dr in pre:
                            s.move(j, dr)
                    if s.angles.any():
                        continue
                out = run(s, cyc, mode == "together")
                if out is not None:
                    runs.append(out)
            row[mode] = runs
        rows.append(row)

    def summary(mode):
        ok = [r for r in rows if len(r[mode]) == a.repeats]
        dist = [np.mean([math.hypot(x[0], x[1]) for x in r[mode]]) for r in ok]
        tm = [np.mean([x[3] for x in r[mode]]) for r in ok]
        sp = [max(math.hypot(x[0] - np.mean([y[0] for y in r[mode]]), x[1] - np.mean([y[1] for y in r[mode]])) for x in r[mode]) for r in ok]
        turn = [np.mean([abs(x[2]) for x in r[mode]]) for r in ok]
        return ok, dist, tm, sp, turn

    print(f"two-joint macros: {len(rows)}")
    for mode in ("sequential", "together"):
        ok, dist, tm, sp, turn = summary(mode)
        print(f"{mode:10}: all {a.repeats} runs work {len(ok):3}/{len(rows)}  distance median {100 * np.median(dist):5.1f} cm  "
              f"time {np.median(tm):4.1f} s  speed median {100 * np.median(np.array(dist) / np.array(tm)):.2f} cm/s, "
              f"best {100 * np.max(np.array(dist) / np.array(tm)):.2f} cm/s  turn median {math.degrees(np.median(turn)):.0f} deg  "
              f"spread median {100 * np.median(sp):.1f} cm")
    both = [r for r in rows if len(r["sequential"]) == a.repeats and len(r["together"]) == a.repeats]
    ratio = [np.mean([math.hypot(x[0], x[1]) for x in r["together"]]) / max(1e-6, np.mean([math.hypot(x[0], x[1]) for x in r["sequential"]])) for r in both]
    ang = []
    for r in both:
        u = np.mean([x[:2] for x in r["sequential"]], 0)
        v = np.mean([x[:2] for x in r["together"]], 0)
        ang.append(math.degrees(abs(math.atan2(u[0] * v[1] - u[1] * v[0], u @ v))))
    print(f"both work: {len(both)}; distance together/sequential median {np.median(ratio):.2f}; "
          f"direction differs by median {np.median(ang):.0f} deg (90th pct {np.percentile(ang, 90):.0f})")
    only_t = sum(1 for r in rows if len(r["together"]) == a.repeats and len(r["sequential"]) < a.repeats)
    only_s = sum(1 for r in rows if len(r["sequential"]) == a.repeats and len(r["together"]) < a.repeats)
    print(f"work only together: {only_t}, only sequential: {only_s}")
    json.dump(rows, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
