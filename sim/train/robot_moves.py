"""Step A of docs/continuous-control.md: run the planner's paths on the robot lying on the floor.

Every path of sim/runs/robot/paths.json (written by scripts/planner-paths.mjs) is executed move by move with
the scripted low-level controller (rubiksnake.robot.PhysicalSnake.move: ramp one joint, all other servos hold).
After a failed move the snake is put down afresh in the shape after that move, so the rest of the path is
still measured. Repeated for several servo torque limits.

    PYTHONPATH=. python train/robot_moves.py runs/robot/paths.json --torques 1.5 3 6 --out runs/robot
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np


def run(torque, paths):
    from rubiksnake.kinematics import straight, twist
    from rubiksnake.mjcf import robot_physics
    from rubiksnake.robot import PhysicalSnake
    snake = PhysicalSnake(physics=robot_physics(torque_limit=torque))
    rows = []
    for path in paths:
        a = straight()
        snake.reset(a)
        for step, (j, d) in enumerate(path["moves"]):
            r = snake.move(j, d)
            rows.append(dict(shape=path["name"], step=step, joint=j, direction=d, done=r.done, cause=r.cause,
                             joint_torque=round(r.joint_torque, 3), peak_torque=round(r.peak_torque, 3),
                             roll=round(r.tilt_change, 3), drift=round(r.max_drift, 3), lifted=r.lifted,
                             time=round(r.sim_time, 3)))
            a = twist(a, j, d)
            if not r.done:
                snake.reset(a)
    return torque, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths")
    ap.add_argument("--torques", type=float, nargs="+", default=[1.5, 3.0, 6.0])
    ap.add_argument("--out", default="runs/robot")
    args = ap.parse_args()
    paths = [p for p in json.loads(Path(args.paths).read_text()) if p["success"]]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with Pool(len(args.torques)) as pool:
        results = pool.starmap(run, [(t, paths) for t in args.torques])
    summary = {}
    lines = ["| Servo torque | Moves | Done | Failed: torque | collision | drift | settle | Paths without failure |",
             "|---|---|---|---|---|---|---|---|"]
    for torque, rows in results:
        (out / f"moves_{torque:g}Nm.json").write_text(json.dumps(rows))
        causes = Counter(r["cause"] for r in rows)
        failed_paths = {r["shape"] + str(i) for i, r in enumerate(rows) if not r["done"]}
        per_path = Counter()
        for p in paths:
            per_path[p["name"]] += 0
        clean = 0
        k = 0
        for p in paths:
            n = len(p["moves"])
            clean += all(r["done"] for r in rows[k:k + n])
            k += n
        done = causes["ok"]
        summary[f"{torque:g}"] = dict(moves=len(rows), done=done, causes=dict(causes), clean_paths=clean,
                                      paths=len(paths))
        lines.append(f"| {torque:g} N m | {len(rows)} | {done} ({100 * done / len(rows):.1f} %) | "
                     f"{causes['torque']} | {causes['collision']} | {causes['drift']} | {causes['settle']} | "
                     f"{clean}/{len(paths)} |")
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
