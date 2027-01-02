"""Do the crawling cycles survive a robot that differs from the model? (docs/real-tasks.md, section 4)

Runs the three best cycles of gait_search.py for 8 cycles from the stick while one physics value changes:
floor friction, wedge mass, servo stall torque, servo stiffness, contact stiffness. Prints speed, straightness
and failed moves per setting. About one minute.

    python train/gait_robustness.py [--cycles 8] [--out runs/gaits/robustness.json]
"""

from __future__ import annotations

import argparse
import json

from rubiksnake.mjcf import robot_physics
from rubiksnake.robot import PhysicalSnake

from gait_search import run

GAITS = [[(7, 1), (15, -1)], [(16, 1), (6, -1)], [(5, -1), (21, 1), (11, 1)]]
SWEEP = {
    "floor_friction": [0.3, 0.5, 0.8, 1.0],
    "wedge_mass": [0.035, 0.05, 0.07],
    "torque_limit": [1.0, 1.5, 2.5],
    "kp": [15.0, 30.0, 100.0],
    "solref": [(0.002, 1.0), (0.004, 1.0), (0.008, 1.0)],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycles", type=int, default=8)
    ap.add_argument("--out", default="runs/gaits/robustness.json")
    a = ap.parse_args()
    rows = []
    for key, values in SWEEP.items():
        for v in values:
            s = PhysicalSnake(physics=robot_physics(**{key: v}))
            for g in GAITS:
                r = run(s, g, a.cycles)
                r.update(param=key, value=v)
                rows.append(r)
                print(f"{key:15} {str(v):12} {str(g):28} {r['speed_cm_s']:5.2f} cm/s  net {100 * r['net_m']:5.1f} cm  "
                      f"straight {r['straightness']:.2f}  moves {r['moves_ok']}/{r['moves']}", flush=True)
    with open(a.out, "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
