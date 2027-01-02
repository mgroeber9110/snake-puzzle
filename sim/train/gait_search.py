"""Probe: can the robot on the floor move itself across it? (docs/real-tasks.md, section 3)

Repeats short move cycles on `PhysicalSnake` (physics v2, 1.5 N m servos) from the stick and measures how far
the centre of mass travels. Three hand-picked cycles plus random ones of 2-4 moves, 4 cycles each; the best
three are run again for 20 cycles to see whether the motion is directed or only wobble.
Takes about 2 minutes on 4 cores.

    python train/gait_search.py [--random 160] [--seed 0] [--out runs/gaits/search.json]
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from rubiksnake.robot import PhysicalSnake


def com(s: PhysicalSnake) -> np.ndarray:
    w = s.model.body_mass[s.wedge_body]
    return (s.data.xipos[s.wedge_body] * w[:, None]).sum(0) / w.sum()


def run(s: PhysicalSnake, seq, cycles: int, start=None):
    s.reset(start if start is not None else [0] * s.num_joints)
    pts = [com(s)[:2]]
    ok = n = 0
    t0 = s.time
    for _ in range(cycles):
        for j, dr in seq:
            ok += s.move(j, dr).done
            n += 1
        pts.append(com(s)[:2])
    pts = np.array(pts)
    net = float(np.linalg.norm(pts[-1] - pts[0]))
    path = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
    return dict(seq=[list(x) for x in seq], cycles=cycles, net_m=net, straightness=net / max(path, 1e-9),
                moves_ok=ok, moves=n, sim_s=s.time - t0, speed_cm_s=100 * net / (s.time - t0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--random", type=int, default=160)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/gaits/search.json")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    s = PhysicalSnake()
    cands = [[(7, 1), (15, -1)], [(5, 1), (17, 1), (5, -1), (17, -1)], [(7, 1)] * 4]
    for _ in range(a.random):
        L = int(rng.integers(2, 5))
        cands.append([(int(rng.integers(0, s.num_joints)), int(rng.choice([-1, 1]))) for _ in range(L)])
    t = time.time()
    res = [r for r in (run(s, seq, 4) for seq in cands) if r["moves_ok"] == r["moves"]]
    res.sort(key=lambda r: -r["speed_cm_s"])
    for r in res[:8]:
        print(f"{r['speed_cm_s']:5.2f} cm/s  net {100 * r['net_m']:5.1f} cm  straight {r['straightness']:.2f}  {r['seq']}")
    print(f"cycles with every move done: {len(res)} of {len(cands)}")
    long = [run(s, r["seq"], 20) for r in res[:3]]
    for r in long:
        print(f"20 cycles {r['seq']}: {100 * r['net_m']:.1f} cm in {r['sim_s']:.0f} s "
              f"({r['speed_cm_s']:.2f} cm/s), straightness {r['straightness']:.2f}, {r['moves_ok']}/{r['moves']} moves")
    with open(a.out, "w") as f:
        json.dump(dict(short=res, long=long, wall_s=time.time() - t), f, indent=1)


if __name__ == "__main__":
    main()
