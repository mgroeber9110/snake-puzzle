"""Gap test for the learned crawlers (docs/real-tasks.md, section 4.8). Same seeded walls and headings for every model.

The wall is 30 cm high and stands 45 cm beyond the centre of the robot, the gap up to 30 cm to the side.

    python train/gap_eval.py MODEL [--sense all] [--gap 0.3] [--episodes 40] [--sample] [--start "" --compact 0]
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from sb3_contrib import MaskablePPO

from rubiksnake.crawl_env import C_SHAPE, CrawlEnv
from rubiksnake.mjcf import robot_physics
from rubiksnake.notation import to_notation
from rubiksnake.shapes import gyration


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--sense", choices=["none", "load", "all"], help="must fit the model")
    ap.add_argument("--gap", type=float, default=0.3)
    ap.add_argument("--gap-side", type=float, nargs=2, default=(0.0, 0.3), help="m; how far to the side the gap is")
    ap.add_argument("--map-error", type=float, default=0.0, help="m; the waypoints miss the gap sideways by up to this")
    ap.add_argument("--blindfold", action="store_true", help="feed zeros instead of the sensor readings")
    ap.add_argument("--nav", choices=["given", "goal", "map"], default="given",
                    help="given: waypoints at the gap; goal: only the goal; map: planner on the robot's own echo map")
    ap.add_argument("--scan", action="store_true", help="echo map in the observation (must fit the model)")
    ap.add_argument("--open", action="store_true", help="no wall: goals --goal-dist from the centre of the robot")
    ap.add_argument("--look-ahead", type=float, help="m; show goals farther away as a point this far ahead")
    ap.add_argument("--goal-dist", type=float, default=0.5)
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--first", type=int, default=0, help="number of the first episode (to split a run)")
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--start", default=C_SHAPE)
    ap.add_argument("--compact", type=float, default=4.5)
    ap.add_argument("--physics", default="{}", help='JSON, e.g. {"torque_limit": 0.7} (open floor only)')
    ap.add_argument("--record", help="write the first successful episode as a snake6 replay")
    ap.add_argument("--out")
    a = ap.parse_args()
    torch.set_num_threads(1)
    model = MaskablePPO.load(a.model, device="cpu")
    phys = json.loads(a.physics)
    assert a.open or not phys, "--physics needs --open"
    env = CrawlEnv(physics=robot_physics(arena=1.3, **phys) if phys else None, start=a.start, compact_cells=a.compact or None, max_steps=a.max_steps, arena=1.3, sense=a.sense,
                   goal_dist=(a.goal_dist, a.goal_dist), gap=None if a.open else (a.gap, a.gap), gap_distance=(0.45, 0.45),
                   map_error=a.map_error, nav=a.nav, scan=a.scan, gap_side=tuple(a.gap_side), look_ahead=a.look_ahead)
    s = env.snake
    res = []
    recorded = False
    for e in range(a.first, a.first + a.episodes):
        torch.manual_seed(e)
        obs, _ = env.reset(seed=100_000 + e)
        goal = env.waypoints[-1]
        if a.record and not recorded:
            s.frames = []
            s.frame_every = max(1, int(round(1 / (15 * s.p.timestep))))
            s.record({"reset": [int(x) for x in s.angles]})
        t0, c0, blocked, crossing, moves = s.time, env.com(), 0, None, []
        gyr = [gyration(s.angles)]
        while True:
            y0 = env.com()
            if a.blindfold:
                obs["sense"] = obs["sense"] * 0
                env.snake.on_sample = None
                if env.echoes is not None:
                    env.echoes.clear()
                    if a.scan:
                        obs["scan"] = env.echoes.scan(env.com(), 0.0)
            act, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=not a.sample)
            obs, _, term, trunc, info = env.step(int(act))
            c = env.com()
            if env.wall and y0[1] < env.wall[1] <= c[1]:
                crossing = float(y0[0] + (c[0] - y0[0]) * (env.wall[1] - y0[1]) / (c[1] - y0[1]) - env.wall[0])
            blocked += info["blocked"]
            gyr.append(gyration(s.angles))
            moves.append([int(act) // 2, 1 - 2 * (int(act) % 2), not info["blocked"]])
            if s.frames is not None:
                s.record({"move": moves[-1][:2], "done": moves[-1][2], "cause": "blocked" if info["blocked"] else "ok"})
            if term or trunc:
                break
        r = dict(episode=e, reached=bool(info["success"]), waypoints_left=int(info["waypoints_left"]), moves=len(moves),
                 blocked=int(blocked), lost_shape=bool(info["rescue"]), sim_s=round(s.time - t0, 1),
                 start_dist=round(float(np.hypot(c0[0] - goal[0], c0[1] - goal[1])), 3),
                 travelled=round(float(np.hypot(*(env.com() - c0)[:2])), 3), crossing=crossing,
                 gyration=round(float(np.mean(gyr)), 2), end_shape=to_notation(s.angles), joints=[m[0] for m in moves])
        res.append(r)
        if s.frames is not None:
            if r["reached"]:
                fr, t00 = s.frames, s.frames[0][0]
                for f in fr:
                    f[0] = round(f[0] - t00, 4)
                gx, wy, w = env.wall or (0, 0, 0)
                walls = [[gx + sg * (w / 2 + 1.2), wy, 1.2, 0.025, 0.3] for sg in (-1, 1)] if env.wall else []
                json.dump(dict(num_wedges=24, start=[int(x) for x in env.start], tried=moves, moves=[m[:2] for m in moves if m[2]],
                               frames=fr, physics=dict(cell=s.p.length_unit, torque_limit=s.p.torque_limit),
                               goal=[round(x, 4) for x in goal], goal_tolerance=env.tol, arena=1.3, obstacles=walls,
                               meta=dict(policy=f"learned, sensors: {a.sense}", task="crawl_to_point", success=True,
                                         target_name=f"Learned crawl from {to_notation(env.start) or 'the stick'}" if a.open else
                                         f"Through a {100 * a.gap:.0f} cm gap with sensors")),
                          open(a.record, "w"), separators=(",", ":"))
                recorded = True
            s.frames = None
    if a.out:
        json.dump(res, open(a.out, "w"), indent=0)
    ok = [r for r in res if r["reached"]]
    m = lambda k: np.mean([r[k] for r in ok]) if ok else float("nan")
    print(f"{a.model} sense={a.sense} nav={a.nav}{'+scan' if a.scan else ''} {f'gap side {a.gap_side} ' if tuple(a.gap_side) != (0.0, 0.3) else ''}{f'open {a.goal_dist} m' if a.open else f'gap {a.gap}'} {'sampled' if a.sample else 'most likely'}"
          f"{f' map error {a.map_error}' if a.map_error else ''}{' blindfold' if a.blindfold else ''}: "
          f"reached {len(ok)}/{len(res)}  waypoints left when failing {np.bincount([r['waypoints_left'] for r in res if not r['reached']], minlength=4)[1:].tolist()}  "
          f"moves {m('moves'):.0f}  time {m('sim_s'):.0f} s  speed {100 * np.mean([r['travelled'] / r['sim_s'] for r in ok]) if ok else 0:.1f} cm/s  "
          f"blocked/run {np.mean([r['blocked'] for r in res]):.1f}  lost shape {sum(r['lost_shape'] for r in res)}  "
          f"crossings outside the gap {sum(r['crossing'] is not None and abs(r['crossing']) > a.gap / 2 for r in res)}")


if __name__ == "__main__":
    main()
