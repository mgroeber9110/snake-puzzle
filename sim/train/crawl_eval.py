"""Evaluate a move-by-move crawling policy (ppo_crawl.py) on the robot (docs/real-tasks.md, section 4.6).

  --scenario open  goals 50 cm away in random directions, start folded as C (seeded, the same for every model)
  --scenario gap   a wall across the arena at y = 0.45 with a gap of --gap m at a random x; the policy does not see
                   the wall, it gets waypoints: in front of the gap, behind it, then the goal 30 cm behind the wall

    python train/crawl_eval.py runs/crawl/pilot/model.zip --scenario open [--episodes 20] [--sample]
                               [--record ../src/replays/robot-crawl-learned.json]
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np
import torch
from sb3_contrib import MaskablePPO

from rubiksnake.crawl_env import CrawlEnv


def run_episode(env, model, waypoints, tols, sample, max_steps, rng):
    obs, _ = env.reset(seed=int(rng.integers(1 << 30)), options={"goal": waypoints[0]})
    t0 = env.snake.time
    if env.snake.frames is not None:     # the replay starts here, after the robot was put down and turned
        env.snake.frames.clear()
        env.snake.record({"reset": [int(x) for x in env.snake.angles]})
    k = 0
    moves = blocked = 0
    for step in range(max_steps):
        mask = env.action_masks()
        a, _ = model.predict(obs, action_masks=mask, deterministic=not sample)
        obs, r, term, trunc, info = env.step(int(a))
        if env.snake.frames is not None:
            env.snake.record({"move": [int(a) // 2, 1 - 2 * (int(a) % 2)], "done": not info["blocked"],
                              "cause": "blocked" if info["blocked"] else "ok"})
        moves += 1
        blocked += info["blocked"]
        if info["rescue"]:
            return dict(reached=False, waypoints_done=k, moves=moves, blocked=blocked, rescue=True,
                        sim_s=env.snake.time - t0, end_dist=info["distance"])
        if info["distance"] < tols[k]:
            k += 1
            if k == len(waypoints):
                return dict(reached=True, waypoints_done=k, moves=moves, blocked=blocked, rescue=False,
                            sim_s=env.snake.time - t0, end_dist=info["distance"])
            env.goal = waypoints[k]
            env._dist = env.goal_distance()
            obs = env._obs()
    return dict(reached=False, waypoints_done=k, moves=moves, blocked=blocked, rescue=False,
                sim_s=env.snake.time - t0, end_dist=env.goal_distance())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--scenario", default="open", choices=["open", "gap"])
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--gap", type=float, default=0.30)
    ap.add_argument("--sample", action="store_true", help="sample moves instead of the most likely one")
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--compact", type=float, default=4.5, help="cells; 0 = no compactness rule")
    ap.add_argument("--start", default="3L2-6R2-9L2", help="start shape ('' = the stick)")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--record", default=None)
    ap.add_argument("--record-episode", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(2)
    model = MaskablePPO.load(a.model, device="cpu")
    rng = np.random.default_rng(a.seed)
    res = []
    A = 1.0
    for e in range(a.episodes):
        if a.scenario == "open":
            ang = rng.uniform(0, 2 * math.pi)
            wps, tols, obst = [(0.5 * math.cos(ang), 0.5 * math.sin(ang))], [0.1], ()
        else:
            wall_y, t = 0.45, 0.025
            gx = float(rng.uniform(-0.3, 0.3))
            left = (-A, gx - a.gap / 2)
            right = (gx + a.gap / 2, A)
            obst = tuple(((lo + hi) / 2, wall_y, (hi - lo) / 2, t, 0.15) for lo, hi in (left, right))
            goal = (float(rng.uniform(-0.4, 0.4)), wall_y + 0.3)
            wps, tols = [(gx, wall_y - 0.2), (gx, wall_y + 0.2), goal], [0.06, 0.08, 0.1]
        env = CrawlEnv(start=a.start, arena=A, obstacles=obst, compact_cells=a.compact or None, max_steps=10 ** 6)
        rec = a.record and e == a.record_episode
        if rec:
            env.snake.frames = []
            env.snake.frame_every = max(1, int(round(1 / (15 * env.snake.p.timestep))))
        r = run_episode(env, model, wps, tols, a.sample, a.max_steps, rng)
        r["goal"] = list(wps[-1])
        res.append(r)
        if rec:
            s = env.snake
            fr = s.frames
            t00 = fr[0][0]
            for f in fr:
                f[0] = round(f[0] - t00, 4)
            ev = [f[4] for f in fr if len(f) > 4 and "move" in f[4]]
            replay = dict(num_wedges=24, start=[int(x) for x in env.start], tried=[[*x["move"], x["done"]] for x in ev],
                          moves=[x["move"] for x in ev if x["done"]], frames=fr,
                          physics=dict(cell=s.p.length_unit, torque_limit=s.p.torque_limit),
                          goal=[round(x, 4) for x in wps[-1]], goal_tolerance=0.1, arena=A,
                          obstacles=[list(o) for o in obst],
                          meta=dict(policy="learned move by move (" + a.model + ")", task="crawl_to_point",
                                    target_name="Learned crawl" + (", stick" if not a.start else "") + (f" through a {100 * a.gap:.0f} cm gap" if a.scenario == "gap" else ""),
                                    success=bool(r["reached"])))
            json.dump(replay, open(a.record, "w"), separators=(",", ":"))
        print(f"ep {e:2} reached {r['reached']!s:5} waypoints {r['waypoints_done']}/{len(wps)} moves {r['moves']:3} "
              f"blocked {r['blocked']:2} rescue {r['rescue']!s:5} end {100 * r['end_dist']:5.1f} cm  {r['sim_s']:.0f} s", flush=True)
    ok = [r for r in res if r["reached"]]
    print(f"reached {len(ok)}/{len(res)}; mean moves {np.mean([r['moves'] for r in ok]) if ok else 0:.0f}, "
          f"mean time {np.mean([r['sim_s'] for r in ok]) if ok else 0:.0f} s, rescues {sum(r['rescue'] for r in res)}")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
