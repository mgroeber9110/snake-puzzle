"""Train a move-by-move crawling policy on the robot (CrawlEnv, docs/real-tasks.md section 4.6).

    python train/ppo_crawl.py --steps 100000 --out runs/crawl/pilot [--envs 4] [--init model.zip]

Writes progress.csv (per rollout: success rate, mean distance at the end, mean episode length), the model
(model.zip) every --save-every steps and at the end.
"""

from __future__ import annotations

import argparse
import csv
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from rubiksnake.crawl_env import CrawlEnv
from rubiksnake.policy import CrawlPolicy


class Log(BaseCallback):
    def __init__(self, path: Path, save_every: int):
        super().__init__()
        self.path = path
        self.save_every = save_every
        self.eps = deque(maxlen=200)
        self.t0 = time.time()
        self.next_save = save_every

    def _on_training_start(self):
        self.f = open(self.path / "progress.csv", "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(["steps", "episodes", "success", "end_distance", "start_distance", "length", "rescue", "wall_s"])

    def _on_step(self):
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if done:
                self.eps.append((info.get("success", False), info.get("distance", 0.0), info.get("rescue", False),
                                 info.get("episode", {}).get("l", 0)))
        if self.num_timesteps >= self.next_save:
            self.model.save(self.path / "model.zip")
            self.next_save += self.save_every
        return True

    def _on_rollout_end(self):
        if not self.eps:
            return
        e = np.array([(s, d, r, l) for s, d, r, l in self.eps], dtype=float)
        row = [self.num_timesteps, len(self.eps), e[:, 0].mean(), e[:, 1].mean(), 0, e[:, 3].mean(), e[:, 2].mean(),
               round(time.time() - self.t0)]
        self.w.writerow(row)
        self.f.flush()
        print(f"{row[0]:7d} steps  success {row[2]:.2f}  end dist {100 * row[3]:5.1f} cm  len {row[5]:5.1f}  "
              f"rescue {row[6]:.2f}  {row[7]} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--envs", type=int, default=4)
    ap.add_argument("--out", default="runs/crawl/pilot")
    ap.add_argument("--init")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--goal-min", type=float, default=0.3)
    ap.add_argument("--goal-max", type=float, default=0.6)
    ap.add_argument("--max-steps", type=int, default=120)
    ap.add_argument("--compact", type=float, default=4.5, help="cells; 0 = no compactness rule")
    ap.add_argument("--start", default="3L2-6R2-9L2", help="start shape (Wolter notation, '' = the stick)")
    ap.add_argument("--save-every", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    kw = dict(goal_dist=(a.goal_min, a.goal_max), max_steps=a.max_steps, compact_cells=a.compact or None, start=a.start)
    from stable_baselines3.common.monitor import Monitor  # noqa: F401  (make_vec_env wraps in Monitor)
    env = make_vec_env(CrawlEnv, n_envs=a.envs, seed=a.seed, vec_env_cls=SubprocVecEnv, env_kwargs=kw,
                       monitor_kwargs={"info_keywords": ("success", "distance", "rescue")})
    if a.init:
        model = MaskablePPO.load(a.init, env=env, learning_rate=a.lr, ent_coef=a.ent, seed=a.seed)
    else:
        model = MaskablePPO(CrawlPolicy, env, n_steps=256, batch_size=256, n_epochs=4, learning_rate=a.lr,
                            gamma=0.98, ent_coef=a.ent, seed=a.seed, verbose=0)
    model.learn(a.steps, callback=Log(out, a.save_every))
    model.save(out / "model.zip")


if __name__ == "__main__":
    main()
