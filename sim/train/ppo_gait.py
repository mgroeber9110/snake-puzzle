"""Train a fast gait with PPO (docs/real-tasks.md, section 4.18).

    python train/ppo_gait.py --out runs/crawl/gait/a --steps 1000000 --shapes 3L1-6L3-7R1-11L1-12L1 3R2-9R2-12R2 ...
"""

from __future__ import annotations

import argparse
import collections
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv

from rubiksnake.gait_env import GaitEnv
from rubiksnake.gait_policy import GaitPolicy


class Report(BaseCallback):
    def __init__(self, out):
        super().__init__()
        self.out, self.t, self.runs = out, time.time(), collections.deque(maxlen=200)

    def _on_step(self):
        self.runs.extend(i for i in self.locals["infos"] if "along" in i)
        return True

    def _on_rollout_end(self):
        self.n = getattr(self, "n", 0) + 1
        if self.n % 10 == 0 and self.runs:
            m = lambda k: np.mean([r[k] for r in self.runs])
            turning = (self.model.rollout_buffer.actions != 0).sum(-1).mean()
            print(f"{self.num_timesteps} steps  {time.time() - self.t:.0f} s  along {100 * m('along'):.1f} cm/s  sideways {100 * np.mean([abs(r['side']) for r in self.runs]):.1f}  "
                  f"broken {m('broken'):.2f}  jams {m('jams'):.1f}  joints asked to turn {turning:.1f}", flush=True)
            self.model.save(self.out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--shapes", nargs="+", required=True)
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--init", help="model to go on from, e.g. of gait_teach.py")
    ap.add_argument("--picks", type=int, default=3)
    ap.add_argument("--period", type=float, default=0.4)
    ap.add_argument("--timestep", type=float, default=0.002)
    ap.add_argument("--entropy", type=float, default=0.001)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--kl", type=float, default=0.03)
    ap.add_argument("--clip", type=float, default=0.15)
    ap.add_argument("--critic", type=int, default=0, help="first train only the value for that many steps")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    kw = dict(shapes=tuple("" if s == "stick" else s for s in a.shapes), period=a.period, timestep=a.timestep, picks=a.picks, turning=0.05)
    env = SubprocVecEnv([lambda: GaitEnv(**kw) for _ in range(a.envs)])
    torch.set_num_threads(3)
    args = dict(n_steps=256, batch_size=512, n_epochs=3, gamma=0.97, gae_lambda=0.95, ent_coef=a.entropy, learning_rate=a.lr,
                clip_range=a.clip, target_kl=a.kl, max_grad_norm=0.5, seed=a.seed)
    model = PPO.load(a.init, env=env, **args) if a.init else PPO(GaitPolicy, env, device="cpu", **args)
    if a.critic:
        actor = [p for n, p in model.policy.named_parameters() if "value_net" not in n]
        for p in actor:
            p.requires_grad_(False)
        model.learn(a.critic, callback=Report(a.out))
        for p in actor:
            p.requires_grad_(True)
    model.learn(a.steps, callback=Report(a.out))
    model.save(a.out)


if __name__ == "__main__":
    main()
