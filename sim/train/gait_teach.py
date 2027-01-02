"""Start for the gait training: the network imitates steered full turns (rubiksnake/gait_steer.py; section 4.18).

    python train/gait_teach.py --tables DIR --shapes S1 S2 ... [--gaits DIR: several joints at once]
    python train/gait_teach.py --gaits DIR --shapes S1 S2 --steps 60000 --out runs/crawl/gait/start
"""

from __future__ import annotations

import argparse
import time
from multiprocessing import Pool

import numpy as np
import torch
from stable_baselines3 import PPO
from torch.nn import functional as F

from rubiksnake.gait_env import GaitEnv
from rubiksnake.gait_policy import GaitPolicy
from rubiksnake.gait_steer import SpinSteer

from gait_eval import load_gait
from spin_tables import load_table


def collect(job):
    shape, a, steps, seed = job
    env, t = GaitEnv((shape,), timestep=0.002, turning=0.05), SpinSteer(load_gait(shape, a.gaits, 0.4, 3) if a.gaits else load_table(shape, a.tables))
    X, A, n = [], [], 0
    while len(A) < steps:
        obs, _ = env.reset(seed=seed * 1000 + n)
        n += 1
        while True:
            c = t.choose(env)
            X.append(obs), A.append(c)
            obs, _, broken, done, _ = env.step(c)
            if broken or done:
                break
    return np.array(X), np.array(A)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", nargs="+", required=True)
    ap.add_argument("--tables")
    ap.add_argument("--gaits")
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(4)
    t = time.time()
    with Pool(4) as p:
        parts = p.map(collect, [(s, a, a.steps // len(a.shapes) // 4, i) for s in a.shapes for i in range(4)], chunksize=1)
    X, A = torch.as_tensor(np.concatenate([p[0] for p in parts])), torch.as_tensor(np.concatenate([p[1] for p in parts])).long()
    print(len(A), "steps", round(time.time() - t), "s", flush=True)
    model = PPO(GaitPolicy, GaitEnv(a.shapes[:1]), device="cpu", seed=0)
    net = model.policy
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    n, B = len(A), 512
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs * (n // B))
    picks = net.action_net.picks
    for ep in range(a.epochs):
        hit, order = 0, torch.randperm(n)
        for i in range(n // B):
            b = order[i * B:(i + 1) * B]
            logits = net.action_net(net.extract_features(X[b])).view(B, picks, -1)
            # the other picks: none, but with a little chance left for the training to try more
            if a.gaits:
                loss = sum(F.cross_entropy(logits[:, k], A[b][:, k]) for k in range(picks))
            else:
                loss = F.cross_entropy(logits[:, 0], A[b][:, 0]) + 0.3 * sum(F.cross_entropy(logits[:, k], A[b][:, k], label_smoothing=0.1) for k in range(1, picks))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            hit += (logits.argmax(2) == A[b]).all(1).float().mean().item()
        print(f"epoch {ep + 1}  loss {loss.item():.3f}  same choice {hit / (n // B):.3f}  {time.time() - t:.0f} s", flush=True)
    model.save(a.out)
