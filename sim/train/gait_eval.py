"""Speed in a given direction: steered full turns or a learned gait (docs/real-tasks.md, section 4.18).

    python train/gait_eval.py --shapes S1 S2 --tables DIR            # full turns from the spin table
    python train/gait_eval.py --shapes S1 S2 --gaits DIR [--joints 2] # several joints at once (gait_table.py)
    python train/gait_eval.py --shapes S1 S2 --model runs/crawl/gait/fast.zip [--sample]
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
from multiprocessing import Pool

import numpy as np

from rubiksnake.gait_env import GaitEnv
from rubiksnake.notation import parse_notation

G = {}


def load_gait(shape, folder, period, joints):
    f = os.path.join(folder, f"{shape}_{period}_{joints}.pkl")
    if not os.path.exists(f):
        from rubiksnake.gait_table import GaitTable
        os.makedirs(folder, exist_ok=True)
        t = GaitTable(parse_notation("" if shape == "stick" else shape), period, joints)
        with open(f, "wb") as h:
            pickle.dump(t, h)
    with open(f, "rb") as h:
        return pickle.load(h)


def episode(job):
    a, shape, e = job
    if "env" not in G:
        import torch
        torch.set_num_threads(1)
        G["env"] = GaitEnv(period=a.period, seconds=a.seconds)
        if a.model:
            from stable_baselines3 import PPO
            G["net"] = PPO.load(a.model, device="cpu")
    env = G["env"]
    if not a.model and shape not in G:
        from rubiksnake.gait_steer import SpinSteer
        from spin_tables import load_table
        G[shape] = SpinSteer(load_gait(shape, a.gaits, a.period, a.joints) if a.gaits else load_table(shape, a.tables), a.depth)
    obs, _ = env.reset(seed=1000 + e, options=dict(angles=parse_notation("" if shape == "stick" else shape)))
    if a.model:
        import torch
        torch.manual_seed(e)
    active = []
    while True:
        act = G["net"].predict(obs, deterministic=not a.sample)[0] if a.model else G[shape].choose(env)
        obs, _, broken, done, info = env.step(act)
        active.append(int((env.last != 0).sum()))
        if broken or done:
            return dict(shape=shape, episode=e, active=float(np.mean(active)), **{k: float(v) for k, v in info.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", nargs="+", required=True)
    ap.add_argument("--tables")
    ap.add_argument("--gaits", help="folder of gait tables (several joints at once)")
    ap.add_argument("--joints", type=int, default=3)
    ap.add_argument("--model")
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--period", type=float, default=0.4)
    ap.add_argument("--seconds", type=float, default=16)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--out")
    a = ap.parse_args()
    for s in a.shapes if a.gaits else ():
        load_gait(s, a.gaits, a.period, a.joints)
    with Pool(4) as p:
        res = p.map(episode, [(a, s, e) for s in a.shapes for e in range(a.episodes)], chunksize=5)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=0)
    for s in a.shapes:
        r = [x for x in res if x["shape"] == s]
        v = [100 * x["along"] for x in r]
        print(f"{s:45s} along {np.mean(v):5.1f} cm/s (slowest {min(v):.1f})  sideways {np.mean([100 * abs(x['side']) for x in r]):.1f}  broken {sum(x['broken'] for x in r):.0f}/{len(r)}  "
              f"jams {np.mean([x['jams'] for x in r]):.1f}  joints turning {np.mean([x['active'] for x in r]):.1f}", flush=True)
