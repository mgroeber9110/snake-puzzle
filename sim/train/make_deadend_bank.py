"""Collect dead ends of a trained network for a targeted curriculum.

    python train/make_deadend_bank.py runs/history/blockmem/model_final.zip --targets 2000 --out runs/deadends/bank.json

Generated compact targets (training distribution, other seeds than the test sets)
are tried from the stick with the most likely action. When the network fails, the
shapes of its final loop are dead ends: each is kept as a start for that target if
a sampled attempt from there reaches the target (so it is solvable and the
network can learn a way out). Writes a list of {"target", "start", "distance"}.
"""

from __future__ import annotations

import argparse
import json
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np


def work(seed, model_path, blocked_memory, tries):
    import torch
    from sb3_contrib import MaskablePPO

    from rubiksnake.env import RubikSnakeEnv, obs_kwargs
    from rubiksnake.shapes import compact_walk
    torch.set_num_threads(1)
    model = MaskablePPO.load(model_path, device="cpu")
    env = RubikSnakeEnv(executor="mujoco", max_steps=150, blocked_memory=blocked_memory,
                        **obs_kwargs(model.observation_space))
    rng = np.random.default_rng(900_000 + seed)
    target = compact_walk(rng, env.executor, steps=60)

    def run(start, deterministic, seed):
        obs, _ = env.reset(seed=seed, options={"target": target, "start": start})
        states = []
        while True:
            a, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=deterministic)
            obs, _, term, trunc, _ = env.step(int(a))
            states.append(env.angles.copy())
            if term or trunc:
                return bool(term), states

    ok, states = run(np.zeros(23, dtype=np.int64), True, 0)
    if ok:
        return []
    out, seen = [], set()
    for s in states[-12:]:                 # the final loop
        key = s.tobytes()
        if key in seen or env.is_success(s):
            continue
        seen.add(key)
        if any(run(s, False, k)[0] for k in range(tries)):
            out.append({"target": target.tolist(), "start": s.tolist(),
                        "distance": int(env.distance(s))})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--targets", type=int, default=2000)
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--out", default="runs/deadends/bank.json")
    args = ap.parse_args()
    summary = Path(args.model).parent / "summary.json"
    bm = summary.exists() and bool(json.loads(summary.read_text()).get("blocked_memory"))
    with Pool(4) as pool:
        res = pool.map(partial(work, model_path=args.model, blocked_memory=bm, tries=args.tries),
                       range(args.targets), chunksize=4)
    bank = [e for r in res for e in r]
    failed = sum(1 for r in res if r)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(bank))
    print(f"{args.targets} targets, greedy failed on {failed} with solvable loop states, {len(bank)} dead ends, "
          f"mean distance {np.mean([e['distance'] for e in bank]):.1f}")


if __name__ == "__main__":
    main()
