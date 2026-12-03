"""Train MaskablePPO on curriculum stage 1 (near shapes) of RubikSnakeEnv.

Each episode starts at the straight stick; the target is a configuration
reached by 1..D random moves that the MuJoCo executor completes. D starts at 1
and grows by one whenever the success rate of the last episodes at the current
D exceeds a threshold (section 4.4 of docs/training-environment.md).

    python train/ppo_masked.py --steps 2000000 --out runs/stage1
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import time
from pathlib import Path

import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from rubiksnake.env import RubikSnakeEnv
from rubiksnake.policy import ChainPolicy, transfer_weights


def max_steps_for(depth: int, kind: str = "near") -> int:
    # near: depth quarter turns; flat/mixed: depth half turns (or 2*depth quarter turns), with room for detours
    if kind == "mix":
        return 200
    return 4 * depth + 10 if kind == "near" else 8 * depth + 20


class Curriculum(BaseCallback):
    def __init__(self, log_path: Path, start_depth=1, max_depth=16, window=500, threshold=0.85, kind="near"):
        super().__init__()
        self.depth = start_depth
        self.kind = kind
        self.max_depth = max_depth
        self.window = window
        self.threshold = threshold
        self.recent = collections.deque(maxlen=window)
        self.log_path = log_path
        self.t0 = time.time()
        self.rows = []

    def _apply(self):
        if self.kind == "named":  # stage 3: depth = how far along an unfolding path episodes start
            self.training_env.env_method("set_curriculum_depth", self.depth)
            return
        self.training_env.env_method("set_target_depth", (1, self.depth))
        self.training_env.env_method("set_max_steps", max_steps_for(self.depth, self.kind))

    def _on_training_start(self):
        self._apply()

    def _on_step(self) -> bool:
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done and (self.kind != "named" or info.get("named")):
                self.recent.append(bool(info.get("success")))
        if len(self.recent) == self.window:
            rate = sum(self.recent) / self.window
            row = {"timesteps": self.num_timesteps, "minutes": round((time.time() - self.t0) / 60, 1),
                   "depth": self.depth, "success_rate": round(rate, 3)}
            self.rows.append(row)
            print(json.dumps(row), flush=True)
            self.recent.clear()
            self.model.save(self.log_path.parent / "model_latest")
            if rate >= self.threshold and self.depth < self.max_depth:
                self.depth += 1
                self._apply()
                self.model.save(self.log_path.parent / f"model_depth{self.depth - 1}")
            with open(self.log_path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(row))
                w.writeheader()
                w.writerows(self.rows)
        return True


class GreedyEval(BaseCallback):
    """Every `every` steps: success of the most likely action (what the tests measure,
    unlike the sampled training episodes) on fixed generated compact targets from the
    stick and on held-out dead ends; also anneals the entropy bonus linearly."""

    def __init__(self, log_path: Path, env_kwargs: dict, dead_ends: list, every: int, total: int,
                 ent_start: float, ent_end: float, n_compact: int = 30):
        super().__init__()
        import numpy as np
        from rubiksnake.shapes import compact_walk
        self.log_path, self.every, self.total = log_path, every, total
        self.ent_start, self.ent_end = ent_start, ent_end
        kw = {k: v for k, v in env_kwargs.items() if k in ("executor", "revisit", "revisit_penalty", "history",
                                                            "history_tokens", "blocked_memory")}
        self.env = RubikSnakeEnv(max_steps=200, **kw)
        rng = np.random.default_rng(800_000)
        self.cases = [("compact", compact_walk(rng, self.env.executor, steps=60), np.zeros(23, dtype=np.int64), 200)
                      for _ in range(n_compact)]
        self.cases += [("dead_end", np.array(e["target"]), np.array(e["start"]), 80) for e in dead_ends]
        self.next, self.rows, self.t0 = 0, [], time.time()

    def _on_step(self) -> bool:
        frac = min(1.0, self.num_timesteps / self.total)
        self.model.ent_coef = self.ent_start + frac * (self.ent_end - self.ent_start)
        if self.num_timesteps >= self.next:
            self.next += self.every
            self.evaluate()
        return True

    def _on_training_end(self):
        self.evaluate()

    def evaluate(self):
        import numpy as np
        res = {}
        for kind, target, start, max_steps in self.cases:
            self.env.max_steps_default = max_steps
            obs, _ = self.env.reset(options={"target": target, "start": start})
            self.env.max_steps = max_steps
            while True:
                a, _ = self.model.predict(obs, action_masks=self.env.action_masks(), deterministic=True)
                obs, _, term, trunc, _ = self.env.step(int(a))
                if term or trunc:
                    break
            res.setdefault(kind, []).append(bool(term))
        row = {"timesteps": self.num_timesteps, "minutes": round((time.time() - self.t0) / 60, 1),
               "ent_coef": round(self.model.ent_coef, 4)}
        row.update({f"greedy_{k}": round(float(np.mean(v)), 3) for k, v in res.items()})
        self.rows.append(row)
        print(json.dumps(row), flush=True)
        with open(self.log_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            w.writeheader()
            w.writerows(self.rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2_000_000)
    ap.add_argument("--envs", type=int, default=4)
    ap.add_argument("--executor", default="mujoco")
    ap.add_argument("--max-depth", type=int, default=16)
    ap.add_argument("--out", default="runs/stage1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--target-kind", default="near", choices=["near", "flat", "mixed", "mix"],
                    help="near = stage 1, flat = stage 2 (depth counts half turns), mixed = mostly flat")
    ap.add_argument("--start-depth", type=int, default=1)
    ap.add_argument("--init", help="continue from this model instead of a fresh network")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--named", help="stage 3: comma-separated named shapes mixed into the targets; the "
                    "curriculum depth then counts moves along the paths in --bank, the generated "
                    "targets keep --start-depth")
    ap.add_argument("--bank", help="paths from make_unfold_bank.py")
    ap.add_argument("--named-share", type=float, default=0.6)
    ap.add_argument("--named-start", type=int, default=2)
    ap.add_argument("--revisit", action="store_true",
                    help="observe which moves lead back to a visited shape, small penalty for revisits")
    ap.add_argument("--revisit-penalty", action="store_true",
                    help="charge the revisit penalty without observing the revisit flags")
    ap.add_argument("--history", type=int, default=0,
                    help="observe the last K move attempts, scattered onto the joints")
    ap.add_argument("--history-tokens", type=int, default=0,
                    help="observe the last K move attempts as a sequence for an attention layer")
    ap.add_argument("--attn-tied", action="store_true",
                    help="attention with one position embedding shared by joint queries and history tokens")
    ap.add_argument("--dead-ends", help="bank from make_deadend_bank.py: start some episodes at dead ends")
    ap.add_argument("--dead-end-share", type=float, default=0.3)
    ap.add_argument("--dead-end-holdout", type=int, default=40, help="dead ends kept out of training for --greedy-eval")
    ap.add_argument("--greedy-eval", type=int, default=0, help="every N steps, log greedy success (greedy.csv)")
    ap.add_argument("--ent-end", type=float, help="anneal the entropy bonus from 0.01 to this value")
    ap.add_argument("--blocked-memory", action="store_true",
                    help="keep the blocked flags of every shape for the whole episode")
    ap.add_argument("--mix", default="near=0.3,flat=0.25,compact=0.3,named=0.15",
                    help="weights of the target kinds for --target-kind mix")
    ap.add_argument("--torch-threads", type=int, default=1,
                    help="the env processes need the cores; more torch threads slow the rollouts down")
    args = ap.parse_args()
    torch.set_num_threads(args.torch_threads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    env_kwargs = {"executor": args.executor, "target_depth": (1, args.start_depth),
                  "target_kind": args.target_kind,
                  "max_steps": max_steps_for(args.start_depth, args.target_kind)}
    env_kwargs.update(revisit=args.revisit, revisit_penalty=args.revisit or args.revisit_penalty,
                      history=args.history, history_tokens=args.history_tokens,
                      blocked_memory=args.blocked_memory)
    holdout = []
    if args.dead_ends:
        import random
        bank = json.load(open(args.dead_ends))
        random.Random(0).shuffle(bank)
        holdout, bank = bank[: args.dead_end_holdout], bank[args.dead_end_holdout:]
        env_kwargs.update(dead_ends=bank, dead_end_share=args.dead_end_share)
    policy_kwargs = {"features_extractor_kwargs": {"channels": 64, "tied_positions": True}} if args.attn_tied else {}
    new_layout = args.revisit or args.history or args.history_tokens
    if args.target_kind == "mix":
        from rubiksnake.shapes import named
        mix = {k: float(v) for k, v in (kv.split("=") for kv in args.mix.split(","))}
        env_kwargs.update(target_mix=mix, named_targets={n: named(n).tolist() for n in ("ball", "cobra", "snowflake")},
                          named_share=0.0, max_steps=200)
    elif args.named:
        from rubiksnake.shapes import named
        names = args.named.split(",")
        bank = json.load(open(args.bank))
        env_kwargs.update(named_targets={n: named(n).tolist() for n in names},
                          start_bank={n: bank[n] for n in names}, named_share=args.named_share,
                          curriculum_depth=args.named_start)
    env = make_vec_env(RubikSnakeEnv, n_envs=args.envs, seed=args.seed, vec_env_cls=SubprocVecEnv,
                       env_kwargs=env_kwargs)
    if args.init and new_layout:
        # The observation may add or drop input channels: start a fresh model and copy
        # the old weights in by channel name, with zero weights for new channels and
        # new layers that add nothing at first, so it starts out behaving like the old
        # network (minus any dropped inputs).
        model = MaskablePPO(ChainPolicy, env, n_steps=512, batch_size=256, n_epochs=4, policy_kwargs=policy_kwargs,
                            learning_rate=args.lr, gamma=0.99, ent_coef=0.01, seed=args.seed, verbose=0)
        transfer_weights(MaskablePPO.load(args.init, device="cpu").policy, model.policy)
    elif args.init:
        model = MaskablePPO.load(args.init, env=env, learning_rate=args.lr, seed=args.seed)
    else:
        model = MaskablePPO(ChainPolicy, env, n_steps=512, batch_size=256, n_epochs=4, policy_kwargs=policy_kwargs,
                            learning_rate=args.lr, gamma=0.99, ent_coef=0.01, seed=args.seed, verbose=0)
    if args.target_kind == "mix":  # no curriculum: log the success rate over all episodes
        cb = Curriculum(out / "curriculum.csv", start_depth=args.start_depth, max_depth=args.start_depth,
                        kind="mix")
    elif args.named:
        cb = Curriculum(out / "curriculum.csv", start_depth=args.named_start, max_depth=args.max_depth,
                        kind="named", threshold=0.9)
    else:
        cb = Curriculum(out / "curriculum.csv", start_depth=args.start_depth, max_depth=args.max_depth,
                        kind=args.target_kind)
    callbacks = [cb]
    if args.greedy_eval or args.ent_end is not None:
        callbacks.append(GreedyEval(out / "greedy.csv", env_kwargs, holdout, args.greedy_eval or 10**12, args.steps,
                                    0.01, 0.01 if args.ent_end is None else args.ent_end))
    t = time.time()
    model.learn(total_timesteps=args.steps, callback=callbacks)
    model.save(out / "model_final")
    json.dump({"steps": args.steps, "seconds": round(time.time() - t), "final_depth": cb.depth,
               "executor": args.executor, "target_kind": args.target_kind, "init": args.init, "revisit": args.revisit,
               "revisit_penalty": args.revisit or args.revisit_penalty, "history": args.history,
               "history_tokens": args.history_tokens, "blocked_memory": args.blocked_memory,
               "attn_tied": args.attn_tied,
               "dead_ends": args.dead_ends, "dead_end_share": args.dead_end_share if args.dead_ends else None,
               "ent_end": args.ent_end,
               "mix": args.mix if args.target_kind == "mix" else None}, open(out / "summary.json", "w"), indent=2)


if __name__ == "__main__":
    main()
