"""Step 4 of docs/continuous-control.md: the planner on the robot lying free on the floor.

The network (default runs/deadend) runs with the RobotExecutor: every move it picks is carried out by the
scripted controller on the robot (mjcf.robot_physics, 1.5 N m servos); a move that fails physically counts as
blocked, as a collision does in training. Shapes: runs/deadend/eval/shapes.json (139) plus Ball, Cobra,
Snowflake. Most likely action, 200 steps; for shapes not reached, up to --samples sampled attempts (T=1).
The motion of the named shapes is recorded for the browser (src/replays/robot-<name>.json).

    PYTHONPATH=. python train/robot_eval.py --model runs/deadend/model_final.zip --out runs/robot
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

NAMED = ["ball", "cobra", "snowflake"]
REPLAYS = Path(__file__).resolve().parents[2] / "src" / "replays"


def shapes():
    from rubiksnake.notation import parse_notation, to_notation
    out = [dict(name=n, notation=json.loads((REPLAYS / f"{n}.json").read_text())["meta"]["target"]) for n in NAMED]
    for s in out:
        s["angles"] = [int(x) for x in parse_notation(s["notation"])]
    for i, s in enumerate(json.loads(Path("runs/deadend/eval/shapes.json").read_text())):
        out.append(dict(name=f"{s['kind']}_{i:03d}", notation=s["notation"], angles=s["angles"]))
    return out


def run_shape(shape, model_path, samples, torque, record, max_drift=0.1, replays=True):
    import torch
    from sb3_contrib import MaskablePPO

    from rubiksnake.env import RubikSnakeEnv
    from rubiksnake.mjcf import robot_physics
    torch.set_num_threads(1)
    torch.manual_seed(0)
    model = MaskablePPO.load(model_path)
    env = RubikSnakeEnv(executor="robot", physics=robot_physics(torque_limit=torque, max_drift=max_drift), max_steps=200,
                        revisit=True, blocked_memory=True)
    ex = env.executor
    target = np.array(shape["angles"])
    attempts = []
    for k in range(1 + samples):
        if k > 0 and attempts[0]["success"]:
            break
        ex.log.clear()
        if record and k == 0:
            ex.snake.frames = []
        rescues0, through0 = ex.rescues, ex.through_blocked
        obs, _ = env.reset(seed=k, options={"target": target})
        d0 = env.distance()
        moves = []
        while True:
            a, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=(k == 0))
            obs, _, term, trunc, info = env.step(int(a))
            moves.append([int(a) // 2, 1 - 2 * (int(a) % 2), not info["blocked"]])
            if term or trunc:
                break
        causes = Counter(e["cause"] for e in ex.log if not e["done"])
        att = dict(success=bool(term), steps=len(moves), distance=int(d0), closest=None,
                   blocked=int(sum(not m[2] for m in moves)),
                   blocked_exact=int(sum(1 for e in ex.log if not e["done"] and e["exact_free"] is False)),
                   blocked_physical=int(sum(1 for e in ex.log if not e["done"] and e["exact_free"])),
                   causes=dict(causes), rescues=ex.rescues - rescues0, through_blocked=ex.through_blocked - through0,
                   sim_time=round(ex.snake.time, 1), moves=moves)
        if record and k == 0:
            att["frames"] = ex.snake.frames
            ex.snake.frames = None
        attempts.append(att)
    return attempts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/deadend/model_final.zip")
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--torque", type=float, default=1.5)
    ap.add_argument("--out", default="runs/robot")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-drift", type=float, default=0.1, help="rad another joint may give way during a move")
    ap.add_argument("--no-replays", action="store_true", help="do not write src/replays/robot-*.json")
    args = ap.parse_args()
    todo = shapes()[: args.limit or None]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with Pool(4) as pool:
        res = pool.starmap(run_shape, [(s, args.model, args.samples, args.torque, s["name"] in NAMED and not args.no_replays, args.max_drift)
                            for s in todo],
                           chunksize=1)
    report = []
    for s, atts in zip(todo, res):
        det = atts[0]
        if "frames" in det:
            replay = {"num_wedges": 24, "start": [0] * 23, "moves": [m[:2] for m in det["moves"] if m[2]],
                      "tried": det["moves"], "frames": det.pop("frames"),
                      "physics": {"cell": 0.04, "torque_limit": args.torque},
                      "meta": {"policy": Path(args.model).parent.name, "task": "reach_shape",
                               "target": s["notation"], "target_name": s["name"], "executor": "robot",
                               "success": det["success"]}}
            (REPLAYS / f"robot-{s['name']}.json").write_text(json.dumps(replay, separators=(",", ":")))
        report.append(dict(name=s["name"], notation=s["notation"],
                           attempts=[{k: v for k, v in a.items() if k != "moves"} for a in atts]))
    (out / "planner_eval.json").write_text(json.dumps(report, indent=0))
    kinds = list(dict.fromkeys(r["name"].rsplit("_", 1)[0] for r in report))
    lines = [f"| Shapes | Count | Reached (most likely action) | Reached (best of 1+{args.samples}) | Moves / distance | "
             "Blocked per run: geometry / physics | Physical failures | Rescues |", "|---|---|---|---|---|---|---|---|"]
    for kind in kinds:
        rows = [r for r in report if r["name"].rsplit("_", 1)[0] == kind]
        det = [r["attempts"][0] for r in rows]
        best = sum(any(a["success"] for a in r["attempts"]) for r in rows)
        ok = [a for a in det if a["success"]]
        ratio = f"{np.mean([a['steps'] / a['distance'] for a in ok]):.2f}" if ok else "-"
        causes = Counter()
        for a in det:
            causes.update(a["causes"])
        lines.append(f"| {kind} | {len(rows)} | {len(ok)}/{len(rows)} | {best}/{len(rows)} | {ratio} | "
                     f"{np.mean([a['blocked_exact'] for a in det]):.1f} / {np.mean([a['blocked_physical'] for a in det]):.2f} | "
                     f"{dict((k, v) for k, v in causes.items() if k != 'collision' or True)} | "
                     f"{sum(a['rescues'] for a in det)} |")
    through = sum(a["through_blocked"] for r in report for a in r["attempts"])
    lines.append("")
    lines.append(f"Moves done on the robot although the exact sweep blocks them: {through}. {time.time() - t0:.0f} s.")
    (out / "planner_eval.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
