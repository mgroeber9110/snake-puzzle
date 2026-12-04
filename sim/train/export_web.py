"""Export trained policies for the browser (src/policy.js, src/snake5.html).

    python train/export_web.py runs/stage4/model_final.zip:stage4 runs/stage2/model_final.zip:stage2

Writes ../src/models/<name>.json: the actor part of the ChainPolicy (input
layer, dilated residual blocks, per-joint head) as little-endian float32
arrays in base64, plus the observation layout. The value network is left
out: only the actor picks moves. About 0.7 MB per network.

With --vectors, also writes ../test/policy-vectors.json: observations with
the logits SB3 computes for them, and for each network the full most-likely-
action trajectory to a few unseen shapes with the exact (kinematic) executor,
so test/policy.test.js can check that the JavaScript port picks the same moves.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def tensor_entry(t):
    a = t.detach().cpu().numpy().astype("<f4")
    return {"shape": list(a.shape), "data": base64.b64encode(a.tobytes()).decode("ascii")}


def blocked_memory(path) -> bool:
    """True if the run (summary.json next to the model) used RubikSnakeEnv blocked_memory."""
    summary = Path(path).parent / "summary.json"
    return summary.exists() and bool(json.loads(summary.read_text()).get("blocked_memory"))


def export(model, name, source):
    policy = model.policy
    ext = policy.pi_features_extractor
    assert not policy.mlp_extractor.policy_net or len(list(policy.mlp_extractor.policy_net.parameters())) == 0, \
        "expected net_arch pi=[] (features go straight to the per-joint head)"
    blocks = []
    for blk in ext.blocks:
        blocks.append({"dilation": int(blk.conv.dilation[0]),
                       "conv_w": tensor_entry(blk.conv.weight), "conv_b": tensor_entry(blk.conv.bias),
                       "mix_w": tensor_entry(blk.mix.weight[:, :, 0]), "mix_b": tensor_entry(blk.mix.bias)})
    head = policy.action_net.net
    return {
        "format": "rubiksnake-chainpolicy-v1",
        "name": name,
        "source": source,
        "num_joints": ext.num_joints,
        "channels": ext.channels,
        # Per joint, in this order: one-hot(4) for each of `onehot`, then two
        # flags (turn +1, turn -1) for each of `flags`.
        "onehot": ext.keys,
        "flags": ["action_mask"] + ext.flag_keys,
        "blocked_memory": blocked_memory(source),
        "inp_w": tensor_entry(ext.inp.weight[:, :, 0]), "inp_b": tensor_entry(ext.inp.bias),
        "blocks": blocks,
        "head1_w": tensor_entry(head[0].weight), "head1_b": tensor_entry(head[0].bias),
        "head2_w": tensor_entry(head[2].weight), "head2_b": tensor_entry(head[2].bias),
    }


def actor_logits(model, obs):
    import torch
    policy = model.policy
    with torch.no_grad():
        t, _ = policy.obs_to_tensor(obs)
        features = policy.extract_features(t, policy.pi_features_extractor)
        latent = policy.mlp_extractor.forward_actor(features)
        return policy.action_net(latent)[0].numpy()


def obs_json(obs):
    return {k: [int(x) for x in v] for k, v in obs.items()}


def vectors_for(model, name, shapes, rng, blocked_memory=False):
    from rubiksnake.env import RubikSnakeEnv
    env = RubikSnakeEnv(executor="kinematic", max_steps=200, blocked_memory=blocked_memory,
                        revisit="revisit" in model.observation_space.spaces)
    samples, trajectories = [], []
    for shape in shapes:
        target = np.array(shape["angles"])
        obs, _ = env.reset(seed=0, options={"target": target})
        moves, logged = [], 0
        while True:
            logits = actor_logits(model, obs)
            if logged < 3 and rng.random() < 0.3:
                samples.append({"obs": obs_json(obs), "logits": [float(x) for x in logits]})
                logged += 1
            a, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
            obs, _, term, trunc, info = env.step(int(a))
            moves.append([int(a) // 2, 1 - 2 * (int(a) % 2)])
            if term or trunc:
                break
        trajectories.append({"target": shape["notation"], "kind": shape["kind"],
                             "success": bool(term), "moves": moves})
    return {"network": name, "samples": samples, "trajectories": trajectories}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help="path/to/model.zip:name")
    ap.add_argument("--out", default=str(ROOT / "src" / "models"))
    ap.add_argument("--vectors", action="store_true")
    args = ap.parse_args()
    from sb3_contrib import MaskablePPO

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    shapes = json.loads((ROOT / "sim" / "runs" / "unseen" / "shapes.json").read_text())
    # one short shape of each kind keeps the test fast
    picked = {}
    for s in sorted(shapes, key=lambda s: s["distance_from_stick"]):
        picked.setdefault(s["kind"], s)
    rng = np.random.default_rng(0)
    vectors = []
    for spec in args.models:
        path, name = spec.rsplit(":", 1)
        model = MaskablePPO.load(path, device="cpu")
        (out / f"{name}.json").write_text(json.dumps(export(model, name, path)))
        print("wrote", out / f"{name}.json")
        if args.vectors:
            vectors.append(vectors_for(model, name, list(picked.values()), rng, blocked_memory(path)))
    if args.vectors:
        p = ROOT / "test" / "policy-vectors.json"
        p.write_text(json.dumps(vectors))
        print("wrote", p)


if __name__ == "__main__":
    main()
