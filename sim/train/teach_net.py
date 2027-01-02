"""Train the spin network on the planner's examples (docs/real-tasks.md, section 4.13).

    python train/teach_net.py /tmp/d*.npz --out runs/shapes/teach/one.pt [--init net.pt] [--epochs 8]

--errors: the measurement the network gets is wrong by up to 1.5 times the "strong" errors of errors.py, new for every example
(for the position see teach_data.py --errors).
Holds back the last 5 % of every file (whole plans, so no neighbours of training examples) and prints for them how
often the network's first choice is the planner's (and among its first 3), and how often its first choice would touch a wall.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from rubiksnake.errors import LEVELS
from rubiksnake.imitate import SpinNet, load_net, spin_mask, turn_measurement


def wrong(meas, scale=1.5):
    """meas (B, spins, 5 + RAYS) as a robot with errors would have measured it (as errors.Robot.measured), size drawn per row."""
    p, h = LEVELS["strong"].measure
    B, n, rays = meas.shape[0], meas.shape[1], meas.shape[2] - 5
    size = scale * torch.rand(B, 1, 1)
    shift, edge, turn = p * size * torch.randn(B, n, 2), p * size * torch.randn(B, n, 2), h * size[..., 0] * torch.randn(B, n)
    a = torch.arange(rays) * 2 * math.pi / rays
    c, s, cos, sin = torch.cos(turn), torch.sin(turn), meas[..., 2], meas[..., 3]
    out = torch.cat([meas[..., :2] + shift, (cos * c - sin * s)[..., None], (sin * c + cos * s)[..., None], meas[..., 4:5],
                     meas[..., 5:] + edge @ torch.stack([torch.cos(a), torch.sin(a)])], -1)
    return torch.where(meas[..., 4:5] > 0, out, meas)


class Data:
    def __init__(self, files, errors=False):
        self.errors = errors
        parts = [np.load(f) for f in files]
        self.kinds, off = [], 0
        keys = ("shape", "rest", "rel", "dist", "maps", "act", "clear")
        cols, val = {k: [] for k in keys}, []
        J, R = parts[0]["angles"].shape[1], max(p["chain"].shape[1] for p in parts)
        chain, effect, angles = [], [], []
        for p in parts:
            pad = lambda a: np.concatenate([a, np.zeros((a.shape[0], R - a.shape[1], *a.shape[2:]), a.dtype)], 1)
            chain.append(pad(p["chain"])); effect.append(pad(p["effect"])); angles.append(p["angles"])
            for k in keys:
                cols[k].append(p[k] + off if k == "shape" else p[k])
            n = len(p["act"])
            val.append(np.arange(n) >= int(0.95 * n))
            off += len(p["angles"])
        t = torch.as_tensor
        self.c = {k: t(np.concatenate(v)) for k, v in cols.items()}
        self.val = np.concatenate(val)
        self.chain, self.effect, self.angles = t(np.concatenate(chain)), t(np.concatenate(effect)), t(np.concatenate(angles)).long()
        self.mask = t(np.array([spin_mask(a) for a in self.angles.numpy()]))
        self.J = J

    def batch(self, idx):
        c = {k: v[idx] for k, v in self.c.items()}
        s, k, h = c["shape"].long(), c["rest"].long(), c["rel"]
        geo = self.chain[s, k].clone()
        meas = self.effect[s, k]
        eff = meas[..., :5].clone()
        cs, sn = torch.cos(h)[:, None], torch.sin(h)[:, None]
        for a in (geo[:, :, 0:2], geo[:, :, 3:5], eff[:, :, 0:2]):
            x, y = a[..., 0].clone(), a[..., 1].clone()
            a[..., 0], a[..., 1] = cs * x - sn * y, sn * x + cs * y
        if self.errors:
            meas = wrong(meas)
        geo[:, :, :3] /= 0.1
        eff[:, :, :2] /= 0.1
        b = len(idx)
        inp = (geo, self.angles[s], self.mask[s], torch.zeros(b, self.J, 2), c["dist"], c["maps"].float() / 255,
               turn_measurement(meas, h) if meas.shape[-1] > 5 else None)
        return inp, c["act"].long(), c["clear"], eff


def evaluate(net, data, idx):
    hit = top3 = touch = n = 0
    ce = 0.0
    net.eval()
    with torch.no_grad():
        for i in range(0, len(idx), 1024):
            inp, act, clear, _ = data.batch(idx[i:i + 1024])
            s, _, _ = net(*inp)
            ce += F.cross_entropy(s, act, reduction="sum").item()
            best = s.argmax(1)
            hit += (best == act).sum().item()
            top3 += (s.topk(3, 1).indices == act[:, None]).any(1).sum().item()
            touch += (clear.gather(1, best[:, None])[:, 0] != 1).sum().item()
            n += len(act)
    net.train()
    return f"held back: loss {ce / n:.3f}  first choice {hit / n:.2f}  first three {top3 / n:.2f}  touches or fails {touch / n:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--init")
    ap.add_argument("--measured", action="store_true", help="the measurement of the shape as an input")
    ap.add_argument("--errors", action="store_true")
    ap.add_argument("--epochs", type=float, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    data = Data(a.files, a.errors)
    train, val = np.flatnonzero(~data.val), torch.as_tensor(np.flatnonzero(data.val))
    net = load_net(a.init) if a.init else SpinNet(measured=a.measured)
    print(f"{len(train)} examples, {len(val)} held back, {sum(p.numel() for p in net.parameters())} weights", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = int(a.epochs * len(train) / a.batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, i / 300) * 0.5 * (1 + math.cos(math.pi * min(1, i / steps))) + 0.01)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    rng, t = np.random.default_rng(a.seed), time.time()
    for i in range(steps):
        idx = torch.as_tensor(np.sort(rng.choice(train, a.batch)))
        inp, act, clear, eff = data.batch(idx)
        s, cl, ef = net(*inp)
        known = clear != 2
        loss = F.cross_entropy(s, act) \
            + 0.5 * F.binary_cross_entropy_with_logits(cl[known], clear[known].float()) \
            + 0.5 * ((ef.reshape(len(idx), -1, 4) - eff[:, :, :4])[eff[:, :, 4] > 0] ** 2).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if (i + 1) % max(1, steps // 12) == 0:
            print(f"{i + 1}/{steps}  {time.time() - t:.0f} s  {evaluate(net, data, val[:8000])}", flush=True)
            torch.save(net.state_dict(), a.out)
    print(evaluate(net, data, val))
    torch.save(net.state_dict(), a.out)


if __name__ == "__main__":
    main()
