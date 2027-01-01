"""A network that picks spins, taught by the planner of spins.py (docs/real-tasks.md, section 4.13).

Input, all in a frame with the centre of mass as origin and the goal along +x: per joint its position, hinge axis,
angle and whether it can spin; the distance to the goal; and two square
patches of the map the robot has (clearance to the nearest wall it knows of): 2 x 2 m coarse, 0.8 x 0.8 m fine.
It is never told the spin table: what a spin does and which floor it sweeps has to be learned from the chain
(two extra outputs are trained on that, not used when driving). Output: one score per joint and direction.

`SpinNet(measured=True)` (section 4.14) also gets a short measurement of the shape: every spin done once from every
side it can lie on, seen from above. Per spin: does it work, where the centre goes, how far the robot turns,
and how far the swept floor reaches in 8 directions.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from .spins import can_spin

PATCH = 40
SCALES = (0.05, 0.02)
_ax = (np.arange(PATCH) + 0.5) - PATCH / 2
GRID = np.stack([np.stack(np.meshgrid(_ax * c, _ax * c, indexing="ij"), -1) for c in SCALES])     # (2, P, P, 2) x ahead, y left


def rotation(h):
    c, s = math.cos(h), math.sin(h)
    return np.array([[c, -s], [s, c]])


def patches(clear, pos, h):
    """uint8 (2, P, P): clearance from -0.1 to 0.3 m around pos, x axis along the heading h."""
    d = clear.at(GRID @ rotation(h).T + np.asarray(pos))
    return np.round(np.clip((d + 0.1) / 0.4, 0, 1) * 255).astype(np.uint8)


def spin_mask(angles):
    return np.array([[can_spin(angles, j, d) for d in (1, -1)] for j in range(len(angles))])


def joint_features(chain, h):
    """chain (joints, 6) in the world frame -> frame with x along h; positions in units of 10 cm."""
    R = rotation(-h)
    out = chain.copy()
    out[:, :2] = chain[:, :2] @ R.T
    out[:, 3:5] = chain[:, 3:5] @ R.T
    out[:, :3] /= 0.1
    return out.astype(np.float32)


RAYS = 24          # directions in which the reach of a swept patch is stored
MEASURED = 5 + 8   # per spin: dx, dy (10 cm), cos, sin of the turn, works; reach (10 cm) in 8 directions of the goal frame


def measurement(table):
    """(rests, 2 * joints, 5 + RAYS) in the frame of the table: effect of every spin (m, rad as cos and sin, 1 = works)
    and the reach of its swept floor in RAYS directions (m). Spins that fail or go nowhere are all zero."""
    a = np.arange(RAYS) * 2 * math.pi / RAYS
    u = np.stack([np.cos(a), np.sin(a)])
    out = np.zeros((len(table.rests), 2 * len(table.angles), 5 + RAYS), np.float32)
    for k, spins in enumerate(table.spins):
        for sp in spins:
            i = 2 * sp["joint"] + (1 - sp["dir"]) // 2
            out[k, i, :5] = (*sp["path"][-1], math.cos(sp["turn"]), math.sin(sp["turn"]), 1)
            out[k, i, 5:] = (sp["swept"] @ u).max(0)
    return out


def turn_measurement(m, h):
    """m (B, 2 * joints, 5 + RAYS) at heading h (B,) relative to the goal direction -> (B, 2 * joints, MEASURED)."""
    c, s = torch.cos(h)[:, None], torch.sin(h)[:, None]
    dx, dy = m[..., 0], m[..., 1]
    d = torch.stack([c * dx - s * dy, s * dx + c * dy], -1) / 0.1
    step = 2 * math.pi / RAYS                                        # direction b in the goal frame = b - h in the table frame
    at = ((torch.arange(8) * 2 * math.pi / 8)[None] - h[:, None]) / step
    lo = torch.floor(at)
    w = (at - lo)[:, None]
    lo = lo.long() % RAYS
    n = m.shape[1]
    pick = lambda i: m[..., 5:].gather(2, i[:, None].expand(-1, n, -1))
    return torch.cat([d, m[..., 2:5], (pick(lo) * (1 - w) + pick((lo + 1) % RAYS) * w) / 0.1], -1)


class _Block(nn.Module):
    def __init__(self, c, dil):
        super().__init__()
        self.a = nn.Conv1d(c, c, 3, padding=dil, dilation=dil)
        self.b = nn.Conv1d(c, c, 1)
        self.n = nn.GroupNorm(1, c)

    def forward(self, x):
        return x + self.b(torch.relu(self.a(torch.relu(self.n(x)))))


class SpinNet(nn.Module):
    def __init__(self, c: int = 96, measured: bool = False):
        super().__init__()
        self.measured = measured
        self.maps = nn.Sequential(nn.Conv2d(2, 24, 5, 2, 2), nn.ReLU(), nn.Conv2d(24, 48, 3, 2, 1), nn.ReLU(),
                                  nn.Conv2d(48, 64, 3, 2, 1), nn.ReLU(), nn.Flatten(), nn.Linear(64 * 25, 192), nn.ReLU())
        self.inp = nn.Conv1d(6 + 4 + 2 + 2 + 1 + 3 + (2 * MEASURED if measured else 0), c, 1)         # last 3: clearance at the joint, in front, behind
        self.shape = nn.Sequential(*[_Block(c, d) for d in (1, 2, 4, 8, 1, 2, 4, 8)])
        self.effect = nn.Conv1d(c, 8, 1)                          # per direction: dx, dy (10 cm), cos, sin of the turn
        self.mix = nn.Conv1d(c + 192, 2 * c, 1)
        self.body = nn.Sequential(*[_Block(2 * c, d) for d in (1, 4)])
        self.score = nn.Sequential(nn.ReLU(), nn.Conv1d(2 * c, 2 * c, 1), nn.ReLU(), nn.Conv1d(2 * c, 2, 1))
        self.clear = nn.Sequential(nn.ReLU(), nn.Conv1d(2 * c, c, 1), nn.ReLU(), nn.Conv1d(c, 2, 1))

    def forward(self, geo, angles, mask, blocked, dist, maps, meas=None):
        """geo (B, J, 6), angles (B, J) int, mask and blocked (B, J, 2), dist (B,) m, maps (B, 2, P, P) 0..1."""
        b, n = angles.shape
        xy = geo[:, :, :2] * 0.1
        half = PATCH / 2 * SCALES[1]
        at = torch.stack([xy, xy + torch.tensor([0.08, 0.0]), xy - torch.tensor([0.08, 0.0])], 1) / half     # (B, 3, J, 2)
        near = nn.functional.grid_sample(maps[:, 1:].float(), at.flip(-1).float(), align_corners=False, padding_mode="border")[:, 0]
        x = torch.cat([geo, nn.functional.one_hot(angles, 4).float(), mask.float(), blocked.float(),
                       dist.view(b, 1, 1).expand(b, n, 1)], 2).transpose(1, 2)
        x = torch.cat([x, near], 1)
        if self.measured:
            x = torch.cat([x, meas.reshape(b, n, 2 * MEASURED).transpose(1, 2)], 1)
        x = self.shape(self.inp(x))
        m = self.maps(maps)
        y = self.body(self.mix(torch.cat([x, m[:, :, None].expand(b, m.shape[1], n)], 1)))
        score = self.score(y).transpose(1, 2).reshape(b, -1)
        score = score.masked_fill(~mask.reshape(b, -1).bool(), -1e9)
        return score, self.clear(y).transpose(1, 2).reshape(b, -1), self.effect(x).transpose(1, 2).reshape(b, n, 2, 4)


def load_net(path):
    state = torch.load(path)
    net = SpinNet(measured=state["inp.weight"].shape[1] > 18)
    net.load_state_dict(state)
    return net


class SpinDriver:
    """Drives like `plan`, with the network instead of the search."""

    def __init__(self, net: SpinNet):
        self.net = net.eval()
        self.masks = {}

    def scores(self, angles, chain, pos, goal, clear, banned=(), meas=None, heading=0.0):
        """meas: measurement(table)[rest], heading of the robot in the world (only for a network with measured=True)."""
        h = math.atan2(goal[1] - pos[1], goal[0] - pos[0])
        key = np.asarray(angles).tobytes()
        if key not in self.masks:
            self.masks[key] = spin_mask(angles)
        blocked = np.zeros((len(angles), 2), np.float32)
        t = torch.as_tensor
        if self.net.measured:
            meas = turn_measurement(t(meas)[None], torch.tensor([heading - h], dtype=torch.float32))
        with torch.no_grad():
            s, _, _ = self.net(t(joint_features(chain, h))[None], t(np.array(angles))[None], t(self.masks[key])[None], t(blocked)[None],
                               torch.tensor([math.dist(pos, goal)], dtype=torch.float32), t(patches(clear, pos, h))[None].float() / 255, meas)
        s = s[0].numpy().astype(float)
        for j, d in banned:
            s[2 * j + (1 - d) // 2] = -1e9
        return s
