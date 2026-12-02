"""Policy network that follows the chain structure of the snake.

Every joint gets a feature vector (its angle, target angle, difference,
which of its two moves are allowed, which were found blocked and which
would lead back to a shape visited earlier in the episode), and a stack of dilated 1D convolutions
along the chain mixes information between joints; with dilations up to 8 every
joint sees the whole snake. The two logits of a joint (turn +1 / -1) come from
the same small head for every joint, so what is learned for one joint carries
over to all others.
"""

from __future__ import annotations

import gymnasium as gym
import torch
from sb3_contrib.common.maskable.policies import MaskableMultiInputActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn


class _Block(nn.Module):
    def __init__(self, channels: int, dilation: int):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.mix = nn.Conv1d(channels, channels, 1)

    def forward(self, x):
        return x + self.mix(torch.relu(self.conv(torch.relu(x))))


class HistoryAttention(nn.Module):
    """Cross-attention from every joint to the last K move attempts.

    A token is (which joint, direction, blocked, how many steps ago); each joint
    asks with its own features plus a learned embedding of its position on the
    chain. The output is added to the joint features through a zero-initialised
    projection, so a network warm-started from one without this layer behaves
    exactly like the old one at first.

    With `tied=True` a joint's query and the tokens about that joint use the same
    position embedding, and the query and key projections start out equal, so a
    joint attends to its own past moves from the start instead of having to learn
    which token belongs to which joint.
    """

    def __init__(self, channels: int, num_joints: int, tokens: int, heads: int = 4, tied: bool = False):
        super().__init__()
        self.tied = tied
        self.joint_emb = nn.Embedding(num_joints + 1, channels)   # index 0 = empty slot
        self.age_emb = nn.Embedding(tokens, channels)
        self.move = nn.Linear(2, channels)                         # direction, blocked
        if tied:
            nn.init.normal_(self.joint_emb.weight, std=1.0)
            nn.init.normal_(self.age_emb.weight, std=0.1)
        else:
            self.query_pos = nn.Parameter(torch.zeros(num_joints, channels))
            nn.init.normal_(self.query_pos, std=0.1)
        self.attn = nn.MultiheadAttention(channels, heads, batch_first=True)
        self.out = nn.Linear(channels, channels)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, hist):                 # x: (B, C, joints), hist: (B, K, 3)
        joint = hist[..., 0].long() + 1        # 0 = empty
        empty = joint == 0
        k = self.joint_emb(joint) + self.move(hist[..., 1:]) + self.age_emb.weight[None]
        # a query must have at least one key: keep the empty slot of the oldest age
        empty = empty.clone()
        empty[:, -1] = False
        pos = self.joint_emb.weight[1:] if self.tied else self.query_pos
        q = x.transpose(1, 2) + pos[None]
        a, _ = self.attn(q, k, k, key_padding_mask=empty, need_weights=False)
        return x + self.out(a).transpose(1, 2)


class ChainExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: gym.spaces.Dict, channels: int = 64,
                 dilations=(1, 2, 4, 8, 1, 2, 4, 8), tied_positions: bool = False):
        self.num_joints = len(observation_space["angles"].nvec)
        super().__init__(observation_space, features_dim=self.num_joints * channels)
        spaces = observation_space.spaces
        self.keys = [k for k in ("angles", "target", "delta") if k in spaces]
        # Per-move flags, two channels per joint (turn +1 / -1), in this order.
        self.flag_keys = [k for k in ("blocked", "revisit") if k in spaces]
        # Per-joint history channels (env `history`): 2 * K per joint.
        self.hist_ch = spaces["history"].shape[1] if "history" in spaces else 0
        # Input channels by name, in order; used to carry weights over between layouts.
        self.layout = [(k, 4) for k in self.keys] + [("action_mask", 2)] + [(k, 2) for k in self.flag_keys]
        if self.hist_ch:
            self.layout.append(("history", self.hist_ch))
        in_ch = sum(w for _, w in self.layout)
        self.inp = nn.Conv1d(in_ch, channels, 1)
        self.attention = (HistoryAttention(channels, self.num_joints, spaces["hist_moves"].shape[0],
                                           tied=tied_positions)
                          if "hist_moves" in spaces else None)
        self.blocks = nn.Sequential(*[_Block(channels, d) for d in dilations])
        self.channels = channels

    def forward(self, obs):
        b, n = obs["action_mask"].shape[0], self.num_joints
        parts = [obs[k].view(b, n, 4) for k in self.keys] + [obs["action_mask"].view(b, n, 2)]
        parts += [obs[k].view(b, n, 2) for k in self.flag_keys]
        if self.hist_ch:
            parts.append(obs["history"].view(b, n, self.hist_ch))
        x = torch.cat(parts, dim=2).transpose(1, 2)            # (B, C_in, joints)
        x = self.inp(x)
        if self.attention is not None:
            x = self.attention(x, obs["hist_moves"])
        x = torch.relu(self.blocks(x))                          # (B, C, joints)
        return x.transpose(1, 2).reshape(b, n * self.channels)  # joint-major


def transfer_weights(old_policy, new_policy):
    """Copy the weights of a trained ChainPolicy into one with a different
    observation layout. Input channels are matched by name; channels the old
    network did not have start at zero, channels the new one drops are left out,
    and new layers keep their initialisation. The new network then starts out
    computing what the old one did, minus the dropped inputs."""
    old_sd, new_sd = old_policy.state_dict(), new_policy.state_dict()
    for k, v in old_sd.items():
        if k in new_sd and new_sd[k].shape == v.shape and not k.endswith("features_extractor.inp.weight"):
            new_sd[k] = v.clone()
    for prefix in ("features_extractor", "pi_features_extractor", "vf_features_extractor"):
        key = f"{prefix}.inp.weight"
        if key not in new_sd or key not in old_sd:
            continue
        old_ext = getattr(old_policy, prefix)
        new_ext = getattr(new_policy, prefix)
        old_off, off = {}, 0
        for name, w in old_ext.layout:
            old_off[name] = (off, w)
            off += w
        weight = torch.zeros_like(new_sd[key])
        off = 0
        for name, w in new_ext.layout:
            if name in old_off and old_off[name][1] == w:
                o = old_off[name][0]
                weight[:, off:off + w] = old_sd[key][:, o:o + w]
            off += w
        new_sd[key] = weight
    new_policy.load_state_dict(new_sd)


class PerJointHead(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels
        self.net = nn.Sequential(nn.Linear(channels, channels), nn.ReLU(), nn.Linear(channels, 2))

    def forward(self, latent):
        b = latent.shape[0]
        return self.net(latent.view(b, -1, self.channels)).reshape(b, -1)  # (B, 2*joints)


class ChainPolicy(MaskableMultiInputActorCriticPolicy):
    """MaskablePPO policy with ChainExtractor and a shared per-joint action head."""

    def __init__(self, *args, channels: int = 64, **kwargs):
        kwargs.setdefault("features_extractor_class", ChainExtractor)
        kwargs.setdefault("features_extractor_kwargs", {"channels": channels})
        kwargs.setdefault("net_arch", {"pi": [], "vf": [256]})
        self._channels = channels
        super().__init__(*args, **kwargs)

    def _build(self, lr_schedule) -> None:
        super()._build(lr_schedule)
        self.action_net = PerJointHead(self._channels)
        # orthogonal init in super()._build overwrote the zero output of the attention layer
        for ext in {id(e): e for e in (self.features_extractor, self.pi_features_extractor)}.values():
            if getattr(ext, "attention", None) is not None:
                nn.init.zeros_(ext.attention.out.weight)
                nn.init.zeros_(ext.attention.out.bias)
                if ext.attention.tied:  # key projection = query projection at the start
                    w = ext.attention.attn.in_proj_weight
                    c = w.shape[1]
                    with torch.no_grad():
                        w[c:2 * c] = w[:c]
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)
