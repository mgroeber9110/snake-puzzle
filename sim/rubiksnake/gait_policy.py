"""Policy for GaitEnv: convolutions along the chain as in policy.py, one small head per joint and one for "no further joint"."""

from __future__ import annotations

import torch
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn

from .policy import _Block


class GaitExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, channels: int = 64, dilations=(1, 2, 4, 8, 1, 2, 4, 8)):
        self.n, f = observation_space.shape
        super().__init__(observation_space, features_dim=self.n * channels)
        self.inp = nn.Conv1d(f, channels, 1)
        self.blocks = nn.Sequential(*[_Block(channels, d) for d in dilations])

    def forward(self, x):
        return torch.relu(self.blocks(self.inp(x.transpose(1, 2)))).transpose(1, 2).flatten(1)      # joint-major


class Head(nn.Module):
    """For every pick the logits of (none, joint 0 +, joint 0 -, joint 1 +, ...). At the start the first pick is nearly always
    a joint, the others are `none` with a chance of about 0.7."""

    def __init__(self, channels: int, picks: int, joints: int):
        super().__init__()
        self.channels, self.picks = channels, picks
        self.net = nn.Sequential(nn.Linear(channels, channels), nn.ReLU(), nn.Linear(channels, 2 * picks))
        self.none = nn.Linear(channels, picks)
        with torch.no_grad():
            self.net[-1].weight.mul_(0.1)
            self.net[-1].bias.zero_()
            self.none.weight.mul_(0.1)
            self.none.bias.copy_(torch.tensor([0.05] + [2.3] * (picks - 1)).mul(2 * joints).log())

    def forward(self, z):
        z = z.view(z.shape[0], -1, self.channels)
        b = z.shape[0]
        turn = self.net(z).view(b, -1, 2, self.picks).flatten(1, 2)            # (B, 2 * joints, picks)
        return torch.cat([self.none(z.mean(1))[:, None], turn], 1).transpose(1, 2).flatten(1)


class Value(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels
        self.net = nn.Sequential(nn.Linear(2 * channels, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, z):
        z = z.view(z.shape[0], -1, self.channels)
        return self.net(torch.cat([z.mean(1), z.amax(1)], 1))


class GaitPolicy(ActorCriticPolicy):
    def __init__(self, *args, channels: int = 64, **kwargs):
        kwargs.update(features_extractor_class=GaitExtractor, features_extractor_kwargs={"channels": channels}, net_arch=[])
        self._c = channels
        super().__init__(*args, **kwargs)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.action_net, self.value_net = Head(self._c, len(self.action_space.nvec), self.observation_space.shape[0]), Value(self._c)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)
