"""A left/right symmetric actor-critic for Stable-Baselines3 PPO.

The simulated body is symmetric, so what works for the left leg works for the right. Instead of asking for
that in the reward, it is built into the network: the policy's answer to the mirrored situation is exactly
the mirrored answer (the "network symmetry" option in Abdolhosseini et al. 2019),

    action(o) = (f(o) + mirror(f(mirror(o)))) / 2,      value(o) = (v(o) + v(mirror(o))) / 2.

The policy network sees only the first `n_actor` observations (proprioception); the value network sees all of
them, including the terrain heights (asymmetric actor-critic, Pinto et al. 2018). The value network is only
used in training, so the trained controller walks blind.
"""
from __future__ import annotations

import numpy as np
import torch
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.vec_env import VecNormalize
from torch import nn


def _mlp(n_in: int, hidden, n_out: int, out_gain: float) -> nn.Sequential:
    layers, n = [], n_in
    for h in hidden:
        lin = nn.Linear(n, h)
        nn.init.orthogonal_(lin.weight, np.sqrt(2))
        nn.init.zeros_(lin.bias)
        layers += [lin, nn.ELU()]
        n = h
    last = nn.Linear(n, n_out)
    nn.init.orthogonal_(last.weight, out_gain)
    nn.init.zeros_(last.bias)
    return nn.Sequential(*layers, last)


class _Identity(nn.Module):
    """Stands where SB3 expects its shared network body; the real networks are the two heads below."""

    def __init__(self, n: int):
        super().__init__()
        self.latent_dim_pi = self.latent_dim_vf = n

    def forward(self, x):
        return x, x

    def forward_actor(self, x):
        return x

    def forward_critic(self, x):
        return x


class SymmetricActor(nn.Module):
    def __init__(self, n_actor, n_act, hidden, idx, sign, act_idx, act_sign):
        super().__init__()
        self.n_actor = n_actor
        self.net = _mlp(n_actor, hidden, n_act, 0.01)
        self.register_buffer("idx", torch.as_tensor(idx[:n_actor], dtype=torch.long))
        self.register_buffer("sign", torch.as_tensor(sign[:n_actor], dtype=torch.float32))
        self.register_buffer("act_idx", torch.as_tensor(act_idx, dtype=torch.long))
        self.register_buffer("act_sign", torch.as_tensor(act_sign, dtype=torch.float32))

    def forward(self, obs):
        o = obs[:, :self.n_actor]
        both = self.net(torch.cat([o, o[:, self.idx] * self.sign]))
        a, b = both.chunk(2)
        return 0.5 * (a + b[:, self.act_idx] * self.act_sign)


class SymmetricCritic(nn.Module):
    def __init__(self, n_obs, hidden, idx, sign):
        super().__init__()
        self.net = _mlp(n_obs, hidden, 1, 1.0)
        self.register_buffer("idx", torch.as_tensor(idx, dtype=torch.long))
        self.register_buffer("sign", torch.as_tensor(sign, dtype=torch.float32))

    def forward(self, obs):
        a, b = self.net(torch.cat([obs, obs[:, self.idx] * self.sign])).chunk(2)
        return 0.5 * (a + b)


class SymmetricPolicy(ActorCriticPolicy):
    """policy_kwargs: mirror_obs=(index, sign), mirror_act=(index, sign), n_actor, hidden."""

    def __init__(self, *args, mirror_obs, mirror_act, n_actor, hidden=(256, 256), **kw):
        self._sym = dict(mirror_obs=mirror_obs, mirror_act=mirror_act, n_actor=n_actor, hidden=tuple(hidden))
        super().__init__(*args, **kw)

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = _Identity(self.features_dim)

    def _build(self, lr_schedule) -> None:
        super()._build(lr_schedule)
        idx, sign = (np.asarray(v) for v in self._sym["mirror_obs"])
        a_idx, a_sign = (np.asarray(v) for v in self._sym["mirror_act"])
        hidden = self._sym["hidden"]
        self.action_net = SymmetricActor(self._sym["n_actor"], len(a_idx), hidden, idx, sign, a_idx, a_sign)
        self.value_net = SymmetricCritic(len(idx), hidden, idx, sign)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    def _get_constructor_parameters(self) -> dict:
        return {**super()._get_constructor_parameters(), **self._sym}


class SymmetricVecNormalize(VecNormalize):
    """Running observation scaling whose statistics are themselves left/right symmetric."""

    def __init__(self, venv, mirror_obs, **kw):
        super().__init__(venv, **kw)
        self.m_idx, self.m_sign = (np.asarray(v) for v in mirror_obs)

    def _symmetrise(self) -> None:
        s = self.obs_rms
        s.mean = 0.5 * (s.mean + s.mean[self.m_idx] * self.m_sign)
        s.var = 0.5 * (s.var + s.var[self.m_idx])

    def step_wait(self):
        out = super().step_wait()
        if self.training:
            self._symmetrise()
        return out

    def reset(self):
        obs = super().reset()
        if self.training:
            self._symmetrise()
        return obs
