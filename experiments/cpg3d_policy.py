"""The human-like CPG walker as a controller for walk3d_eval.py (same body, starts and courses as the RL walker).

    from cpg3d_policy import cpg3d
    specs = {"CPG only": cpg3d, "RL terrain": "results/phase3/policy3d"}

It walks blind and unchanged on every terrain: no part of it was tuned on anything but level ground.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

PARAMS = Path(__file__).resolve().parents[1] / "results/phase2/cpg3d_params.json"


class CPG3D:
    """act(obs) returns zeros: with controller="cpg" the rhythm inside the environment does the walking."""

    def __init__(self, params=PARAMS):
        from exogait.control.cpg3d import load_walk_params
        self.params, self.n_act = load_walk_params(params), 12

    def act(self, obs):
        return np.zeros(self.n_act)

    def make_env(self, seconds=20.0, terrain="flat", **kw):
        from exogait.sim.config import SimConfig
        from exogait.sim.env import ExoGaitEnv
        env = ExoGaitEnv(subject=2, controller="cpg", rhythm="human", rhythm_kwargs={"params": self.params},
                         dims=3, terrain=terrain, config=SimConfig(episode_seconds=seconds), **kw)
        self.n_act = env.action_space.shape[0]
        return env


def cpg3d() -> CPG3D:
    """The default: closest to healthy gait."""
    return CPG3D()


def cpg3d_sturdy() -> CPG3D:
    """The w_lr version: less human, far steadier on uneven ground and under pushes."""
    return CPG3D(PARAMS.with_name("cpg3d_params_matsuoka.json"))
