"""The hybrid walking task (Phase 4): a learned policy adjusts the CPG walker while it walks.

    policy (50 Hz) -> Modulation -> CPG walker (rhythm, pattern formation, reflexes, joint PD at 1 kHz) -> torques

Used by ExoGaitEnv with controller="hybrid", rhythm="human", dims=3. The policy never commands a joint. Its
action is a set of offsets on CPG parameters (ACTIONS), and action 0 is the tuned CPG walker unchanged. The
rhythm, the phase transitions, the coupling between the legs and the balance reflexes stay the CPG's.

The task (reward, what counts as walking, human bands) is WalkTask3D's, so the hybrid and the RL-only walker
are asked for the same thing. One term is added: `modulation`, a price on departing from the CPG's own gait.

Observation: the RL-only walker's proprioception (blind), with this policy's own previous action, plus the
CPG's state per leg (where on its cycle it is, and whether the leg is in swing or pre-swing). The critic also
sees the ground heights, as in Phase 3.

Extending it (Phase 5): new ground or disturbances need no change here, because nothing in this file knows
the terrain. A new CPG parameter needs a field in cpg3d.Modulation and a row in ACTIONS.
"""
from __future__ import annotations

import numpy as np

from .walk3d import MIRROR_OBS as WALK_MIRROR
from .walk3d import N_ACTOR as WALK_ACTOR
from .walk3d import WEIGHTS as WALK_WEIGHTS
from .walk3d import WalkTask3D

# name: (offset at |action| = 1, one value per leg?, group for ablations)
ACTIONS = {
    "tempo": (0.35, False, "rhythm"),
    "landing": (0.60, False, "rhythm"),
    "lean": (0.25, False, "posture"),
    "thigh": (0.35, True, "swing"),
    "knee_swing": (0.50, True, "swing"),
    "ankle_swing": (0.30, True, "swing"),
    "knee_stance": (0.40, True, "stance"),
    "ankle_stance": (0.25, True, "stance"),
    "push": (0.40, True, "push"),
    "width": (0.06, True, "width"),
}
GROUPS = tuple(dict.fromkeys(g for *_, g in ACTIONS.values()))
WEIGHTS = {**WALK_WEIGHTS, "modulation": -0.1}      # mean(action^2)

_SLOTS = [(name, leg) for name, (_, per_leg, _) in ACTIONS.items() for leg in ((0, 1) if per_leg else (None,))]
N_ACT = len(_SLOTS)
SCALE = np.array([ACTIONS[n][0] for n, _ in _SLOTS])

_BODY = WALK_ACTOR - 12            # the RL-only proprioception without its previous action
N_CPG = 8                          # sin P, sin N, cos P, cos N, swing P, swing N, pre-swing P, pre-swing N
N_ACTOR = _BODY + N_ACT + N_CPG
_N_CRITIC = len(WALK_MIRROR[0]) - WALK_ACTOR
N_OBS = N_ACTOR + _N_CRITIC


def _mirror() -> tuple[tuple, tuple]:
    act = np.array([_SLOTS.index((n, leg if leg is None else 1 - leg)) for n, leg in _SLOTS])
    idx, sign = np.arange(N_OBS), np.ones(N_OBS)
    w_idx, w_sign = WALK_MIRROR
    idx[:_BODY], sign[:_BODY] = w_idx[:_BODY], w_sign[:_BODY]
    idx[_BODY:_BODY + N_ACT] = _BODY + act
    c = _BODY + N_ACT
    idx[c:N_ACTOR] = c + np.array([1, 0, 3, 2, 5, 4, 7, 6])
    idx[N_ACTOR:] = w_idx[WALK_ACTOR:] - WALK_ACTOR + N_ACTOR
    sign[N_ACTOR:] = w_sign[WALK_ACTOR:]
    return (idx, sign), (act, np.ones(N_ACT))


MIRROR_OBS, MIRROR_ACT = _mirror()


class HybridTask3D(WalkTask3D):
    n_obs, n_act = N_OBS, N_ACT

    def __init__(self, env, target_speed: float = 1.0, weights: dict | None = None, frozen: tuple = ()):
        """frozen: action groups (GROUPS) the policy may not use, for ablation studies."""
        if set(frozen) - set(GROUPS):
            raise ValueError(f"unknown action groups {sorted(set(frozen) - set(GROUPS))}; choose from {GROUPS}")
        weights = dict(weights or {})
        self.w_mod = weights.pop("modulation", WEIGHTS["modulation"])
        self.scale = SCALE * [ACTIONS[n][2] not in frozen for n, _ in _SLOTS]
        super().__init__(env, target_speed, weights)

    def start(self) -> None:
        super().start()
        self.prev_action = np.zeros(N_ACT)

    def apply(self, action) -> None:
        """Write the policy's offsets into the CPG. Call before the CPG's 50 Hz command."""
        mod = self.env.rhythm.mod
        for (name, leg), v in zip(_SLOTS, (self.scale * action).tolist()):
            if leg is None:
                setattr(mod, name, v)
            else:
                getattr(mod, name)[leg] = v

    def cpg_state(self) -> np.ndarray:
        r = self.env.rhythm
        n = len(r.net.cycle)
        a = 2 * np.pi * (np.asarray(r.net.leg_idx) - np.asarray(r.net.swing_start)) / n
        return np.concatenate([np.sin(a), np.cos(a), r.swing, r.preswing_on]).astype(float)

    def obs(self) -> np.ndarray:
        o = super().obs()
        k = _BODY + N_ACT                     # super() has put this task's previous action in its place
        return np.concatenate([o[:k], self.cpg_state(), o[k:]]).astype(np.float32)

    def reward(self, action, work_J: float, fell: bool) -> tuple[float, dict]:
        r, terms = super().reward(action, work_J, fell)
        m = float(np.mean(np.square(action)))
        terms["r_modulation"] = m
        return r + self.w_mod * m, terms
