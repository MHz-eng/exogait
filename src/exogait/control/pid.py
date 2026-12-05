"""Exoskeleton controller: PID contralateral mirroring (the dissertation's Module 3).

Theory in one paragraph
-----------------------
The exo looks at where each paretic joint *should* be right now (the target)
and where it *is* (the measured angle), and applies a torque proportional to
the error (P), to the accumulated error (I, removes steady offsets) and to the
error's rate of change (D, damping). The "mirroring" target is the patient's
own non-paretic leg half a gait cycle earlier, so the weak leg is nudged
towards copying the strong one. "Assist-as-needed" scales the whole torque by
assist_level (0-1), so the human still does part of the work.

    tau = assist * clip(Kp*e + Ki*int(e) + Kd*de/dt, +/- peak torque)

Gains are in Nm/rad (Kp), Nm/(rad s) (Kd) and Nm/(rad s^-1)... (Ki). They are
physical torques here, unlike the MATLAB version, which corrected joint
angles directly in degrees (Kp = 0.8, Ki = 0.1, Kd = 0.15 on angles).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

JOINTS = ("hip", "knee", "ankle")


@dataclass
class MirrorPID:
    kp: tuple[float, float, float] = (80.0, 60.0, 40.0)    # Nm/rad
    ki: tuple[float, float, float] = (10.0, 8.0, 5.0)      # Nm/(rad s)
    kd: tuple[float, float, float] = (2.0, 1.5, 1.0)       # Nm s/rad
    assist_level: float = 0.8                              # 0 = transparent, 1 = full assist
    i_max: float = 0.5                                     # anti-windup limit on the integral (rad s)
    _integral: np.ndarray = field(default_factory=lambda: np.zeros(3), repr=False)

    def reset(self) -> None:
        self._integral[:] = 0.0

    def __call__(self, env) -> np.ndarray:
        """Returns exo torques (Nm) for the paretic hip, knee and ankle."""
        target = env.exo_target(env.phase)            # (3,) rad
        target_vel = env.exo_target_velocity(env.phase)
        q = env.data.qpos[3:6]
        dq = env.data.qvel[3:6]
        e, de = target - q, target_vel - dq
        self._integral = np.clip(self._integral + e * env.dt, -self.i_max, self.i_max)
        tau = np.asarray(self.kp) * e + np.asarray(self.ki) * self._integral + np.asarray(self.kd) * de
        return self.assist_level * tau


class ZeroTorque:
    """Exo worn but switched off (transparent): only adds its mass."""

    def reset(self) -> None:
        pass

    def __call__(self, env) -> np.ndarray:
        return np.zeros(3)


CONTROLLERS = {"pid": MirrorPID, "off": ZeroTorque}
