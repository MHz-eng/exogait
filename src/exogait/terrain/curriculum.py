"""Which course the next training episode gets.

Terrain randomisation with an adaptive level per terrain family (the "game" curriculum of
Rudin et al. 2021): finish an episode without falling and that family gets harder for this
simulation; cover less than half the distance asked for and it gets easier. A family at its top level is drawn at a random level
from then on, so easy ground is not forgotten.

Assist does the same for balance itself: a "helping hand" that weakens as the walker improves.
"""
from __future__ import annotations

import numpy as np

from .courses import TRAIN_KINDS, Course, make_course


class Curriculum:
    def __init__(self, kinds=TRAIN_KINDS, start_level: float = 0.1, step: float = 0.1,
                 top: float = 1.0, enabled: bool = True):
        self.kinds, self.step, self.top, self.enabled = tuple(kinds), step, top, enabled
        self.level = {k: start_level for k in self.kinds}
        self.current: Course | None = None

    def next_course(self, rng: np.random.Generator) -> Course:
        kind = str(rng.choice(self.kinds))
        lv = self.level[kind]
        if not self.enabled or lv >= self.top:
            d = float(rng.uniform(0.0, self.top))
        else:
            d = float(np.clip(lv + rng.uniform(-0.1, 0.05), 0.0, self.top))
        self.current = make_course(kind, d, int(rng.integers(1_000_000)))
        return self.current

    def report(self, fell: bool, distance: float, expected: float) -> None:
        """expected = target speed x episode length (m)."""
        if self.current is None or self.current.is_flat:
            return
        k = self.current.kind
        if not fell and distance > 0.6 * expected:
            self.level[k] = min(self.top, self.level[k] + self.step)
        elif distance < 0.5 * expected:
            self.level[k] = max(0.0, self.level[k] - self.step)


class Assist:
    """A virtual helping hand at the start of training (Yu, Turk & Liu 2018).

    A spring-damper holds the torso upright, straight and on the path and pulls it along at the target speed,
    so stepping can be learned before balance. Its strength (level 1 to 0) drops with every episode walked to the end and rises a little after a
    fall, separately in every simulation. It exists only in training: level is 0 otherwise.
    """
    TILT, TILT_RATE = 800.0, 80.0        # Nm/rad, Nm s/rad on roll and pitch at level 1
    TURN, TURN_RATE = 200.0, 20.0        # the same on yaw
    SIDE, SIDE_RATE = 400.0, 80.0        # N/m, N s/m sideways

    PULL = 100.0                         # N per m/s below the target speed

    def __init__(self, level: float = 0.0, target_speed: float = 1.0):
        self.level, self.v_t = float(level), target_speed

    def report(self, fell: bool, distance: float, expected: float) -> None:
        if self.level <= 0.0:
            return                        # once let go it stays off
        if not fell and distance > 0.6 * expected:
            self.level = max(0.0, self.level - 0.05)
        elif fell:
            self.level = min(1.0, self.level + 0.01)

    def wrench(self, q, v, ix) -> np.ndarray:
        """Force and torque on the torso (world frame), from the root position and speed."""
        s = self.level
        return s * np.array([self.PULL * (self.v_t - v[ix["x"]]), -self.SIDE * q[ix["y"]] - self.SIDE_RATE * v[ix["y"]], 0.0,
                             -self.TILT * q[ix["roll"]] - self.TILT_RATE * v[ix["roll"]],
                             -self.TILT * q[ix["pitch"]] - self.TILT_RATE * v[ix["pitch"]],
                             -self.TURN * q[ix["yaw"]] - self.TURN_RATE * v[ix["yaw"]]])
