"""Rhythm generators: what produces the joint-angle targets each control step.

The environment asks a rhythm generator for 6 joint targets (P hip, knee,
ankle, N hip, knee, ankle, in rad). In Phase 1 the only generator is
ReferencePlayback, which replays the patient's recorded gait by phase. It is
the placeholder that Phase 2 replaces with a Matsuoka CPG, keeping the same
interface, so the environment and logging do not change.
"""
from __future__ import annotations

import numpy as np


class ReferencePlayback:
    """Placeholder rhythm: the recorded reference gait, advanced by clock phase."""

    name = "reference_playback"

    def __init__(self, reference):
        self.ref = reference

    def reset(self, phase0: float) -> None:
        pass

    def targets(self, phase: float, dt: float) -> np.ndarray:
        return self.ref.at_phase(phase)


RHYTHMS = {"reference_playback": ReferencePlayback}
