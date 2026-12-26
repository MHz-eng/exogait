"""Rhythm generators: what produces the joint-angle targets each control step.

The environment asks a rhythm generator for 6 joint targets (P hip, knee,
ankle, N hip, knee, ankle, in rad). In Phase 1 the only generator is
ReferencePlayback, which replays the patient's recorded gait by phase.
Phase 2 adds "matsuoka", the CPG walker in cpg.py. It also uses sensory
feedback and its own joint PID, so the environment calls its command() at
50 Hz and torques() at 1 kHz instead of targets().
"""
from __future__ import annotations

import numpy as np


class ReferencePlayback:
    """Placeholder rhythm: the recorded reference gait, advanced by clock phase."""

    name = "reference_playback"

    def __init__(self, reference, **_):
        self.ref = reference

    def reset(self, phase0: float) -> None:
        pass

    def targets(self, phase: float, dt: float) -> np.ndarray:
        return self.ref.at_phase(phase)


from .cpg import matsuoka_walker  # noqa: E402
from .cpg3d import human_cpg_walker  # noqa: E402

RHYTHMS = {"reference_playback": ReferencePlayback, "matsuoka": matsuoka_walker,
           "human": human_cpg_walker}
