"""Patient body model: segment lengths and masses scaled from anthropometrics.

Ported from the PATIENT ANTHROPOMETRICS section shared by the three MATLAB
scripts. Segment mass fractions follow Winter (2009).
"""
from __future__ import annotations

from dataclasses import dataclass

G = 9.81

# Fallbacks used by the MATLAB code when sub_char is missing a field.
DEFAULT_HEIGHT_M = 1.70
DEFAULT_MASS_KG = 70.0
DEFAULT_LEG_LENGTH_M = 0.85

MASS_FRACTION = {
    "thigh": 0.100,   # per thigh
    "shank": 0.0465,  # per shank
    "foot": 0.0145,   # per foot
    "trunk": 0.497,   # head-arms-trunk
}


@dataclass(frozen=True)
class BodyModel:
    height: float      # m
    mass: float        # kg
    leg_length: float  # m

    @property
    def thigh_length(self) -> float:
        return 0.50 * self.leg_length

    @property
    def shank_length(self) -> float:
        return 0.50 * self.leg_length

    @property
    def foot_length(self) -> float:
        return 0.152 * self.height

    @property
    def pelvis_width(self) -> float:
        return 0.191 * self.height

    @property
    def body_weight(self) -> float:
        return self.mass * G

    def segment_mass(self, segment: str) -> float:
        return MASS_FRACTION[segment] * self.mass
