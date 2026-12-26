"""Terrain courses: what the ground looks like, independent of any robot or controller.

A course is a strip of ground along +x: a height map (m, one value every CELL metres) plus
low boxes lying across the path (obstacles). It is a pure function of (kind, difficulty, seed),
so every controller can be sent over exactly the same ground.

Kinds
-----
Training families (TRAIN_KINDS), difficulty 0..1 scales the size:
  flat       level floor
  slope      ramps up and down with level pieces between, up to MAX["slope_deg"]
  side       cross-slope: the ground tilts sideways, changing side along the way
  rough      smooth random bumps and dips
  obstacles  low bars across the path, 10-30 cm long, 1-2.5 m apart
Held-out families (UNSEEN_KINDS), never used in training, to test generalisation:
  waves      regular rolling ground (sinusoidal along x, tilted ridges)
  steps      kerb-like level changes, up and down
  mixed      slope + side slope + bumps + obstacles all at once

Every course starts with LEAD_IN metres of level floor so all controllers start equally.
The sizes at difficulty 1 are in MAX; docs/phase3/METHODS.md gives the reasons.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

CELL = 0.10                     # m between height samples (a foot is ~0.25 m long)
X_MIN, X_MAX = -4.0, 36.0       # m, course length (20 s at up to 1.5 m/s, plus margin)
Y_HALF = 5.0                    # m, half width
LEAD_IN = 1.5                   # m of level ground in front of the start (x = 0)
N_BARS = 16                     # obstacle boxes available in the model
BAR_LENGTHS = tuple(np.round(np.resize([0.10, 0.15, 0.20, 0.30], N_BARS), 3))   # m along x
BAR_THICKNESS = 0.40            # m; a bar's height is how far it sticks out of the ground

MAX = {"slope_deg": 10.0, "side_deg": 6.0, "rough_m": 0.03, "obstacle_m": 0.06,
       "wave_m": 0.05, "step_m": 0.06}

TRAIN_KINDS = ("flat", "slope", "side", "rough", "obstacles")
UNSEEN_KINDS = ("waves", "steps", "mixed")
KINDS = TRAIN_KINDS + UNSEEN_KINDS

NX = int(round((X_MAX - X_MIN) / CELL)) + 1
NY = int(round(2 * Y_HALF / CELL)) + 1
XS = np.linspace(X_MIN, X_MAX, NX)
YS = np.linspace(-Y_HALF, Y_HALF, NY)


@dataclass
class Bar:
    x: float           # centre
    length: float      # along x
    height: float      # above the ground at its centre


@dataclass
class Course:
    kind: str = "flat"
    difficulty: float = 0.0
    seed: int = 0
    z: np.ndarray = field(default_factory=lambda: np.zeros((NY, NX)), repr=False)   # [iy, ix], m
    bars: list[Bar] = field(default_factory=list, repr=False)
    _tops: list | None = field(default=None, init=False, repr=False, compare=False)

    @property
    def is_flat(self) -> bool:
        return self.kind == "flat"

    def ground(self, x, y):
        """Height of the ground without the bars (m). Same triangles as MuJoCo's height field.
        Accepts numbers or arrays; outside the strip the edge height continues."""
        fx = np.clip((np.asarray(x, float) - X_MIN) / CELL, 0, NX - 1 - 1e-9)
        fy = np.clip((np.asarray(y, float) + Y_HALF) / CELL, 0, NY - 1 - 1e-9)
        ix, iy = fx.astype(int), fy.astype(int)
        u, v = fx - ix, fy - iy
        z00, z10 = self.z[iy, ix], self.z[iy, ix + 1]
        z01, z11 = self.z[iy + 1, ix], self.z[iy + 1, ix + 1]
        lower = z00 + u * (z10 - z00) + v * (z11 - z10)      # triangle 00, 10, 11
        upper = z00 + v * (z01 - z00) + u * (z11 - z01)      # triangle 00, 01, 11
        return np.where(u >= v, lower, upper)

    def height(self, x, y):
        """Height of whatever a foot would land on: ground or the top of a bar (m)."""
        h = self.ground(x, y)
        if self.bars:
            if self._tops is None:       # a course doesn't change once made, and this runs at every control step
                self._tops = [(b.x, b.length / 2, self.bar_top(b)) for b in self.bars]
            x = np.asarray(x)
            for bx, half, top in self._tops:
                h = np.where(np.abs(x - bx) <= half, np.maximum(h, top), h)
        return h

    def bar_top(self, b: Bar) -> float:
        return float(self.ground(b.x, 0.0)) + b.height


# --- height map pieces ----------------------------------------------------------------------
def _fade(x, start=LEAD_IN, length=1.0):
    """0 before `start`, rising smoothly to 1 over `length` (keeps the lead-in level)."""
    s = np.clip((x - start) / length, 0, 1)
    return s * s * (3 - 2 * s)


def _segments(rng, lo, hi):
    """Boundaries of consecutive pieces of random length covering the course after the lead-in."""
    edges = [LEAD_IN]
    while edges[-1] < X_MAX:
        edges.append(edges[-1] + rng.uniform(lo, hi))
    return np.array(edges)


def _slope(rng, d):
    """Up, level, down, level ... or starting downhill. Each ramp has its own angle, 60-100 % of the size."""
    edges, grad = _segments(rng, 3.0, 5.0), np.zeros(NX)
    sign = rng.choice([-1, 1])
    for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        if k % 2 == 0:
            angle = np.radians(MAX["slope_deg"] * d * rng.uniform(0.6, 1.0))
            grad[(XS >= a) & (XS < b)] = sign * np.tan(angle)
            sign = -sign
    z = np.concatenate([[0.0], np.cumsum(0.5 * (grad[1:] + grad[:-1])) * CELL])
    return np.broadcast_to(z, (NY, NX)).copy()


def _side(rng, d):
    edges, tilt = _segments(rng, 4.0, 7.0), np.zeros(NX)
    sign = rng.choice([-1, 1])
    for a, b in zip(edges[:-1], edges[1:]):
        t = np.tan(np.radians(MAX["side_deg"] * d * rng.uniform(0.6, 1.0)))
        tilt += sign * t * (_fade(XS, a) - _fade(XS, b))
        sign = -sign
    return YS[:, None] * tilt[None, :]


def _rough(rng, d):
    """Random bumps ~0.4 m across (longer than a foot, shorter than a step), peak +-MAX["rough_m"]."""
    from scipy.ndimage import gaussian_filter
    n = gaussian_filter(rng.normal(size=(NY, NX)), sigma=0.12 / CELL, mode="nearest")
    n = np.clip(n / (2.5 * n.std()), -1, 1)
    return MAX["rough_m"] * d * n * _fade(XS)[None, :]


def _waves(rng, d):
    amp, wavelength = MAX["wave_m"] * d, rng.uniform(1.2, 2.5)
    skew = rng.uniform(-0.4, 0.4)      # ridges not square to the path
    ph = 2 * np.pi * (XS[None, :] + skew * YS[:, None]) / wavelength + rng.uniform(0, 2 * np.pi)
    return amp * np.sin(ph) * _fade(XS)[None, :]


def _steps(rng, d):
    z, level = np.zeros(NX), 0.0
    for a in _segments(rng, 1.5, 3.0):
        level += rng.choice([-1, 1]) * MAX["step_m"] * d * rng.uniform(0.6, 1.0)
        z[XS >= a] = level
    return np.broadcast_to(z, (NY, NX)).copy()


def _bars(rng, d):
    bars, x = [], LEAD_IN
    order = rng.permutation(N_BARS)
    for i in order:
        x += rng.uniform(1.0, 2.5)
        bars.append(Bar(float(x), float(BAR_LENGTHS[i]), float(MAX["obstacle_m"] * d * rng.uniform(0.6, 1.0))))
    return bars


def make_course(kind: str = "flat", difficulty: float = 0.5, seed: int = 0) -> Course:
    if kind not in KINDS:
        raise ValueError(f"terrain kind must be one of {KINDS}")
    d = float(difficulty)
    if kind == "flat":
        return Course("flat", 0.0, seed)
    rng = np.random.default_rng([seed, KINDS.index(kind)])
    bars: list[Bar] = []
    if kind == "slope":
        z = _slope(rng, d)
    elif kind == "side":
        z = _side(rng, d)
    elif kind == "rough":
        z = _rough(rng, d)
    elif kind == "waves":
        z = _waves(rng, d)
    elif kind == "steps":
        z = _steps(rng, d)
    elif kind == "obstacles":
        z, bars = np.zeros((NY, NX)), _bars(rng, d)
    else:   # mixed: every ingredient at 60 % so the sum is not simply harder than its parts
        z = _slope(rng, 0.6 * d) + _side(rng, 0.6 * d) + _rough(rng, 0.6 * d)
        bars = _bars(rng, 0.6 * d)
    return Course(kind, d, seed, z, bars)
