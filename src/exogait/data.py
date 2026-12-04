"""Loader for the Van Criekinge et al. (2023) post-stroke gait dataset.

File: MAT_normalizedData_PostStrokeAdults_v27-02-23.mat (MATLAB v7.3 / HDF5),
from https://doi.org/10.6084/m9.figshare.c.6503791.v1.

Each variable is stored per stride, time-normalised to 1001 samples
(0-100 % of the gait cycle). In HDF5 the arrays come out transposed relative
to MATLAB, so a variable reads as (n_strides, 1001) here.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np
from scipy.interpolate import CubicSpline

from .anthropometrics import (DEFAULT_HEIGHT_M, DEFAULT_LEG_LENGTH_M,
                              DEFAULT_MASS_KG, BodyModel)

DATA_FILENAME = "MAT_normalizedData_PostStrokeAdults_v27-02-23.mat"
JOINTS = ("Hip", "Knee", "Ankle")
SIDES = {"P": "PsideSegm_PsideData", "N": "NsideSegm_NsideData"}


def default_data_path() -> Path:
    """EXOGAIT_DATA env var, else data/<DATA_FILENAME> in the repo."""
    env = os.environ.get("EXOGAIT_DATA")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "data" / DATA_FILENAME


@dataclass
class Subject:
    sid: int                         # 1-based, as in the MATLAB code
    chars: dict[str, float]          # sub_char: Weight, Height, LegLength, FAC, ...
    events: dict[str, np.ndarray]    # IC/TO events per side
    # angles[side][joint] -> (n_strides, 1001) sagittal angle in degrees
    angles: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    # grf[side] -> (n_strides, 1001, 3) ground reaction force (x, y, z), normalised to body weight
    grf: dict[str, np.ndarray] = field(default_factory=dict)
    # heel_x[side] -> (n_strides, 1001) heel marker A-P position (mm), both
    # sides taken from the paretic-segmented strides so they share a time base
    heel_x: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def body(self) -> BodyModel:
        c = self.chars
        return BodyModel(
            height=c["Height"] / 1000 if "Height" in c else DEFAULT_HEIGHT_M,
            mass=c.get("Weight", DEFAULT_MASS_KG),
            leg_length=c["LegLength"] / 1000 if "LegLength" in c else DEFAULT_LEG_LENGTH_M,
        )

    @property
    def lesion_side(self) -> str:
        return "left" if self.chars.get("LesionLeft") == 1 else "right"

    def mean_cycle(self, side: str, joint: str) -> np.ndarray:
        """Stride-averaged angle curve (1001 samples), ignoring NaN strides."""
        return np.nanmean(self.angles[side][joint], axis=0)


class Dataset:
    """Lazy reader: opens the HDF5 file and loads subjects on demand."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else default_data_path()
        if not self.path.exists():
            raise FileNotFoundError(
                f"{self.path} not found. Download {DATA_FILENAME} from Figshare "
                "and set EXOGAIT_DATA or place it in data/.")
        self._f = h5py.File(self.path, "r")
        self._sub = self._f["Sub"]

    def __len__(self) -> int:
        return self._sub["sub_char"].shape[0]

    def close(self) -> None:
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _group(self, name: str, sid: int) -> h5py.Group:
        return self._f[self._sub[name][sid - 1, 0]]

    def subject(self, sid: int) -> Subject:
        if not 1 <= sid <= len(self):
            raise IndexError(f"Subject {sid} out of range 1-{len(self)}")
        chars = {k: float(v[()].ravel()[0]) for k, v in self._group("sub_char", sid).items()}
        events = {k: v[()].ravel() for k, v in self._group("events", sid).items()}
        angles, grf = {}, {}
        for side, gname in SIDES.items():
            g = self._group(gname, sid)
            angles[side] = {j: _as_2d(g[f"{j}Angles"]["x"][()]) for j in JOINTS}
            grf[side] = np.stack([_as_2d(g["GroundReactionForce"][a][()]) for a in "xyz"], axis=-1)
        heel_x = {
            "P": _as_2d(self._group("PsideSegm_PsideData", sid)["HEE"]["x"][()]),
            "N": _as_2d(self._group("PsideSegm_NsideData", sid)["HEE"]["x"][()]),
        }
        return Subject(sid=sid, chars=chars, events=events, angles=angles, grf=grf,
                       heel_x=heel_x)


def _as_2d(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    return a.reshape(1, -1) if a.ndim == 1 else a


# --- MATLAB-compatible preprocessing --------------------------------------

def matlab_concat(strides: np.ndarray) -> np.ndarray:
    """Replicates MATLAB `data.x(:)`: all strides concatenated end to end."""
    return np.asarray(strides).reshape(-1)


def matlab_resample(x: np.ndarray, n: int) -> np.ndarray:
    """Replicates interp1(linspace(0,1,len), x, linspace(0,1,n), 'spline')
    followed by fillmissing(..., 'linear')."""
    x = _fill_linear(np.asarray(x, dtype=float))
    if len(x) == n:
        return x
    old = np.linspace(0, 1, len(x))
    # MATLAB's 'spline' uses not-a-knot end conditions, as does CubicSpline's default.
    return CubicSpline(old, x)(np.linspace(0, 1, n))


def _fill_linear(x: np.ndarray) -> np.ndarray:
    nan = np.isnan(x)
    if not nan.any() or nan.all():
        return x
    idx = np.arange(len(x))
    out = x.copy()
    out[nan] = np.interp(idx[nan], idx[~nan], x[~nan])
    return out


def matlab_joint_angles(subject: Subject) -> dict[str, dict[str, np.ndarray]]:
    """Paretic and non-paretic angle vectors exactly as the MATLAB scripts build
    them: strides concatenated, then both sides resampled to the shorter length."""
    flat = {s: {j: matlab_concat(subject.angles[s][j]) for j in JOINTS} for s in SIDES}
    n = min(len(flat["P"]["Hip"]), len(flat["N"]["Hip"]))
    return {s: {j: matlab_resample(flat[s][j], n) for j in JOINTS} for s in SIDES}
