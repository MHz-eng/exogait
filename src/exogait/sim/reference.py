"""Reference gait cycle for the MuJoCo biped, built from the dataset.

Both legs are taken from the *paretic-segmented* strides
(PsideSegm_PsideData / PsideSegm_NsideData), so they share one clock: phase 0
is paretic initial contact and the non-paretic leg is already in the right
place in its cycle. No 50 % shift is needed (the MATLAB code used one).

Angles are converted to the biped's sign convention (radians):
- hip:   thigh angle relative to the *upright torso* = hip flexion - pelvic tilt
         (Vicon hip angles are relative to the pelvis, which tilts forward)
- knee:  flexion positive
- ankle: dorsiflexion positive
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from ..anthropometrics import BodyModel

JOINT_ORDER = ("hip", "knee", "ankle")
LEGS = ("P", "N")  # paretic, non-paretic


@dataclass
class ReferenceGait:
    sid: int
    angles: dict[str, np.ndarray]  # "P_hip" etc. -> (n_samples,) radians over one stride
    stride_time: float             # s
    stride_length: float           # m (paretic step + non-paretic step, measured)
    mirrored: bool = False
    body: BodyModel | None = None
    chars: dict = field(default_factory=dict)  # FAC, POMA, TIS, TPS, ...

    @property
    def speed(self) -> float:
        return self.stride_length / self.stride_time

    @property
    def n_samples(self) -> int:
        return len(next(iter(self.angles.values())))

    def keys(self) -> list[str]:
        return [f"{leg}_{j}" for leg in LEGS for j in JOINT_ORDER]

    def at_phase(self, phase: float) -> np.ndarray:
        """Joint targets (6,) at phase in [0, 1), linear interpolation, periodic."""
        x = (phase % 1.0) * (self.n_samples - 1)
        i0 = int(np.floor(x))
        i1 = (i0 + 1) % self.n_samples
        w = x - i0
        return np.array([(1 - w) * self.angles[k][i0] + w * self.angles[k][i1]
                         for k in self.keys()])

    def velocity_at_phase(self, phase: float, dphase: float = 1e-3) -> np.ndarray:
        """Joint velocities (rad/s) by central difference over the cycle."""
        d = self.at_phase(phase + dphase) - self.at_phase(phase - dphase)
        return d / (2 * dphase * self.stride_time)

    def mirror_healthy(self) -> "ReferenceGait":
        """Symmetric target: both legs follow the non-paretic leg, half a cycle apart.
        This is the 'contralateral mirroring' target the exoskeleton aims for."""
        n = self.n_samples
        ang = dict(self.angles)
        for j in JOINT_ORDER:
            ang[f"P_{j}"] = np.roll(self.angles[f"N_{j}"], n // 2)
        return ReferenceGait(self.sid, ang, self.stride_time, self.stride_length,
                             mirrored=True, body=self.body, chars=self.chars)

    # --- small JSON export, so the simulation doesn't need the 2.9 GB dataset ---
    def to_json(self, path: str | Path) -> None:
        d = {"sid": self.sid, "stride_time": self.stride_time,
             "stride_length": self.stride_length, "chars": self.chars,
             "body": asdict(self.body) if self.body else None,
             "angles_rad": {k: np.round(v, 6).tolist() for k, v in self.angles.items()}}
        Path(path).write_text(json.dumps(d))

    @classmethod
    def from_json(cls, path: str | Path, mirror: bool = False) -> "ReferenceGait":
        d = json.loads(Path(path).read_text())
        ref = cls(d["sid"], {k: np.asarray(v) for k, v in d["angles_rad"].items()},
                  d["stride_time"], d["stride_length"],
                  body=BodyModel(**d["body"]) if d["body"] else None, chars=d["chars"])
        return ref.mirror_healthy() if mirror else ref


REFERENCE_DIR = Path(__file__).resolve().parents[3] / "data" / "references"


def reference_path(sid: int) -> Path:
    return REFERENCE_DIR / f"sid_{sid:02d}.json"


def get_reference(sid: int, mirror: bool = False) -> ReferenceGait:
    """Loads the exported JSON reference (shipped in data/references/)."""
    return ReferenceGait.from_json(reference_path(sid), mirror=mirror)


def load_reference(sid: int, dataset=None, mirror: bool = False) -> ReferenceGait:
    """Builds the reference from the full .mat dataset (needs h5py and the file)."""
    from ..data import Dataset
    from ..gait import measured_step_lengths

    own = dataset is None
    ds = dataset or Dataset()
    try:
        pp = ds._group("PsideSegm_PsideData", sid)
        pn = ds._group("PsideSegm_NsideData", sid)
        tilt = np.nanmean(pp["PelvisAngles"]["x"][()], axis=0)

        def mean(g, var):
            return np.nanmean(np.atleast_2d(g[var]["x"][()]), axis=0)

        angles = {}
        for leg, g in (("P", pp), ("N", pn)):
            angles[f"{leg}_hip"] = np.radians(mean(g, "HipAngles") - tilt)
            angles[f"{leg}_knee"] = np.radians(mean(g, "KneeAngles"))
            angles[f"{leg}_ankle"] = np.radians(mean(g, "AnkleAngles"))
        angles = {k: _fill(v) for k, v in angles.items()}

        subject = ds.subject(sid)
        ev = subject.events
        rate = float(ds._group("meas_char", sid)["VideoFrameRate"][()].ravel()[0])
        stride_time = float(np.nanmean((ev["P_ICstop"] - ev["P_ICstart"]) / rate))
        p_step, n_step = measured_step_lengths(subject)
        stride_length = float(np.nanmean(p_step) + np.nanmean(n_step))
    finally:
        if own:
            ds.close()
    ref = ReferenceGait(sid, angles, stride_time, stride_length, body=subject.body,
                        chars={k: subject.chars.get(k) for k in ("FAC", "POMA", "TIS", "TPS", "Age", "LesionLeft")})
    return ref.mirror_healthy() if mirror else ref


def _fill(x: np.ndarray) -> np.ndarray:
    nan = np.isnan(x)
    if nan.any() and not nan.all():
        i = np.arange(len(x))
        x = x.copy()
        x[nan] = np.interp(i[nan], i[~nan], x[~nan])
    return x
