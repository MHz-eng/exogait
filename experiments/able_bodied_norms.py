"""Healthy walking norms from the able-bodied half of the project's dataset (138 adults).

    python experiments/able_bodied_norms.py --able <able-bodied .mat> [--stroke <stroke .mat>]

Reads MAT_normalizedData_AbleBodiedAdults_v06-03-23.mat (Van Criekinge et al. 2023, 6.2 GB, Figshare
collection 6503791) and measures every subject the way assess.py measures a simulated walk, including
the sideways quantities the 3D walker needs. Only needed once: the results are small files that ship
with the project:

    data/norms/able_bodied_subjects.csv   one row per subject
    data/norms/able_bodied_curves.json    mean and SD curves (101 points, 0 = own heel strike)
    data/norms/stroke_subjects.csv        the same measures on the paretic leg (with --stroke)

Angles are converted to the simulation's convention (thigh from vertical, abduction +, internal
rotation +, inversion +). Curves and percentiles use the subjects walking at 0.9-1.4 m/s, the
speeds of the simulated walkers.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
G = 9.81
CURVES = ("thigh", "knee", "ankle", "hip_abd", "hip_rot", "pelvis_roll", "trunk_roll", "pelvis_yaw",
          "grf_z", "grf_y", "ankle_moment", "hip_abd_moment")


def _2d(a) -> np.ndarray:
    a = np.asarray(a, float)
    return a.reshape(1, -1) if a.ndim == 1 else a


def _leg(f, S, sid, own, other, both, ev, o, c, leg_length, rate):
    """Measures and curves of one leg. o, c: event prefixes of this leg and the other."""
    g, n, b = (f[S[k][sid, 0]] for k in (own, other, both))
    get = lambda grp, k, a: _2d(grp[k][a][()])
    tilt = get(g, "PelvisAngles", "x")
    a = {"thigh": get(g, "HipAngles", "x") - tilt, "knee": get(g, "KneeAngles", "x"),
         "ankle": get(g, "AnkleAngles", "x"), "hip_abd": -get(g, "HipAngles", "y"),
         "hip_rot": get(g, "HipAngles", "z"), "pelvis_roll": get(g, "PelvisAngles", "y"),
         "trunk_roll": get(g, "ThoraxAngles", "y"), "pelvis_yaw": get(g, "PelvisAngles", "z"),
         "grf_z": get(g, "GroundReactionForce", "z") / G, "grf_y": get(g, "GroundReactionForce", "y") / G,
         "ankle_moment": get(g, "AnkleMoment", "x"), "hip_abd_moment": get(g, "HipMoment", "y")}
    plate = np.nan_to_num(np.nanmax(a["grf_z"], axis=1), nan=0) > 0.8        # stride landed on a force plate
    for k in ("grf_z", "grf_y", "ankle_moment", "hip_abd_moment"):
        a[k] = np.where(plate[:, None], a[k], np.nan)
    T = (ev[f"{o}_ICstop"] - ev[f"{o}_ICstart"]) / rate
    heel = {k: get(g, "HEE", k) / 1000 for k in "xyz"}
    heel_o = {k: get(n, "HEE", k) / 1000 for k in "xyz"}
    com = {k: get(b, "CentreOfMass", k) / 1000 for k in "xyz"}
    shoulder, hip = ({k: get(g, n_, k) / 1000 for k in "xz"} for n_ in ("SHO", "FEP"))
    m = min(len(T), len(heel["x"]), len(com["y"]), len(shoulder["x"]), len(hip["x"]))
    T = T[:m]
    d = {k: [] for k in ("step_width_cm", "com_lat_range_cm", "com_excursion_cm", "xcom_offset_cm",
                         "heel_strike_speed_ms", "speed_ms", "min_foot_gap_cm", "trunk_lean_deg")}
    for i in range(m):
        if not 0.6 < T[i] < 2.5:
            continue
        dt = T[i] / 1000
        fwd = np.sign(com["x"][i, -1] - com["x"][i, 0])
        side = np.sign(heel["y"][i, 0] - heel_o["y"][i, 0])      # which way this foot lies
        d["speed_ms"].append(abs(heel["x"][i, -1] - heel["x"][i, 0]) / T[i])
        d["step_width_cm"].append(abs(heel["y"][i, 0] - heel_o["y"][i, 0]) * 100)
        y = com["y"][i]
        drift = np.linspace(y[0], y[-1], len(y))
        d["com_lat_range_cm"].append(np.ptp(y - drift) * 100)
        # trunk lean, hip joint to shoulder: comparable with a one-piece trunk
        d["trunk_lean_deg"].append(np.degrees(np.arctan2(fwd * np.nanmean(shoulder["x"][i] - hip["x"][i]),
                                                         np.nanmean(shoulder["z"][i] - hip["z"][i]))))
        d["com_excursion_cm"].append(np.ptp(com["z"][i]) * 100)
        # sideways distance from the extrapolated centre of mass to the foot at heel strike
        vy = (y[30] - y[0]) / (30 * dt)
        xcom = y[0] + vy / math.sqrt(G / (1.1 * leg_length))
        d["xcom_offset_cm"].append(side * (heel["y"][i, 0] - xcom) * 100)
        k = max(2, int(round(0.02 / dt)))
        d["heel_strike_speed_ms"].append(-(heel["z"][i, -1] - heel["z"][i, -1 - k]) / (k * dt))
        d["min_foot_gap_cm"].append(np.nanmin(side * (heel["y"][i] - heel_o["y"][i])) * 100)
    with np.errstate(all="ignore"):
        cur = {k: np.nanmean(v, axis=0)[::10] for k, v in a.items()}
        r = {k: float(np.nanmedian(v)) if len(v) else np.nan for k, v in d.items()}
        r["stride_time_s"] = float(np.nanmean(T))
        r["cadence_steps_min"] = 120 / r["stride_time_s"]
        r["stance_pct"] = float(np.nanmean(ev[f"{o}_TOnorm"])) / 10
        ds1 = float(np.nanmean(ev[f"{o}_TO_cntnorm"])) / 10 if f"{o}_TO_cntnorm" in ev else np.nan
        r["contra_toe_off_pct"] = ds1
        ic = float(np.nanmean(ev[f"{o}_IC_cntnorm"])) / 10 if f"{o}_IC_cntnorm" in ev else np.nan
        r["double_support_pct"] = ds1 + r["stance_pct"] - ic
        r["knee_at_contact_deg"] = cur["knee"][0]
        j = int(np.argmax(cur["knee"][:26]))
        r["knee_lr_peak_deg"], r["knee_lr_peak_time_pct"] = cur["knee"][j], j
        r["knee_swing_peak_deg"] = cur["knee"].max()
        r["thigh_ext_peak_deg"], r["thigh_flex_peak_deg"] = cur["thigh"].min(), cur["thigh"].max()
        to = int(round(r["stance_pct"]))               # push-off: within 10 % of the stride around toe-off
        r["ankle_pf_peak_deg"], r["ankle_df_peak_deg"] = cur["ankle"][to - 10:to + 11].min(), cur["ankle"][5:60].max()
        r["ankle_swing_peak_deg"] = cur["ankle"][to + 10:].max()
        r["hip_add_stance_deg"] = -cur["hip_abd"][:60].min()
        r["hip_abd_swing_deg"] = cur["hip_abd"][55:].max()
        r["trunk_roll_range_deg"], r["pelvis_roll_range_deg"] = np.ptp(cur["trunk_roll"]), np.ptp(cur["pelvis_roll"])
        r["pelvis_yaw_range_deg"], r["hip_rot_range_deg"] = np.ptp(cur["pelvis_yaw"]), np.ptp(cur["hip_rot"])
        r["grf_peak_bw"] = float(np.nanmean(np.nanmax(a["grf_z"], axis=1))) if plate.any() else np.nan
        r["ankle_moment_peak"] = cur["ankle_moment"].max()
        r["hip_abd_moment_peak"] = cur["hip_abd_moment"].max()
    return r, cur


def subject(job):
    path, sid, stroke = job
    import warnings
    warnings.simplefilter("ignore")
    with h5py.File(path, "r") as f:
        S = f["Sub"]
        ch = {k: float(v[()].ravel()[0]) for k, v in f[S["sub_char"][sid, 0]].items()}
        ev = {k: v[()].ravel() for k, v in f[S["events"][sid, 0]].items()}
        rate = float(f[S["meas_char"][sid, 0]]["VideoFrameRate"][()].ravel()[0])
        sides = [("P", "N")] if stroke else [("L", "R"), ("R", "L")]
        rows, curves = [], []
        for o, c in sides:
            seg = f"{o}sideSegm_"
            try:
                r, cur = _leg(f, S, sid, f"{seg}{o}sideData", f"{seg}{c}sideData", f"{seg}BsideData", ev,
                              o, c, ch["LegLength"] / 1000, rate)
            except (KeyError, ValueError, IndexError) as e:
                print(f"subject {sid + 1} side {o}: skipped ({type(e).__name__}: {e})")
                continue
            rows.append(r)
            curves.append(cur)
    if not rows:
        return None
    row = {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}
    cur = {k: np.nanmean([c[k] for c in curves], axis=0) for k in curves[0]}
    return {"sid": sid + 1, **{k: ch.get(k) for k in ("Age", "Height", "Weight", "LegLength")}, **row}, cur


def run(path: Path, stroke: bool, workers: int):
    with h5py.File(path, "r") as f:
        n = f["Sub"]["sub_char"].shape[0]
    with mp.Pool(workers) as pool:
        out = [r for r in pool.map(subject, [(str(path), i, stroke) for i in range(n)], chunksize=2) if r]
    return pd.DataFrame([r for r, _ in out]), [c for _, c in out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--able", type=Path, required=True)
    ap.add_argument("--stroke", type=Path)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "norms")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    df, curves = run(a.able, False, a.workers)
    df.round(3).to_csv(a.out / "able_bodied_subjects.csv", index=False)
    sel = (df.speed_ms > 0.9) & (df.speed_ms < 1.4)
    used = [c for c, s in zip(curves, sel) if s]
    cj = {"n_subjects": int(sel.sum()), "speed_range_ms": [0.9, 1.4],
          "note": "deg; grf in body weights; moments in Nm/kg; 0-100 % of the stride from own heel strike"}
    with np.errstate(all="ignore"):
        for k in CURVES:
            x = np.array([c[k] for c in used])
            cj[k] = {"mean": np.nanmean(x, 0).round(4).tolist(), "sd": np.nanstd(x, 0).round(4).tolist()}
    (a.out / "able_bodied_curves.json").write_text(json.dumps(cj))
    q = df[sel].drop(columns=["sid"]).quantile([0.05, 0.5, 0.95]).T
    print(f"able-bodied: {len(df)} subjects, {int(sel.sum())} at 0.9-1.4 m/s")
    print(q.round(2).to_string())
    if a.stroke:
        ds, _ = run(a.stroke, True, a.workers)
        ds.round(3).to_csv(a.out / "stroke_subjects.csv", index=False)
        print(f"\nstroke, paretic leg: {len(ds)} subjects")
        print(ds.drop(columns=["sid"]).quantile([0.05, 0.5, 0.95]).T.round(2).to_string())


if __name__ == "__main__":
    main()
