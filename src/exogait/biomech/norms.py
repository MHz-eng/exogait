"""Normal adult walking, as bands a simulated gait should fall inside.

Values are for level walking at about 1.0-1.4 m/s (the speed the CPG walker uses).
Sources (textbook values, rounded; see docs/biomech/README.md for the reasoning):
  [P]  Perry & Burnfield, Gait Analysis: Normal and Pathological Function, 2nd ed., 2010
  [W]  Winter, Biomechanics and Motor Control of Human Movement, 4th ed., 2009
  [N]  Nilsson & Thorstensson 1989, Acta Physiol Scand 136:217 (GRF vs speed)
  [S]  Shamaei, Sawicki & Dollar 2013, PLoS ONE 8:e59993 (knee quasi-stiffness)
Angles use the simulation's convention: hip = thigh angle from vertical (+ forward),
knee flexion +, ankle dorsiflexion +. "Design" marks a band chosen for the controller
where the literature gives no hard number.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class NormBand:
    lo: float
    hi: float
    unit: str
    source: str
    meaning: str

    def check(self, value: float) -> str:
        if value is None or not np.isfinite(value):
            return "n/a"
        return "ok" if self.lo <= value <= self.hi else ("low" if value < self.lo else "high")


HUMAN_WALKING: dict[str, NormBand] = {
    # --- timing ----------------------------------------------------------------
    "flight_pct": NormBand(0.0, 0.5, "% of time", "definition",
                           "walking always has a foot on the ground; any flight is abnormal"),
    "rebounds_per_stride": NormBand(0.0, 0.05, "per stride", "[P], definition",
                                    "a landed foot never lifts again before its swing"),
    "double_support_pct": NormBand(16.0, 28.0, "% of stride", "[P]",
                                   "two double-support periods of ~10 % each; longer when slow"),
    "stance_pct": NormBand(58.0, 65.0, "% of stride", "[P]", "stance ~60 %, swing ~40 %"),
    "contra_toe_off_pct": NormBand(8.0, 15.0, "% of stride", "[P]",
                                   "the trailing foot lifts ~10-12 % after the leading heel strikes"),
    "lead_load_at_toe_off_bw": NormBand(0.8, 1.3, "body weights", "[P][W]",
                                        "the trailing foot lifts only once the leading leg carries the body"),
    # --- loading response ------------------------------------------------------
    "grf_peak_bw": NormBand(1.0, 1.3, "body weights", "[N][W]",
                            "first vertical GRF peak at 1.0-1.4 m/s"),
    "knee_at_contact_deg": NormBand(0.0, 10.0, "deg", "[P]", "nearly straight knee at heel strike"),
    "knee_lr_peak_deg": NormBand(12.0, 25.0, "deg", "[P][S]",
                                 "knee flexes ~15-20 deg in loading response (shock absorption)"),
    "knee_lr_peak_time_pct": NormBand(8.0, 20.0, "% of stride", "[P]",
                                      "the stance knee peak comes ~15 % after heel strike"),
    # --- push-off and swing --------------------------------------------------------
    "knee_swing_peak_deg": NormBand(55.0, 70.0, "deg", "[P][W]", "swing knee flexion for toe clearance"),
    "thigh_ext_peak_deg": NormBand(-25.0, -10.0, "deg", "[P]", "trailing-limb angle in terminal stance"),
    "thigh_flex_peak_deg": NormBand(20.0, 35.0, "deg", "[P]", "thigh forward in terminal swing"),
    "ankle_pf_peak_deg": NormBand(-25.0, -10.0, "deg", "[P][W]", "plantarflexion at toe-off (push-off)"),
    # --- whole-body --------------------------------------------------------------
    "cadence_steps_min": NormBand(100.0, 125.0, "steps/min", "[P]", "self-selected cadence at ~1-1.4 m/s"),
    "stride_cv_pct": NormBand(0.0, 4.0, "%", "[P]", "healthy stride-time variability is ~1-3 %"),
    "com_excursion_cm": NormBand(2.0, 6.0, "cm", "[W]", "pelvis/CoM rises and falls ~4-5 cm per step"),
    "trunk_pitch_range_deg": NormBand(0.0, 8.0, "deg", "[P]", "the trunk stays within a few degrees"),
    "heel_strike_speed_ms": NormBand(0.0, 0.5, "m/s", "design",
                                     "the foot is decelerated in terminal swing and set down gently"),
}

# The same idea for the measures the dataset adds: 5th to 95th percentile of the 118 able-bodied adults
# who walked at 0.9-1.4 m/s in this project's dataset [D] (experiments/able_bodied_norms.py ->
# data/norms/able_bodied_subjects.csv). The dataset also confirms the textbook bands above.
HUMAN_WALKING_EXTRA: dict[str, NormBand] = {
    "speed_ms": NormBand(1.0, 1.4, "m/s", "[D]", "comfortable walking speed"),
    "trunk_lean_deg": NormBand(-4.3, 6.9, "deg", "[D]", "average forward lean of the trunk (hip joint to shoulder)"),
    "ankle_df_peak_deg": NormBand(4.9, 18.3, "deg", "[D]", "shank rolls forward over the standing foot"),
    "ankle_swing_peak_deg": NormBand(-4.2, 9.2, "deg", "[D]", "ankle about neutral in swing: toes clear the ground"),
    "ankle_moment_peak": NormBand(1.19, 1.72, "Nm/kg", "[D]", "peak calf (plantarflexor) moment at push-off"),
}
HUMAN_WALKING_LATERAL: dict[str, NormBand] = {
    "step_width_cm": NormBand(3.2, 11.2, "cm", "[D]", "sideways distance between the heels at heel strike"),
    "com_lat_range_cm": NormBand(1.3, 3.7, "cm", "[D]", "side-to-side sway of the centre of mass per stride"),
    "xcom_offset_cm": NormBand(0.0, 3.0, "cm", "[D]",
                               "how far outside the extrapolated centre of mass the foot lands"),
    "trunk_roll_range_deg": NormBand(0.0, 7.2, "deg", "[D]", "side-to-side trunk lean over a stride"),
    "hip_add_stance_deg": NormBand(1.5, 14.0, "deg", "[D]", "stance hip adduction (pelvis over the foot)"),
    "yaw_range_deg": NormBand(0.0, 15.1, "deg", "[D]", "pelvis turning over a stride"),
    "min_foot_gap_cm": NormBand(0.3, 8.4, "cm", "[D]", "closest sideways approach of the heels; never crossed"),
}

# Decision-relevant numbers from the same sources, used by rules.py.
KNEE_QUASI_STIFFNESS_NM_PER_RAD_KG = 3.0   # weight acceptance, ~1.2 m/s [S][W]: ~0.7 Nm/kg over ~15 deg


def stroke_dataset_summary(ref_dir: str | Path = "data/references") -> dict:
    """Paretic-leg numbers from the 50 stroke subjects (each stride starts at paretic heel strike).

    Only the paretic leg is used: the non-paretic curves are averaged on the paretic
    leg's clock, which smears their peaks.
    """
    rows = []
    for f in sorted(Path(ref_dir).glob("sid_*.json")):
        d = json.loads(f.read_text())
        k = np.degrees(np.asarray(d["angles_rad"]["P_knee"]))
        h = np.degrees(np.asarray(d["angles_rad"]["P_hip"]))
        a = np.degrees(np.asarray(d["angles_rad"]["P_ankle"]))
        n = len(k)
        lr = k[: n // 4]
        rows.append({"sid": d["sid"], "speed": d["stride_length"] / d["stride_time"],
                     "stride_time": d["stride_time"], "FAC": d["chars"].get("FAC", np.nan),
                     "knee_at_contact_deg": k[0], "knee_lr_peak_deg": lr.max(),
                     "knee_yield_deg": lr.max() - k[0], "knee_swing_peak_deg": k.max(),
                     "thigh_ext_peak_deg": h.min(), "thigh_flex_peak_deg": h.max(),
                     "ankle_pf_peak_deg": a.min()})
    if not rows:
        return {}
    keys = [k for k in rows[0] if k != "sid"]
    arr = {k: np.array([r[k] for r in rows], float) for k in keys}
    out = {"n": len(rows), "rows": rows,
           "mean": {k: float(np.nanmean(v)) for k, v in arr.items()},
           "sd": {k: float(np.nanstd(v)) for k, v in arr.items()}}
    out["r_speed_vs_knee_yield"] = float(np.corrcoef(arr["speed"], arr["knee_yield_deg"])[0, 1])
    out["r_speed_vs_knee_swing"] = float(np.corrcoef(arr["speed"], arr["knee_swing_peak_deg"])[0, 1])
    return out
