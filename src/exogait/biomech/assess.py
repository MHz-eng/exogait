"""Measure a walking trace against HUMAN_WALKING and list abnormal events.

A trace is a dict of equal-length 1D arrays sampled at the physics rate (1 kHz; 50 Hz
is too coarse to see a 20-60 ms bounce):
  t                          s
  load_P, load_N             vertical GRF per foot, body weights
  knee_P, knee_N             rad, flexion +
  thigh_P, thigh_N           rad, thigh from vertical, + forward
  ankle_P, ankle_N           rad, dorsiflexion +
  heel_vz_P, heel_vz_N       m/s, heel vertical velocity (optional)
  torso_height, pitch        m, rad
record.TraceRecorder makes one, with more (centre of mass, ankle torque and, in 3D, roll, yaw,
foot and hip positions); the measures that need those are added when they are there.
"""
from __future__ import annotations

import numpy as np

from .norms import HUMAN_WALKING
from .rules import DEFAULT_RULES, BiomechRules

REAL_SWING_S = 0.10   # an air gap shorter than this is a bounce, not a swing
CHATTER_S = 0.005     # contact flicker shorter than this is solver noise, not a bounce


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, end) index pairs of True runs, end exclusive."""
    m = np.concatenate([[False], mask, [False]]).astype(int)
    d = np.diff(m)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def _down(t, load, rules) -> np.ndarray:
    """Foot loaded, with air gaps shorter than CHATTER_S filled in."""
    down = load > rules.contact_bw
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 1e-3
    for s, e in _runs(~down):
        if 0 < s and e < len(down) and (e - s) * dt < CHATTER_S:
            down[s:e] = True
    return down


def _leg_events(t, load, rules):
    """Heel strikes (after a real swing), toe-offs (start of a real swing), and bounces."""
    down = _down(t, load, rules)
    air = _runs(~down)
    strikes, toe_offs, bounces = [], [], []
    for s, e in air:
        if s == 0 or e >= len(t):
            continue
        if t[e] - t[s] >= REAL_SWING_S:
            toe_offs.append(s)
            strikes.append(e)
        else:
            bounces.append(s)
    return np.array(strikes, int), np.array(toe_offs, int), np.array(bounces, int)


def assess_trace(tr: dict, rules: BiomechRules = DEFAULT_RULES, skip_s: float = 2.0) -> dict:
    """Metrics (same keys as HUMAN_WALKING) plus event lists. Ignores the first skip_s s."""
    t = np.asarray(tr["t"])
    keep = t >= t[0] + skip_s
    tr = {k: np.asarray(v)[keep] for k, v in tr.items()}
    t = tr["t"]
    if len(t) < 100:
        return {k: np.nan for k in HUMAN_WALKING}
    dt = float(np.median(np.diff(t)))
    lp, ln = tr["load_P"], tr["load_N"]
    down_p, down_n = _down(t, lp, rules), _down(t, ln, rules)
    ev = {leg: _leg_events(t, tr[f"load_{leg}"], rules) for leg in "PN"}
    m: dict = {}
    m["flight_pct"] = float(np.mean(~down_p & ~down_n) * 100)
    flights = _runs(~down_p & ~down_n)
    m["flight_events"] = len(flights)
    m["flight_ms_max"] = float(max((e - s) for s, e in flights) * dt * 1000) if flights else 0.0

    strides = []
    for leg in "PN":
        st = ev[leg][0]
        strides += list(np.diff(t[st]))
    strides = np.array([s for s in strides if 0.3 < s < 4.0])
    T = float(np.median(strides)) if len(strides) else np.nan
    n_strides = max(1, len(ev["P"][0]) + len(ev["N"][0])) / 2
    m["stride_time_s"] = T
    m["cadence_steps_min"] = 120.0 / T if np.isfinite(T) else np.nan
    m["stride_cv_pct"] = float(np.std(strides) / np.mean(strides) * 100) if len(strides) > 2 else np.nan
    m["rebounds_per_stride"] = (len(ev["P"][2]) + len(ev["N"][2])) / n_strides
    m["double_support_pct"] = float(np.mean(down_p & down_n) * 100)
    m["stance_pct"] = float((np.mean(down_p) + np.mean(down_n)) / 2 * 100)
    m["grf_peak_bw"] = float(np.percentile(np.maximum(lp, ln), 99.5))

    per = {k: [] for k in ("contra_toe_off_pct", "lead_load_at_toe_off_bw", "knee_at_contact_deg",
                           "knee_lr_peak_deg", "knee_lr_peak_time_pct", "heel_strike_speed_ms",
                           "impact_peak_bw")}
    for leg, other in (("P", "N"), ("N", "P")):
        strikes = ev[leg][0]
        other_toe = ev[other][1]
        knee, load = tr[f"knee_{leg}"], tr[f"load_{leg}"]
        for i in strikes:
            if not np.isfinite(T):
                break
            w = int(round(0.25 * T / dt))
            if i + w >= len(t):
                continue
            per["knee_at_contact_deg"].append(np.degrees(knee[i]))
            j = int(np.argmax(knee[i:i + w]))
            per["knee_lr_peak_deg"].append(np.degrees(knee[i + j]))
            per["knee_lr_peak_time_pct"].append(j * dt / T * 100)
            per["impact_peak_bw"].append(float(load[i:i + w].max()))
            if f"heel_vz_{leg}" in tr:
                per["heel_strike_speed_ms"].append(float(-tr[f"heel_vz_{leg}"][max(0, i - 2)]))
            nxt = other_toe[(other_toe >= i) & (other_toe < i + int(0.5 * T / dt))]
            if len(nxt):
                k = nxt[0]
                per["contra_toe_off_pct"].append((t[k] - t[i]) / T * 100)
                per["lead_load_at_toe_off_bw"].append(float(load[k]))
    for k, v in per.items():
        m[k] = float(np.median(v)) if v else np.nan

    if "x" in tr:
        m["speed_ms"] = float((tr["x"][-1] - tr["x"][0]) / (t[-1] - t[0]))
    if "ankle_tau_P" in tr:
        m["ankle_moment_peak"] = float(np.median([np.percentile(tr[f"ankle_tau_{l}"], 99) for l in "PN"]))
        m["ankle_df_peak_deg"] = float(np.degrees(np.median(
            [np.percentile(tr[f"ankle_{l}"][(down_p if l == "P" else down_n)], 99) for l in "PN"])))
    if "roll" in tr:
        m.update(_lateral(tr, t, ev))
    m["knee_swing_peak_deg"] = float(np.degrees(np.median([tr["knee_P"].max(), tr["knee_N"].max()])))
    m["thigh_ext_peak_deg"] = float(np.degrees(np.median([np.percentile(tr[f"thigh_{l}"], 1) for l in "PN"])))
    m["thigh_flex_peak_deg"] = float(np.degrees(np.median([np.percentile(tr[f"thigh_{l}"], 99) for l in "PN"])))
    # Push-off is read around toe-off only: the ankle also plantarflexes at landing, and a minimum over
    # the whole stride would let that pass for a push-off.
    pf, swing = [], []
    if np.isfinite(T):
        w = int(round(0.1 * T / dt))
        for leg in "PN":
            a = np.degrees(tr[f"ankle_{leg}"])
            strikes, toe_offs, _ = ev[leg]
            for i in toe_offs:
                nxt = strikes[strikes > i]
                if i >= w and i + w < len(a):
                    pf.append(a[i - w:i + w + 1].min())
                if len(nxt) and nxt[0] > i + w:
                    swing.append(a[i + w:nxt[0]].max())
    m["ankle_pf_peak_deg"] = float(np.median(pf)) if pf else np.nan
    m["ankle_swing_peak_deg"] = float(np.median(swing)) if swing else np.nan
    if "com_z" in tr:       # the centre of mass itself when it was recorded, else the hip height
        tr["torso_height"] = tr["com_z"]
    m["com_excursion_cm"] = float((np.percentile(tr["torso_height"], 99) - np.percentile(tr["torso_height"], 1)) * 100)
    m["trunk_lean_deg"] = float(np.degrees(np.mean(tr["pitch"])))
    m["trunk_pitch_range_deg"] = float(np.degrees(np.percentile(tr["pitch"], 99) - np.percentile(tr["pitch"], 1)))
    return m


def _lateral(tr: dict, t: np.ndarray, ev: dict) -> dict:
    """Sideways and turning measures of a 3D walk (medians over strides), defined as in
    experiments/able_bodied_norms.py so they compare directly with the dataset."""
    out = {k: [] for k in ("step_width_cm", "com_lat_range_cm", "xcom_offset_cm", "trunk_roll_range_deg",
                           "hip_add_stance_deg", "yaw_range_deg", "min_foot_gap_cm")}
    for leg, other, s in (("P", "N", 1.0), ("N", "P", -1.0)):
        st = ev[leg][0]
        gap = s * (tr[f"foot_y_{leg}"] - tr[f"foot_y_{other}"])
        for a, b in zip(st[:-1], st[1:]):
            if not 0.3 < t[b] - t[a] < 4.0:
                continue
            y = tr["com_y"][a:b]
            out["com_lat_range_cm"].append(np.ptp(y - np.linspace(y[0], y[-1], len(y))) * 100)
            out["trunk_roll_range_deg"].append(np.degrees(np.ptp(tr["roll"][a:b])))
            out["yaw_range_deg"].append(np.degrees(np.ptp(tr["yaw"][a:b])))
            out["min_foot_gap_cm"].append(gap[a:b].min() * 100)
            out["hip_add_stance_deg"].append(-np.degrees(tr[f"hip_abd_{leg}"][a:a + int(0.6 * (b - a))].min()))
        for a in st:
            out["step_width_cm"].append(gap[a] * 100)
            out["xcom_offset_cm"].append(s * (tr[f"foot_y_{leg}"][a] - tr["xcom_y"][a]) * 100)
    m = {k: float(np.median(v)) if v else np.nan for k, v in out.items()}
    m["heading_deg"] = float(np.degrees(np.abs(np.mean(tr["yaw"]))))
    m["roll_mean_deg"] = float(np.degrees(np.mean(tr["roll"])))
    return m


def stride_curves(tr: dict, keys=("thigh", "knee", "ankle"), rules: BiomechRules = DEFAULT_RULES,
                  skip_s: float = 2.0) -> dict[str, np.ndarray]:
    """Mean curve over a stride (101 points from own heel strike, both legs pooled), degrees."""
    t = np.asarray(tr["t"])
    keep = t >= t[0] + skip_s
    out = {k: [] for k in keys}
    grid = np.linspace(0, 1, 101)
    for leg in "PN":
        strikes, _, _ = _leg_events(t[keep], np.asarray(tr[f"load_{leg}"])[keep], rules)
        for a, b in zip(strikes[:-1], strikes[1:]):
            if 300 < b - a < 4000:
                for k in keys:
                    x = np.asarray(tr[f"{k}_{leg}"])[keep][a:b]
                    out[k].append(np.degrees(np.interp(grid, np.linspace(0, 1, b - a), x)))
    return {k: np.mean(v, axis=0) if v else np.full(101, np.nan) for k, v in out.items()}


def all_bands(three_d: bool = True) -> dict:
    """Every band that applies: the core ones, the dataset's extra ones and (3D) the sideways ones."""
    from .norms import HUMAN_WALKING_EXTRA, HUMAN_WALKING_LATERAL
    return {**HUMAN_WALKING, **HUMAN_WALKING_EXTRA, **(HUMAN_WALKING_LATERAL if three_d else {})}


def band_table(results: dict[str, dict], keys: list[str] | None = None) -> str:
    """Markdown table: one column per controller, each value marked against the human band."""
    keys = keys or list(HUMAN_WALKING)
    bands = all_bands()
    names = list(results)
    out = ["| Measure | Human | " + " | ".join(names) + " |",
           "|---|---|" + "---|" * len(names)]
    for k in keys:
        b = bands[k]
        cells = []
        for n in names:
            v = results[n].get(k, np.nan)
            flag = b.check(v)
            mark = "" if flag in ("ok", "n/a") else " ✗"
            cells.append(f"{v:.2f}{mark}" if np.isfinite(v) else "n/a")
        out.append(f"| {k} ({b.unit}) | {b.lo:g} to {b.hi:g} | " + " | ".join(cells) + " |")
    return "\n".join(out)
