"""Gait metrics, ported from the MATLAB scripts.

These follow the MATLAB definitions exactly so the port can be checked
against the dissertation numbers, even where a definition is a simplification
(noted in the docstrings).
"""
from __future__ import annotations

import numpy as np


def step_length_from_hip(hip_angle_deg: np.ndarray, leg_length: float) -> float:
    """Pendulum estimate of step length from hip flexion/extension extremes.

    MATLAB: leg_length * (sind(max(hip)) + sind(abs(min(hip)))).
    This is a geometric estimate, not a measured step length.
    """
    hip = np.asarray(hip_angle_deg, dtype=float)
    return float(leg_length * (np.sin(np.radians(np.nanmax(hip)))
                               + np.sin(np.radians(abs(np.nanmin(hip))))))


def symmetry_index(a: float, b: float) -> float:
    """|a - b| / mean(a, b) * 100, the MATLAB 'asymmetry' formula."""
    return float(abs(a - b) / ((a + b) / 2.0) * 100.0)


def step_asymmetry(hip_paretic: np.ndarray, hip_nonparetic: np.ndarray,
                   leg_length: float) -> float:
    """Step-length asymmetry (%) as reported in Appendix A of the report."""
    return symmetry_index(step_length_from_hip(hip_paretic, leg_length),
                          step_length_from_hip(hip_nonparetic, leg_length))


def mean_abs_gap(paretic: np.ndarray, reference: np.ndarray) -> float:
    """Mean absolute kinematic gap (deg).

    The report describes the gap as an RMSE, but controller_sim.m uses the
    mean absolute error; this matches the code. See rms_gap for the RMSE.
    """
    return float(np.nanmean(np.abs(np.asarray(paretic) - np.asarray(reference))))


def rms_gap(paretic: np.ndarray, reference: np.ndarray) -> float:
    diff = np.asarray(paretic) - np.asarray(reference)
    return float(np.sqrt(np.nanmean(diff ** 2)))


def gap_reduction(baseline_gap: float, residual_gap: float) -> float:
    """Percentage gap reduction: 100 * (1 - residual / baseline)."""
    return float(100.0 * (1.0 - residual_gap / baseline_gap))


def measured_step_lengths(subject) -> tuple[np.ndarray, np.ndarray]:
    """Step lengths (m) measured from heel markers, per paretic-segmented stride.

    Each stride runs from paretic initial contact (IC) to the next paretic IC.
    - Paretic step: heel-to-heel A-P distance at the closing paretic IC (sample 1001).
    - Non-paretic step: heel-to-heel A-P distance at the contralateral
      (non-paretic) IC inside the stride, located from the event frames.
    Not part of the MATLAB code; added as a measured check on the hip-angle estimate.
    """
    ev = subject.events
    start, stop, ic_cnt = ev["P_ICstart"], ev["P_ICstop"], ev["P_IC_cnt"]
    hp, hn = subject.heel_x["P"], subject.heel_x["N"]
    n = min(len(start), hp.shape[0], hn.shape[0])
    last = hp.shape[1] - 1
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = (ic_cnt[:n] - start[:n]) / (stop[:n] - start[:n])
    valid = np.isfinite(frac)  # strides with a missing event are dropped (NaN)
    idx = np.clip(np.round(np.where(valid, frac, 0) * last).astype(int), 0, last)
    rows = np.arange(n)
    paretic = np.abs(hp[:n, -1] - hn[:n, -1]) / 1000.0
    nonparetic = np.where(valid, np.abs(hp[rows, idx] - hn[rows, idx]) / 1000.0, np.nan)
    return paretic, nonparetic


def measured_step_asymmetry(subject) -> float:
    p, n = measured_step_lengths(subject)
    return symmetry_index(float(np.nanmean(p)), float(np.nanmean(n)))
