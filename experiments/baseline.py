"""Milestone 1: baseline (uncontrolled) gait asymmetry for every subject.

Writes results/phase1/baseline.csv with, per subject:
- clinical scores (FAC, POMA, TIS, TPS) and anthropometrics,
- step asymmetry exactly as the MATLAB code computes it (hip-angle pendulum estimate),
- step asymmetry measured from heel markers at initial contact,
- baseline kinematic gap per joint (mean |paretic - non-paretic|, stride-averaged curves).

Usage:  python experiments/baseline.py [--subjects 1 2 3 4]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from exogait.data import JOINTS, Dataset, matlab_joint_angles
from exogait.gait import (mean_abs_gap, measured_step_asymmetry,
                          measured_step_lengths, step_asymmetry)

# Appendix A of the dissertation (MATLAB results).
APPENDIX_A_STEP_ASYM = {1: 62.9, 2: 11.8, 3: 23.0, 4: 2.7}


def baseline_row(subject) -> dict:
    body = subject.body
    m = matlab_joint_angles(subject)
    p_steps, n_steps = measured_step_lengths(subject)
    row = {
        "sid": subject.sid,
        **{k: subject.chars.get(k) for k in ("FAC", "POMA", "TIS", "TPS", "Age", "Weight")},
        "lesion": subject.lesion_side,
        "leg_length_m": body.leg_length,
        "n_strides_P": subject.angles["P"]["Hip"].shape[0],
        "n_strides_N": subject.angles["N"]["Hip"].shape[0],
        "step_asym_matlab_pct": step_asymmetry(m["P"]["Hip"], m["N"]["Hip"], body.leg_length),
        "step_asym_measured_pct": measured_step_asymmetry(subject),
        "step_P_measured_m": float(np.nanmean(p_steps)),
        "step_N_measured_m": float(np.nanmean(n_steps)),
    }
    for j in JOINTS:
        row[f"gap_{j.lower()}_deg"] = mean_abs_gap(subject.mean_cycle("P", j),
                                                    subject.mean_cycle("N", j))
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", type=int, nargs="*", help="default: all")
    ap.add_argument("--out", type=Path, default=Path("results/phase1/baseline.csv"))
    args = ap.parse_args()

    rows = []
    with Dataset() as ds:
        for sid in args.subjects or range(1, len(ds) + 1):
            try:
                rows.append(baseline_row(ds.subject(sid)))
            except Exception as e:  # keep going; report which subjects failed
                print(f"sID {sid}: skipped ({type(e).__name__}: {e})")
    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    check = df[df.sid.isin(APPENDIX_A_STEP_ASYM)][["sid", "step_asym_matlab_pct", "step_asym_measured_pct"]]
    check = check.assign(appendix_A=check.sid.map(APPENDIX_A_STEP_ASYM))
    print(check.round(1).to_string(index=False))
    print(f"\n{len(df)} subjects written to {args.out}")


if __name__ == "__main__":
    main()
