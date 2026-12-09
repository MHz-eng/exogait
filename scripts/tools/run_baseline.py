"""Milestone 1: baseline gait asymmetry for every subject -> results/phase1/baseline.csv.
Needs the 2.9 GB Figshare .mat in data/ (see README).

Press Run (VS Code: the ▶ button top-right, IDLE: F5) or double-click this file.
"""
from _runner import run_experiment, start, to_args

# ---------------- settings: edit these, then press Run ----------------
SUBJECTS = None         # None = all 50, or a list, e.g. [1, 2, 3, 4]
OUT_CSV = "results/phase1/baseline.csv"
# ----------------------------------------------------------------------


def main():
    run_experiment("baseline", to_args(subjects=SUBJECTS, out=OUT_CSV))


if __name__ == "__main__":
    start(__file__, main)
