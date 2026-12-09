"""Tune the CPG walker's parameters (Phase 2). The result is saved to results\\phase2\\cpg_params.json,
which run_phase2.py and run_walk_cpg.py use.

Press Run (VS Code: the ▶ button top-right, IDLE: F5) or double-click this file.
Same as: python experiments/cpg_tune.py ...
A tuned set is already included, so you only need this to tune for a different patient or speed.
Takes about 20-40 minutes with the defaults below (it uses all but one CPU core).
"""
from _runner import run_experiment, start, to_args

# ---------------- settings: edit these, then press Run ----------------
SUBJECT = 2             # patient 1-50 (body size and mass)
TARGET_SPEED = 0.8      # m/s the search aims for
RANDOM_CANDIDATES = 40  # stage 1: random parameter sets
ROUNDS = 10             # stage 2: refinement rounds (24 candidates each)
SEEDS = 4               # random starts per candidate (more = more robust, slower)
START_FROM = "results/phase2/cpg_params.json"   # or None to start from the built-in defaults
SAVE_TO = "results/phase2/cpg_params.json"      # e.g. "results/phase2/cpg_params_s05.json" to keep the old one
# ----------------------------------------------------------------------


def main():
    from pathlib import Path
    start_from = START_FROM if START_FROM and Path(START_FROM).exists() else None
    run_experiment("cpg_tune", to_args(subject=SUBJECT, target_speed=TARGET_SPEED, random=RANDOM_CANDIDATES,
                                       generations=ROUNDS, seeds=SEEDS, start=start_from, out=SAVE_TO))


if __name__ == "__main__":
    start(__file__, main)
