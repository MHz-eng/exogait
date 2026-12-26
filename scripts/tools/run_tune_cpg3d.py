"""Tune the human-like CPG walker (3D body) towards healthy human gait.

Press Run (VS Code: the ▶ button top-right, IDLE: F5) or double-click this file.
Same as: python experiments/cpg_tune_human.py ...
A tuned set is already included, so you only need this for a different patient or a new idea.
Takes about 1-2 hours with the defaults below. It saves as it goes: stop it any time and use
START_FROM = SAVE_TO to continue.
"""
from _runner import run_experiment, start, to_args

# ---------------- settings: edit these, then press Run ----------------
SUBJECT = 2             # patient 1-50 (body size and mass)
COUPLING = "commissural"   # left/right coupling: "commissural" or "matsuoka" (w_lr)
START_FROM = "results/phase2/cpg3d_params.json"   # or None to search from scratch
RANDOM_CANDIDATES = 0   # random search first (use 1200 when START_FROM = None)
GENERATIONS = 200       # CMA-ES rounds of 24 candidates
FIRST_STEP = 0.08       # how far to look around the start (0.15 from scratch)
SAVE_TO = "results/phase2/cpg3d_params_new.json"
# ----------------------------------------------------------------------


def main():
    run_experiment("cpg_tune_human", to_args(subject=SUBJECT, coupling=COUPLING, start=START_FROM,
                                             random=RANDOM_CANDIDATES, generations=GENERATIONS,
                                             sigma=FIRST_STEP, out=SAVE_TO))


if __name__ == "__main__":
    start(__file__, main)
