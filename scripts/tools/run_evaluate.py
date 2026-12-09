"""Watch a trained policy walk and get falls, step asymmetry, exo work and per-joint tracking error.

Press Run (VS Code: the ▶ button top-right, IDLE: F5) or double-click this file.
Same as: python experiments/eval_biped.py logs/phase3/runs/<run>
Results are also written to logs/phase3/runs/<run>/eval.json.
"""
from _runner import run_experiment, start, to_args

# ---------------- settings: edit these, then press Run ----------------
RUN_FOLDER = None       # None = the newest folder in logs/phase3/runs/ that has a model.zip,
                        # or e.g. "logs/phase3/runs/s02_patient_seed0"
EPISODES = 3
VIDEO = None            # None = open the viewer, or a file name, e.g. "videos/walk.mp4"
# ----------------------------------------------------------------------


def main():
    from pathlib import Path
    from _runner import ROOT, newest
    if RUN_FOLDER:
        run = Path(RUN_FOLDER)
    else:
        model = newest("*/model.zip", ROOT / "logs" / "phase3" / "runs")
        run = model.parent if model else None
    if run is None:
        print("No trained runs yet. Run run_train.py first.")
        return
    if VIDEO:
        Path(VIDEO).parent.mkdir(parents=True, exist_ok=True)
    run_experiment("eval_biped", [str(run), *to_args(episodes=EPISODES, video=VIDEO)])


if __name__ == "__main__":
    start(__file__, main)
