"""Play a patient's recorded gait on the model, with no physics (a quick look before anything else).

Press Run (VS Code: the ▶ button top-right, IDLE: F5) or double-click this file.
Same as: python experiments/view_reference.py --subject 2
"""
from _runner import run_experiment, start, to_args

# ---------------- settings: edit these, then press Run ----------------
SUBJECT = 2             # patient 1-50 (2 = FAC 4, easiest)
MIRROR = False          # True = symmetric 'healthy mirror' target gait
MODEL = "stick"         # "stick" or "human"
SHOW_EXO = False        # human model only: draw the exoskeleton
STRIDES = 4             # how many strides to play
VIDEO = None            # None = open the MuJoCo viewer, or a file name, e.g. "videos/ref_s02.mp4"
# ----------------------------------------------------------------------


def main():
    if VIDEO:
        from pathlib import Path
        Path(VIDEO).parent.mkdir(parents=True, exist_ok=True)
    run_experiment("view_reference", to_args(subject=SUBJECT, mirror=MIRROR, model=MODEL,
                                             exo=SHOW_EXO, strides=STRIDES, video=VIDEO))


if __name__ == "__main__":
    start(__file__, main)
