"""Watch the Phase 2 CPG walk: live in the MuJoCo viewer, or saved as a video. Logs every episode.

Press Run (VS Code: the ▶ button top-right, IDLE: F5) or double-click this file.
Same as: python experiments/rollout.py --controller cpg --rhythm matsuoka ...
"""
from _runner import run_experiment, start, to_args

# ---------------- settings: edit these, then press Run ----------------
SUBJECT = 2             # patient 1-50
PARAMS = "results/phase2/cpg_params.json"   # tuned CPG parameters
EPISODES = 3
SEED = 0
LIVE = True             # True = watch in the MuJoCo viewer in real time
VIDEO = None            # or a file name, e.g. "videos/cpg_walk.mp4" (then LIVE is ignored)
CAMERA = "wide"         # "side" or "wide"
SECONDS = None          # None = EPISODES x 20 s, or a clip length in seconds
# ----------------------------------------------------------------------


def main():
    if VIDEO:
        from pathlib import Path
        Path(VIDEO).parent.mkdir(parents=True, exist_ok=True)
    run_experiment("rollout", to_args(subject=SUBJECT, controller="cpg", rhythm="matsuoka", cpg_params=PARAMS,
                                      episodes=EPISODES, seed=SEED, video=VIDEO, live=LIVE and not VIDEO,
                                      camera=CAMERA, seconds=SECONDS, out=f"logs/phase2/walk_s{SUBJECT:02d}"))


if __name__ == "__main__":
    start(__file__, main)
