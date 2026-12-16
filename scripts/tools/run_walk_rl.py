"""Watch the Phase 3 RL-only policy walk: live in the MuJoCo viewer, or saved as a video. Logs every episode.

Press Run (VS Code: the ▶ button top-right, IDLE: F5) or double-click this file.
Same as: python experiments/rollout.py --run results/phase3/policy ...
"""
from _runner import run_experiment, start, to_args

# ---------------- settings: edit these, then press Run ----------------
POLICY = "results/phase3/policy"   # the trained policy, or a run folder in logs/phase3/runs/
EPISODES = 3
SEED = 1000             # starting states; 1000+ are ones the policy never trained on
LIVE = True             # True = watch in the MuJoCo viewer in real time
VIDEO = None            # or a file name, e.g. "videos/rl_walk.mp4" (then LIVE is ignored)
CAMERA = "wide"         # "side" or "wide"
SECONDS = None          # None = EPISODES x 20 s, or a clip length in seconds
# ----------------------------------------------------------------------


def main():
    if VIDEO:
        from pathlib import Path
        Path(VIDEO).parent.mkdir(parents=True, exist_ok=True)
    run_experiment("rollout", to_args(run=POLICY, episodes=EPISODES, seed=SEED, video=VIDEO,
                                      live=LIVE and not VIDEO, camera=CAMERA, seconds=SECONDS,
                                      out="logs/phase3/watch"))


if __name__ == "__main__":
    start(__file__, main)
