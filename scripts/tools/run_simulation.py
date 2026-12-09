"""Run the physics simulation, log every episode to CSV, and optionally watch it or save a video.
No training needed (with TRAINED_RUN = None the joints follow the recorded gait through PD servos).

Press Run (VS Code: the ▶ button top-right, IDLE: F5) or double-click this file.
Same as: python experiments/rollout.py --subject 2 ...
Logs go to logs/phaseN/<name>/episode_XXXX.csv and summary.csv. Plot them with run_plot_episode.py.
"""
from _runner import run_experiment, start, to_args

# ---------------- settings: edit these, then press Run ----------------
SUBJECT = 2             # patient 1-50
MIRROR = False          # True = symmetric 'healthy mirror' target gait
MODEL = "stick"         # "stick" or "human"
EXO = "none"            # "none", "off" (worn, unpowered) or "pid" (human model)
WEAK = 1.0              # paretic-side strength: 1.0 = normal, 0.4 = 40 %
CONTROLLER = "cpg"      # "cpg" (rhythm only), "rl" or "hybrid" (these two need TRAINED_RUN)
TERRAIN = "flat"
EPISODES = 3
SEED = 0

LIVE = True             # True = watch in the MuJoCo viewer in real time
VIDEO = None            # or a file name, e.g. "videos/playback.mp4" (then LIVE is ignored)
CAMERA = "wide"         # "side", "wide" or "front3q" (front3q needs MODEL = "human")
SECONDS = None          # None = EPISODES x 20 s, or a clip length in seconds
HD = False              # True = 1920x1080 video

TRAINED_RUN = None      # None = no policy, or a run folder, e.g. "logs/phase3/runs/s02_patient_seed0"
                        # (then the settings above come from that run's config.json)
# ----------------------------------------------------------------------


def main():
    if VIDEO:
        from pathlib import Path
        Path(VIDEO).parent.mkdir(parents=True, exist_ok=True)
    args = to_args(subject=SUBJECT, mirror=MIRROR, model=MODEL, exo=EXO, weak=WEAK, controller=CONTROLLER,
                   terrain=TERRAIN, episodes=EPISODES, seed=SEED, video=VIDEO,
                   live=LIVE and not VIDEO, camera=CAMERA, seconds=SECONDS, hd=HD, run=TRAINED_RUN)
    run_experiment("rollout", args)


if __name__ == "__main__":
    start(__file__, main)
