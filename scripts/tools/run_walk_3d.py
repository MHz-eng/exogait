"""Watch the 3D walker on any terrain: live in the MuJoCo viewer, or saved as a video.

Press Run (VS Code: the ▶ button top-right, IDLE: F5) or double-click this file.
"""
from _runner import run_experiment, start, to_args

# ---------------- settings: edit these, then press Run ----------------
CONTROLLER = "results/phase3/policy3d_terrain"   # RL only. "results/phase4/policy_hybrid" is the CPG + RL hybrid;
                         # "results/phase3/policy3d_flat" and "results/phase4/policy_flat" never trained on terrain
TERRAIN = "mixed"        # flat, slope, side, rough, obstacles, waves, steps, mixed
DIFFICULTY = 1.0         # 0 to 1 as in training; up to 1.5 is harder than anything it trained on
COURSE = 0               # test course number: change it for different ground
EPISODES = 3
VIDEO = None             # or a file name, e.g. "videos/walk3d.mp4" (then one episode is saved, no viewer)
CAMERA = "front3q"       # for videos: "side", "wide" or "front3q"
# ----------------------------------------------------------------------


def main():
    run_experiment("walk3d_view", [CONTROLLER, *to_args(
        terrain=TERRAIN, difficulty=DIFFICULTY, course=COURSE, episodes=1 if VIDEO else EPISODES,
        video=VIDEO, camera=CAMERA, live=not VIDEO)])


if __name__ == "__main__":
    start(__file__, main)
