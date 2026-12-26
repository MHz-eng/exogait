"""PHASE 3, first part: the RL-only walker on the 2D body and level ground (16 Dec 2026), kept as the earlier baseline.
The current Phase 3 (3D body and terrain) is scripts\\run_phase3.py.

Open this file and press Run (VS Code: the ▶ button top-right, IDLE: F5), or double-click it.

The RL-only controller is a neural network policy and nothing else: no recorded gait, no gait
clock, no CPG. Every 20 ms it reads the body's state (25 numbers: torso height and tilt, joint
angles and speeds, foot contacts, its last action) and outputs 6 joint angle targets. It was
trained with PPO (Stable-Baselines3) and a reward for walking forward at 1 m/s, staying upright
and using little energy. Details: src/exogait/sim/env.py (controller="rl_only").

What it does, in order:
  1. Checks the setup (Python, packages, project files).
  2. Runs all the tests (Phase 1, 2 and 3).
  3. (only if TRAIN = True) trains a new policy with PPO on flat ground and copies it to
     results\\phase3\\policy\\ (the old one moves to results\\phase3\\policy_previous\\).
     A trained policy is already included, so this is optional.
     Raw training runs go to logs\\phase3\\runs\\.
  4. Learning curve of the policy's training run.            -> training_curve.png
  5. Walk: EPISODES episodes of 20 s on flat ground from random starts it never trained on,
     logged and plotted.                                     -> walk\\
  6. Walks the Phase 2 CPG the same way, so both are measured by the same code.
  7. Stability: push test, the same as Phase 2's.
  8. Comparison table: RL only next to the CPG, then PASS or FAIL for each step.

Raw logs go to logs\\phase3\\; the results table and plots are also copied to results\\phase3\\.
Pass criteria: no falls in any 20 s episode, average speed at least 0.5 m/s.
Time: about 5 minutes without training. Training the default 1.5 M steps took 38 minutes on a
4-core cloud machine; expect roughly 30-60 minutes on a laptop. You can stop it any time and the
policy so far is kept and tested.
"""
from _runner import start

# ---------------- settings: edit these, then press Run ----------------
SUBJECT = 2              # patient 1-50 (sets body size and mass)
EPISODES = 10            # walking episodes of 20 s each, from different random starts
RUN_TESTS = True
TRAIN = False            # True = train a new policy first (see the time estimate above)
TIMESTEPS = 1_500_000    # PPO training steps when TRAIN = True (50 steps = 1 s of walking)
N_ENVS = 8               # parallel simulations when training (about your number of CPU cores)
TARGET_SPEED = 1.0       # m/s the reward asks for (the Phase 2 CPG walked at 1.02 m/s)
SEED = 0                 # training seed; change it to train a second, independent policy
COMPARE_CPG = True       # also walk the Phase 2 CPG with the same measures (about 1 minute)
PUSH_TEST = True         # push test (about 1-2 minutes)
SAVE_VIDEO = False       # True = also save logs\phase3\rl_walk.mp4 (10 s clip)
OPEN_PLOTS = True        # open the PNGs when done
WATCH_LIVE_AT_END = False  # True = open the MuJoCo viewer and watch it walk
# ----------------------------------------------------------------------

POLICY = "results/phase3/policy"   # the policy that is tested (training replaces it)
MIN_SPEED = 0.5


def main():
    import json
    import os
    import shutil
    import sys
    import webbrowser

    from _runner import ROOT, run_experiment, save_results, to_args

    out = ROOT / "logs" / "phase3"
    out.mkdir(parents=True, exist_ok=True)
    (out / "phase3_results.json").unlink(missing_ok=True)   # start a fresh results file
    policy = ROOT / POLICY
    PLOTS = [out / "training_curve.png", out / "walk" / "episode_0000.png", out / "walk" / "stick_figures.png",
             (out / "cpg_walk" / "stick_figures.png", "cpg_stick_figures.png")]
    results: list[tuple[str, bool, str]] = []

    def step(title, fn):
        print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78, flush=True)
        try:
            note = fn() or ""
            results.append((title, True, note))
        except SystemExit as e:
            ok = e.code in (0, None)
            results.append((title, ok, "" if ok else f"exit code {e.code}"))
        except Exception as e:  # keep going with the next step
            import traceback
            traceback.print_exc()
            results.append((title, False, f"{type(e).__name__}: {e}"))

    def check_setup():
        import run_check_setup
        run_check_setup.main()
        import mujoco, gymnasium, stable_baselines3, torch  # noqa: F401,E401
    step("1. Check setup", check_setup)

    def tests():
        import pytest
        code = int(pytest.main(["tests", "-q", "-rs", "-p", "no:cacheprovider"]))
        if code != 0:
            raise RuntimeError(f"some tests failed (pytest exit code {code})")
    if RUN_TESTS:
        step("2. Tests", tests)

    def train():
        run = out / "runs" / f"s{SUBJECT:02d}_rlonly_v{TARGET_SPEED:g}_seed{SEED}"
        if run.exists():
            shutil.rmtree(run)
        n_envs = max(1, min(N_ENVS, os.cpu_count() or 1))
        try:
            run_experiment("train_biped", to_args(controller="rl_only", subject=SUBJECT, timesteps=TIMESTEPS,
                                                  n_envs=n_envs, seed=SEED, target_speed=TARGET_SPEED,
                                                  out=str(run)))
        finally:  # stopped early: keep what was learned so far
            if (run / "model.zip").exists():
                if policy.exists():   # keep the previous policy one level back, just in case
                    backup = policy.with_name("policy_previous")
                    if backup.exists():
                        shutil.rmtree(backup)
                    policy.rename(backup)
                    print(f"the previous policy is kept in {backup}")
                shutil.copytree(run, policy, ignore=shutil.ignore_patterns("checkpoints", "*tfevents*", "PPO_*"))
                print(f"copied the trained policy to {policy}")
    if TRAIN:
        step("3. Train the RL-only policy with PPO (flat ground)", train)

    if not (policy / "model.zip").exists():
        print(f"\nNo trained policy in {policy}. Set TRAIN = True and press Run again.")
        sys.exit(1)

    def evaluate(*parts, **extra):
        run_experiment("rl_eval", [str(policy), *to_args(out=str(out), **extra), "--only", *parts])

    def results_json():
        return json.loads((out / "phase3_results.json").read_text())

    step("4. Learning curve", lambda: evaluate("training"))

    def walk():
        evaluate("walk", seeds=EPISODES)
        w = results_json()["walk"]
        if w["falls"] > 0:
            raise RuntimeError(f"fell in {w['falls']} of {w['episodes']} episodes")
        if w["speed_mps"] < MIN_SPEED:
            raise RuntimeError(f"too slow: {w['speed_mps']:.2f} m/s (needs {MIN_SPEED})")
    step("5. Walk on flat ground (logged and plotted)", walk)

    if COMPARE_CPG:
        step("6. Walk the Phase 2 CPG with the same code and starts (for the comparison)",
             lambda: evaluate("cpg", seeds=EPISODES))

    if PUSH_TEST:
        step("7. Stability: push test", lambda: evaluate("stability"))

    if SAVE_VIDEO:
        step("Video", lambda: run_experiment("rollout", to_args(
            run=str(policy), episodes=1, seconds=10, camera="wide", video=str(out / "rl_walk.mp4"),
            out=str(out / "video_log"))))

    step("8. Results: RL only vs CPG only", lambda: evaluate("compare"))

    if WATCH_LIVE_AT_END:
        step("Live viewer (close the window to finish)", lambda: run_experiment("rollout", to_args(
            run=str(policy), episodes=1, live=True, out=str(out / "live"))))

    def keep():
        dest = save_results("phase3", [out / "phase3_results.txt", out / "phase3_results.json", *PLOTS])
        print(f"copied the results table and plots to {dest}")
    step("Save results", keep)

    print("\n" + "=" * 78 + "\nPHASE 3 SUMMARY\n" + "=" * 78)
    for title, ok, note in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {title}" + (f"  ({note})" if note and not ok else ""))
    print(f"\nRaw logs: {out}\nResults:  {ROOT / 'results' / 'phase3'}")
    all_ok = all(ok for _, ok, _ in results)
    print("\nPHASE 3 (flat ground) COMPLETE: the RL-only policy walks and every step passed." if all_ok else
          "\nPhase 3 finished with failures: scroll up to the first FAIL step for the error.")

    if OPEN_PLOTS:
        for png in PLOTS:
            png = png[0] if isinstance(png, tuple) else png
            if png.exists():
                os.startfile(png) if hasattr(os, "startfile") else webbrowser.open(png.resolve().as_uri())
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":  # this guard matters: training starts worker processes
    start(__file__, main)
