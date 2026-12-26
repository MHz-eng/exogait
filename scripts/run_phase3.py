"""PHASE 3: the RL-only walking controller on the 3D body and on terrain. This is the file to run.

Open this file and press Run (VS Code: the ▶ button top-right, IDLE: F5), or double-click it.

The controller is a neural network and nothing else: no recorded gait, no gait clock, no CPG. Every 20 ms it
reads what the body can feel (joint angles and speeds, tilt, foot loads) and sets 12 joint angle targets.
It walks blind: it cannot see the ground ahead. Methods and reasons: docs\\phase3\\METHODS.md.

Trained policies are included, so by default nothing is trained:
  results\\phase3\\policy3d_flat      learned on level ground only
  results\\phase3\\policy3d_terrain   then trained on slopes, side slopes, uneven ground and obstacles

What it does, in order:
  1. Checks the setup.
  2. Runs all the tests.
  3. (only if TRAIN = True) trains both policies again. The old ones are kept as *_previous.
  4. Gait on level ground, 31 measures at 1 kHz against healthy adults.     -> gait_table.md
  5. Terrain test: 8 kinds of ground at two difficulties, COURSES courses each. Three kinds (waves, steps,
     mixed) were never used in training.                                    -> terrain_table.md
  6. Push test: forward, backward, left, right.                             -> push.csv
  7. Success against difficulty, up to 1.5 times the hardest training ground. -> sweep.png
With COMPARE_CPG = True the two Phase 2 CPG walkers (never tuned on terrain) take the same tests.

Raw output goes to logs\\phase3\\eval3d\\; tables and plots are copied to results\\phase3\\eval3d\\.
The 2D walker from 16 December is still there: scripts\\tools\\run_phase3_2d.py.
"""
from _runner import start

# ---------------- settings: edit these, then press Run ----------------
RUN_TESTS = True
TRAIN = False            # True = train both policies again (several hours on a laptop)
FLAT_STEPS = 9_000_000   # training steps on level ground when TRAIN = True
TERRAIN_STEPS = 15_000_000   # training steps on terrain when TRAIN = True
SEED = 0                 # training seed
SUBJECT = 2              # patient 1-50 (body size) when TRAIN = True
EPISODES = 10            # level-ground episodes for the gait table
COURSES = 20             # courses per kind and difficulty in the terrain test
SWEEP = True             # success against difficulty (the longest step)
SWEEP_COURSES = 10
PUSH_TEST = True
COMPARE_CPG = True       # the Phase 2 CPG walkers on the same courses (about doubles the time)
OPEN_PLOTS = True
# ----------------------------------------------------------------------

FLAT, TERRAIN = "results/phase3/policy3d_flat", "results/phase3/policy3d_terrain"


def main():
    import os
    import shutil
    import sys
    import webbrowser

    from _runner import ROOT, run_experiment, save_results, to_args

    out = ROOT / "logs" / "phase3" / "eval3d"
    results: list[tuple[str, bool, str]] = []

    def step(title, fn):
        print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78, flush=True)
        try:
            fn()
            results.append((title, True, ""))
        except SystemExit as e:
            results.append((title, e.code in (0, None), f"exit code {e.code}"))
        except Exception as e:  # keep going with the next step
            import traceback
            traceback.print_exc()
            results.append((title, False, f"{type(e).__name__}: {e}"))

    def check_setup():
        import run_check_setup
        run_check_setup.main()
    step("1. Check setup", check_setup)

    def tests():
        import pytest
        code = int(pytest.main(["tests", "-q", "-rs", "-p", "no:cacheprovider"]))
        if code != 0:
            raise RuntimeError(f"some tests failed (pytest exit code {code})")
    if RUN_TESTS:
        step("2. Tests", tests)

    def train_one(run, dest, **settings):
        try:
            run_experiment("train_walk3d", to_args(out=str(run), subject=SUBJECT, seed=SEED, **settings))
        finally:                      # stopped early: keep what was learned so far
            if (run / "model.zip").exists():
                dest = ROOT / dest
                if dest.exists():
                    backup = dest.with_name(dest.name + "_previous")
                    if backup.exists():
                        shutil.rmtree(backup)
                    dest.rename(backup)
                dest.mkdir(parents=True)
                for name in ("model.zip", "vecnormalize.pkl", "config.json", "training.json", "progress.csv"):
                    shutil.copy2(run / name, dest / name)

    if TRAIN:
        runs = ROOT / "logs" / "phase3" / "runs"
        step("3a. Train on level ground", lambda: train_one(
            runs / "flat3d", FLAT, steps=FLAT_STEPS, assist=1))
        step("3b. Train on terrain", lambda: train_one(
            runs / "terrain3d", TERRAIN, steps=TERRAIN_STEPS, terrain="train_mix", init=str(runs / "flat3d")))

    cpg = ["CPG human-like=cpg3d_policy:cpg3d", "CPG sturdy=cpg3d_policy:cpg3d_sturdy"] if COMPARE_CPG else []

    def evaluate(part, **extra):
        run_experiment("walk3d_eval", ["--controllers", f"RL trained flat={ROOT / FLAT}",
                                       f"RL trained on terrain={ROOT / TERRAIN}", *cpg, "--only", part,
                                       *to_args(out=str(out), **extra)])

    step("4. Gait on level ground against human walking", lambda: evaluate("gait", seeds=EPISODES))
    step("5. Terrain test, seen and unseen", lambda: evaluate("terrain", courses=COURSES))
    if PUSH_TEST:
        step("6. Push test", lambda: evaluate("push"))
    if SWEEP:
        step("7. Success against difficulty", lambda: evaluate("sweep", sweep_courses=SWEEP_COURSES))

    files = [out / n for n in ("gait_table.md", "terrain_table.md", "gait.csv", "terrain.csv", "push.csv",
                               "sweep.csv", "sweep.png")]
    step("Save results", lambda: print("copied to", save_results("phase3/eval3d", files)))

    print("\n" + "=" * 78 + "\nPHASE 3 SUMMARY\n" + "=" * 78)
    for title, ok, note in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {title}" + ("" if ok else f"  ({note})"))
    print("\nPASS means the step ran. How well the walker did is in the tables above.")
    if OPEN_PLOTS and (out / "sweep.png").exists():
        png = out / "sweep.png"
        os.startfile(png) if hasattr(os, "startfile") else webbrowser.open(png.resolve().as_uri())
    if not all(ok for _, ok, _ in results):
        sys.exit(1)


if __name__ == "__main__":  # this guard matters: training and testing start worker processes
    start(__file__, main)
