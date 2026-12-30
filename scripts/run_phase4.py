"""PHASE 4: the CPG + RL hybrid. This is the file to run.

Open this file and press Run (VS Code: the ▶ button top-right, IDLE: F5), or double-click it.

The CPG walker of Phase 2 does the walking. A small neural network watches the body and, 50 times a second,
adjusts 17 of the CPG's settings: tempo, when a landing counts, trunk lean, step length, foot clearance, knee, ankle, push-off and
sideways foot placement. It never moves a joint itself, and it walks blind. Methods and reasons:
docs\\phase4\\METHODS.md.

Trained policies are included, so by default nothing is trained:
  results\\phase4\\policy_flat     learned on level ground only
  results\\phase4\\policy_hybrid   learned on slopes, side slopes, uneven ground and obstacles (one course in five is level)

What it does, in order (all of it compares the two CPG walkers, the RL-only walker and the hybrid):
  1. Checks the setup.
  2. Runs all the tests.
  3. (only if TRAIN = True) trains the hybrid again. The old policies are kept as *_previous.
  4. Level walking against the human bands.                                   -> bands.md
  5. Terrain test: 8 kinds of ground at two difficulties. Three were never used in training. -> terrain.md
  6. Recovery: random pushes, on level and on uneven ground.                  -> push.md, push.png
  7. Recovery: the rhythm thrown off by a quarter cycle.                      -> kick.md
  8. Adaptation: constant grades from 10 deg down to 10 deg up.               -> adaptation.md, .png
  9. Success against difficulty, up to 1.5 times the hardest training ground. -> sweep.md, .png

Raw output goes to logs\\phase4\\eval\\; tables and plots are copied to results\\phase4\\eval\\.
To watch it walk: scripts\\tools\\run_walk_3d.py with CONTROLLER = "results/phase4/policy_hybrid".
"""
from _runner import start

# ---------------- settings: edit these, then press Run ----------------
RUN_TESTS = True
TRAIN = False                # True = train the hybrid again (several hours on a laptop)
BASE = "results/phase2/cpg3d_params_matsuoka.json"   # the CPG it starts from (used when TRAIN = True)
FLAT_STEPS = 3_000_000       # training steps on level ground when TRAIN = True
TERRAIN_STEPS = 5_500_000    # training steps on terrain, from almost level to hard, when TRAIN = True
REFINE_STEPS = 5_500_000     # then with smaller, steadier learning steps (longer without this made it worse)
FREEZE = []                  # settings the policy may NOT use: rhythm, posture, swing, stance, push, width
SEED = 0
EPISODES = 10                # level walks per controller
COURSES = 20                 # courses per kind and difficulty in the terrain test
PUSHES = 24                  # random pushes per force
SWEEP = True                 # success against difficulty (the longest step)
SWEEP_COURSES = 10
OPEN_PLOTS = True
# ----------------------------------------------------------------------

FLAT, HYBRID = "results/phase4/policy_flat", "results/phase4/policy_hybrid"


def main():
    import os
    import shutil
    import sys
    import webbrowser

    from _runner import ROOT, run_experiment, save_results, to_args

    out = ROOT / "logs" / "phase4" / "eval"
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

    replaced = set()                  # policies already backed up in this run

    def train_one(run, dest, **settings):   # paths relative to the project folder: training.json records them
        try:
            run_experiment("train_walk3d", to_args(out=run, base=BASE, freeze=FREEZE or None,
                                                   seed=SEED, **settings))
        finally:                      # stopped early: keep what was learned so far
            if (ROOT / run / "model.zip").exists():
                dest = ROOT / dest
                if dest.exists() and dest in replaced:
                    shutil.rmtree(dest)      # this run's own earlier stage
                elif dest.exists():
                    backup = dest.with_name(dest.name + "_previous")
                    if backup.exists():
                        shutil.rmtree(backup)
                    dest.rename(backup)
                replaced.add(dest)
                dest.mkdir(parents=True)
                for name in ("model.zip", "vecnormalize.pkl", "config.json", "training.json", "progress.csv"):
                    shutil.copy2(ROOT / run / name, dest / name)

    if TRAIN:
        runs = "logs/phase4/runs"
        step("3a. Train on level ground", lambda: train_one(f"{runs}/flat", FLAT, steps=FLAT_STEPS))
        horizon = dict(terrain="train_mix", gamma=0.995, gae_lambda=0.98)
        step("3b. Train on terrain", lambda: train_one(
            f"{runs}/terrain", HYBRID, steps=TERRAIN_STEPS, **horizon))
        step("3c. Refine", lambda: train_one(
            f"{runs}/refined", HYBRID, steps=REFINE_STEPS, init=f"{runs}/terrain", start_level=1.0,
            lr=1e-4, rollout=512, batch=4096, ent_coef=0, min_std=0.1, **horizon))

    def evaluate(part, **extra):
        run_experiment("hybrid_eval", ["--only", part, *to_args(out=str(out), **extra)])

    step("4. Level walking against the human bands", lambda: evaluate("bands", seeds=EPISODES))
    step("5. Terrain test, seen and unseen", lambda: evaluate("terrain", courses=COURSES))
    step("6. Recovery from random pushes", lambda: evaluate("push", pushes=PUSHES))
    step("7. Recovery from a rhythm kick", lambda: evaluate("kick", pushes=PUSHES))
    step("8. Adaptation to constant grades", lambda: evaluate("adaptation"))
    if SWEEP:
        step("9. Success against difficulty", lambda: evaluate("sweep", sweep_courses=SWEEP_COURSES))

    step("Save results", lambda: print("copied to", save_results("phase4/eval", sorted(
        p for p in out.glob("*") if p.suffix in (".md", ".csv", ".png")))))

    print("\n" + "=" * 78 + "\nPHASE 4 SUMMARY\n" + "=" * 78)
    for title, ok, note in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {title}" + ("" if ok else f"  ({note})"))
    print("\nPASS means the step ran. How well each walker did is in the tables above.")
    if OPEN_PLOTS:
        for png in (out / "push.png", out / "adaptation.png"):
            if png.exists():
                os.startfile(png) if hasattr(os, "startfile") else webbrowser.open(png.resolve().as_uri())
    if not all(ok for _, ok, _ in results):
        sys.exit(1)


if __name__ == "__main__":  # this guard matters: training and testing start worker processes
    start(__file__, main)
