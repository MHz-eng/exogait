"""PHASE 1: the whole simulation foundation in one go. This is the file to run.

Open this file and press Run (VS Code: the ▶ button top-right, IDLE: F5), or double-click it.

What it does, in order:
  1. Checks Python, the packages and the project files.
  2. Runs all the tests.
  3. Prints the Phase 1 physics and control settings (timestep, control rate, joints, actuators, contact).
  4. Runs the simulation with logging for each body set-up below (stick figure, and human + PID exo).
  5. Plots each logged episode to a PNG.
  6. Prints a results table (falls, distance, speed, step and GRF asymmetry, cost of transport).
  7. Optionally saves a video and/or opens the live viewer.

Raw logs go to logs\\phase1\\; the results table and plots are also copied to results\\phase1\\. A step that fails is reported
and the rest still run. The final lines say PASS or FAIL for each step.
"""
from _runner import start

# ---------------- settings: edit these, then press Run ----------------
SUBJECT = 2             # patient 1-50 (2 = FAC 4, easiest)
EPISODES = 1            # episodes per set-up (each is up to 20 s of simulated walking)
RUN_TESTS = True
SETUPS = [              # each one is simulated, logged and plotted
    dict(name="stick_playback", model="stick", exo="none", weak=1.0, mirror=False),
    dict(name="human_weak40_exo_pid", model="human", exo="pid", weak=0.4, mirror=True),
]
SAVE_VIDEO = False      # True = also save logs\\phase1\\<name>\\video.mp4 for every set-up
OPEN_PLOTS = True       # open the PNGs when done
WATCH_LIVE_AT_END = False  # True = open the MuJoCo viewer on the first set-up at the end
# ----------------------------------------------------------------------


def main():
    import os
    import sys
    import webbrowser
    from pathlib import Path

    from _runner import ROOT, run_experiment, save_results, to_args

    results: list[tuple[str, bool, str]] = []
    out_root = ROOT / "logs" / "phase1"
    pngs: list[Path] = []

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

    # 1. setup
    def check_setup():
        import run_check_setup
        run_check_setup.main()
        import mujoco, gymnasium  # noqa: F401,E401  -- the simulation steps need these
    step("1. Check setup", check_setup)

    # 2. tests
    def tests():
        import pytest
        code = int(pytest.main(["tests", "-q", "-rs", "-p", "no:cacheprovider"]))
        if code != 0:
            raise RuntimeError(f"some tests failed (pytest exit code {code})")
    if RUN_TESTS:
        step("2. Tests", tests)

    # 3. settings
    def settings():
        from exogait.sim.config import config_table
        print(config_table())
    step("3. Phase 1 simulation settings", settings)

    # 4 + 5. simulate, log, plot
    for s in SETUPS:
        folder = out_root / s["name"]

        def simulate(s=s, folder=folder):
            if folder.exists():  # fresh logs each run
                for f in folder.glob("*"):
                    if f.is_file():
                        f.unlink()
            video = str(folder / "video.mp4") if SAVE_VIDEO else None
            folder.mkdir(parents=True, exist_ok=True)
            run_experiment("rollout", to_args(subject=SUBJECT, mirror=s["mirror"], model=s["model"],
                                              exo=s["exo"], weak=s["weak"], controller="cpg",
                                              terrain="flat", episodes=EPISODES, out=str(folder),
                                              video=video))
        step(f"4. Simulate + log: {s['name']}", simulate)

        def plot(folder=folder):
            csvs = sorted(folder.glob("episode_*.csv"))
            if not csvs:
                raise RuntimeError("no episode CSV was written (see the simulation step above)")
            for csv in csvs:
                run_experiment("plot_episode", [str(csv)])
                pngs.append(csv.with_suffix(".png"))
        step(f"5. Plot: {s['name']}", plot)

    # 6. results table
    def table():
        import pandas as pd
        frames = []
        for s in SETUPS:
            f = out_root / s["name"] / "summary.csv"
            if f.exists():
                frames.append(pd.read_csv(f).assign(setup=s["name"]))
        if not frames:
            raise RuntimeError("no summary.csv files found")
        df = pd.concat(frames, ignore_index=True)
        cols = [c for c in ("setup", "episode", "fell", "duration_s", "distance_m", "speed_mps",
                            "step_asym_pct", "grf_asym_pct", "cot_total") if c in df.columns]
        pd.set_option("display.width", 200)
        print(df[cols].round(2).to_string(index=False))
        df.to_csv(out_root / "phase1_results.csv", index=False)
        print(f"\nsaved {out_root / 'phase1_results.csv'}")
    step("6. Results", table)

    # 7. live viewer
    if WATCH_LIVE_AT_END and SETUPS:
        s = SETUPS[0]
        step("7. Live viewer (close the window to finish)", lambda: run_experiment(
            "rollout", to_args(subject=SUBJECT, mirror=s["mirror"], model=s["model"], exo=s["exo"],
                               weak=s["weak"], controller="cpg", episodes=1, live=True,
                               out=str(out_root / "live"))))

    def keep():
        dest = save_results("phase1", [out_root / "phase1_results.csv",
                                         *[(p, f"{p.parent.name}_{p.name}") for p in pngs]])
        print(f"copied the results table and plots to {dest}")
    step("Save results", keep)

    print("\n" + "=" * 78 + "\nPHASE 1 SUMMARY\n" + "=" * 78)
    for title, ok, note in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {title}" + (f"  ({note})" if note and not ok else ""))
    print(f"\nRaw logs: {out_root}\nResults:  {ROOT / 'results' / 'phase1'}")
    all_ok = all(ok for _, ok, _ in results)
    print("\nPHASE 1 COMPLETE: everything passed." if all_ok else
          "\nPhase 1 finished with failures: scroll up to the first FAIL step for the error.")

    if OPEN_PLOTS:
        for png in pngs:
            if png.exists():
                os.startfile(png) if hasattr(os, "startfile") else webbrowser.open(png.resolve().as_uri())
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    start(__file__, main)
