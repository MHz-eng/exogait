"""PHASE 2: the CPG-only walking controller, tested end to end. This is the file to run.

Open this file and press Run (VS Code: the ▶ button top-right, IDLE: F5), or double-click it.

What it does, in order:
  1. Checks the setup (Python, packages, project files).
  2. Runs all the tests (Phase 1 and Phase 2).
  3. Oscillator: the dissertation's Matsuoka oscillator on its own, the coupled left/right
     network (always settles in anti-phase), and the period calibration. -> oscillator.png
  4. (only if TUNE = True) searches for better CPG parameters and saves them to
     results\\phase2\\cpg_params.json. The tuned set is already included, so this is optional.
  5. Walk: EPISODES episodes of 20 s on flat ground from random starts, logged and plotted.
  6. Stability: survival, torso sway, stride variability, and a push test.
  7. Speed and energy: the stride period is varied; speed and cost of transport are measured.
  8. Results table, then PASS or FAIL for each step.

Raw logs go to logs\\phase2\\; the results table and plots are also copied to results\\phase2\\.
Pass criteria: no falls in any 20 s episode, average speed at least 0.5 m/s.
"""
from _runner import start

# ---------------- settings: edit these, then press Run ----------------
SUBJECT = 2              # patient 1-50 (sets body size and mass)
EPISODES = 5             # walking episodes of 20 s each, from different random starts
RUN_TESTS = True
TUNE = False             # True = re-tune the CPG first (about 20-40 minutes)
TUNE_ROUNDS = 10         # refinement rounds when TUNE = True
PUSH_TEST = True         # push test (about 1-2 minutes)
SPEED_SWEEP = True       # speed / energy sweep (about 1 minute)
SAVE_VIDEO = False       # True = also save logs\phase2\cpg_walk.mp4 (10 s clip)
OPEN_PLOTS = True        # open the PNGs when done
WATCH_LIVE_AT_END = False  # True = open the MuJoCo viewer and watch it walk
# ----------------------------------------------------------------------

PARAMS = "results/phase2/cpg_params.json"
MIN_SPEED = 0.5


def main():
    import json
    import os
    import sys
    import webbrowser

    from _runner import ROOT, run_experiment, save_results, to_args

    out = ROOT / "logs" / "phase2"
    out.mkdir(parents=True, exist_ok=True)
    PLOTS = [out / "oscillator.png", out / "walk" / "cpg_timing.png", out / "walk" / "stick_figures.png",
             out / "walk" / "episode_0000.png", out / "speed_energy.png"]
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
        import mujoco, gymnasium  # noqa: F401,E401
    step("1. Check setup", check_setup)

    def tests():
        import pytest
        code = int(pytest.main(["tests", "-q", "-rs", "-p", "no:cacheprovider"]))
        if code != 0:
            raise RuntimeError(f"some tests failed (pytest exit code {code})")
    if RUN_TESTS:
        step("2. Tests", tests)

    def evaluate(*parts, **extra):
        run_experiment("cpg_eval", to_args(params=PARAMS, subject=SUBJECT, out=str(out), **extra) + ["--only", *parts])

    def results_json():
        return json.loads((out / "phase2_results.json").read_text())

    step("3. Matsuoka oscillator and left/right coupling", lambda: evaluate("oscillator"))

    if TUNE:
        step("4. Tune CPG parameters", lambda: run_experiment(
            "cpg_tune", to_args(subject=SUBJECT, start=PARAMS, random=40, generations=TUNE_ROUNDS, out=PARAMS)))

    def walk():
        evaluate("walk", seeds=EPISODES)
        w = results_json()["walk"]
        if w["falls"] > 0:
            raise RuntimeError(f"fell in {w['falls']} of {w['episodes']} episodes")
        if w["speed_mps"] < MIN_SPEED:
            raise RuntimeError(f"too slow: {w['speed_mps']:.2f} m/s (needs {MIN_SPEED})")
    step("5. Walk on flat ground (logged and plotted)", walk)

    if PUSH_TEST:
        step("6. Stability: push test", lambda: evaluate("stability"))
    if SPEED_SWEEP:
        step("7. Speed and energy sweep", lambda: evaluate("speed"))

    if SAVE_VIDEO:
        step("Video", lambda: run_experiment("rollout", to_args(
            subject=SUBJECT, controller="cpg", rhythm="matsuoka", cpg_params=PARAMS, episodes=1,
            seconds=10, camera="wide", video=str(out / "cpg_walk.mp4"), out=str(out / "video_log"))))

    def table():
        r = results_json()
        o, w = r.get("oscillator", {}), r.get("walk", {})
        s, sp = r.get("stability", {}), r.get("speed", {}).get("speed_sweep", [])
        rows = [
            ("Dissertation oscillator period", f"{o.get('dissertation_period_s', float('nan')):.2f} s"),
            ("Left/right correlation (-1 = anti-phase)", f"{sum(o.get('left_right_correlation', [0])) / max(1, len(o.get('left_right_correlation', [1]))):.2f}"),
            ("CPG stride period", f"{o.get('calibrated_period_s', float('nan')):.2f} s"),
            ("Episodes without a fall", f"{w.get('episodes', 0) - w.get('falls', 0)} / {w.get('episodes', 0)}"),
            ("Walking speed", f"{w.get('speed_mps', float('nan')):.2f} m/s (sd {w.get('speed_sd', float('nan')):.2f})"),
            ("Cadence", f"{w.get('cadence_steps_min', float('nan')):.0f} steps/min"),
            ("Stride time variability (CV)", f"{w.get('stride_time_cv_pct', float('nan')):.1f} %"),
            ("Torso pitch RMS", f"{w.get('pitch_rms_deg', float('nan')):.1f} deg"),
            ("Hip height range", f"{w.get('hip_height_range_cm', float('nan')):.1f} cm"),
            ("Step length asymmetry", f"{w.get('step_asym_pct', float('nan')):.1f} %"),
            ("Cost of transport (mechanical)", f"{w.get('cot', float('nan')):.2f}"),
        ]
        if s:
            rows += [("Largest forward push survived", f"{s['max_push_forward_N']:.0f} N for 0.1 s"),
                     ("Largest backward push survived", f"{s['max_push_backward_N']:.0f} N for 0.1 s")]
        ok = [x for x in sp if not x["fell"]]
        if ok:
            rows.append(("Speed range from the period sweep",
                         f"{min(x['speed_mps'] for x in ok):.2f}-{max(x['speed_mps'] for x in ok):.2f} m/s "
                         f"({len(ok)}/{len(sp)} periods walked)"))
        width = max(len(a) for a, _ in rows)
        lines = [f"  {a:<{width}}  {b}" for a, b in rows]
        print("\n".join(lines))
        (out / "phase2_results.txt").write_text("\n".join(lines) + "\n")
        print(f"\nsaved {out / 'phase2_results.txt'} and {out / 'phase2_results.json'}")
    step("8. Results", table)

    if WATCH_LIVE_AT_END:
        step("Live viewer (close the window to finish)", lambda: run_experiment("rollout", to_args(
            subject=SUBJECT, controller="cpg", rhythm="matsuoka", cpg_params=PARAMS, episodes=1,
            live=True, out=str(out / "live"))))

    def keep():
        dest = save_results("phase2", [out / "phase2_results.txt", out / "phase2_results.json", *PLOTS])
        print(f"copied the results table and plots to {dest}")
    step("Save results", keep)

    print("\n" + "=" * 78 + "\nPHASE 2 SUMMARY\n" + "=" * 78)
    for title, ok, note in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {title}" + (f"  ({note})" if note and not ok else ""))
    print(f"\nRaw logs: {out}\nResults:  {ROOT / 'results' / 'phase2'}")
    all_ok = all(ok for _, ok, _ in results)
    print("\nPHASE 2 COMPLETE: the CPG walks on flat ground and every step passed." if all_ok else
          "\nPhase 2 finished with failures: scroll up to the first FAIL step for the error.")

    if OPEN_PLOTS:
        for png in PLOTS:
            if png.exists():
                os.startfile(png) if hasattr(os, "startfile") else webbrowser.open(png.resolve().as_uri())
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    start(__file__, main)
