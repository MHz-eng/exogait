"""Plot one logged episode (joint angles vs reference, torques, GRF, work) and save it as a PNG.

Press Run (VS Code: the ▶ button top-right, IDLE: F5) or double-click this file.
Run run_simulation.py first so there is something to plot.
"""
from _runner import run_experiment, start

# ---------------- settings: edit these, then press Run ----------------
EPISODE_CSV = None      # None = the newest episode_*.csv anywhere in logs/, or a path,
                        # e.g. "logs/phase1/s02_patient_stick_cpg_w1_exo-none/episode_0000.csv"
OUT_PNG = None          # None = save next to the CSV
OPEN_WHEN_DONE = True   # open the PNG in your image viewer
# ----------------------------------------------------------------------


def main():
    from pathlib import Path
    from _runner import ROOT, newest, to_args
    csv = Path(EPISODE_CSV) if EPISODE_CSV else newest("*/episode_*.csv", ROOT / "logs")
    if csv is None:
        print("No logged episodes yet. Run run_simulation.py first.")
        return
    run_experiment("plot_episode", [str(csv), *to_args(out=OUT_PNG)])
    png = Path(OUT_PNG) if OUT_PNG else csv.with_suffix(".png")
    print(f"\nPNG: {png.resolve()}")
    if OPEN_WHEN_DONE and png.exists():
        import os
        import webbrowser
        os.startfile(png) if hasattr(os, "startfile") else webbrowser.open(png.resolve().as_uri())


if __name__ == "__main__":
    start(__file__, main)
