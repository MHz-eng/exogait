"""How human is the 3D CPG walker? Measures it against 118 healthy adults and the old 2D walker.

Press Run (VS Code: the ▶ button top-right, IDLE: F5) or double-click this file.
Same as: python experiments/cpg_human_eval.py ...

1. Bands: 10 walks of each walker, 31 measures (landing, push-off, loads, step width, sway ...)
   against the human range -> table.md, curves.png, footprints.png
2. Robustness: plain walks, neural noise, and a kick to the rhythm
3. Pushes: the largest push it survives forwards, backwards and to each side
4. Ablation: each part of the controller switched off in turn, to show what it is for
Raw output goes to logs\\phase2\\human\\, tables and figures to results\\phase2\\human\\. About 5-10 minutes.
"""
from _runner import run_experiment, start, to_args

# ---------------- settings: edit these, then press Run ----------------
PARAMS = "results/phase2/cpg3d_params.json"
SEEDS = 10              # walks per walker in part 1 (20 s each)
PARTS = ["bands", "robustness", "push", "ablation", "disturb", "bodies"]
OPEN_PLOTS = True
# ----------------------------------------------------------------------


def main():
    import os
    import webbrowser

    from _runner import ROOT, save_results

    out = ROOT / "logs" / "phase2" / "human"
    run_experiment("cpg_human_eval", to_args(params=PARAMS, seeds=SEEDS, out=str(out)) + ["--only", *PARTS])
    pngs = [out / n for n in ("curves.png", "footprints.png")]
    dest = save_results("phase2/human", [f for f in pngs + [out / n for n in (
        "table.md", "metrics.csv", "ablation.md", "bodies.csv", "results.json")] if f.exists()])
    print(f"\ncopied the tables and figures to {dest}")
    if OPEN_PLOTS:
        for png in pngs:
            if png.exists():
                os.startfile(png) if hasattr(os, "startfile") else webbrowser.open(png.resolve().as_uri())


if __name__ == "__main__":
    start(__file__, main)
