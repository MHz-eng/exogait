"""Human gait biomechanics as the rule book for the controller.

Press Run (VS Code: the ▶ button top-right, IDLE: F5) or double-click this file.
Same as: python experiments/biomech_eval.py ...

1. Measures the 50 stroke survivors in the dataset (paretic knee at heel strike, knee yield,
   swing knee flexion, hip extension, push-off) against healthy bands.
2. Walks the CPG at 1 kHz and scores it against human walking (src/exogait/biomech/norms.py):
   flight, foot rebounds, double support, impact, knee at heel strike, push-off, CoM bounce ...
     phase2      Phase 2 walker, no knee yield
     knee_yield  current default (knee yields when foot load is above 1 body weight)
     biomech     the biomechanics rules (src/exogait/biomech/rules.py): spring-like knee yield
                 from the first newton of load + toe-off load gate
Raw output goes to logs\\biomech\\, the table and figures to results\\biomech\\. About 3-4 minutes.
"""
from _runner import run_experiment, start, to_args

# ---------------- settings: edit these, then press Run ----------------
SEEDS = 5            # walks per variant (each SECONDS long, different starting noise)
SECONDS = 20
VARIANTS = "phase2,knee_yield,biomech"
OPEN_PLOTS = True
# ----------------------------------------------------------------------


def main():
    import os
    import webbrowser

    from _runner import ROOT, save_results

    out = ROOT / "logs" / "biomech"
    run_experiment("biomech_eval", to_args(seeds=SEEDS, seconds=SECONDS, variants=VARIANTS, out=str(out)))
    pngs = [out / n for n in ("grf_knee_traces.png", "stroke_paretic_knee.png")]
    tables = [out / n for n in ("table.md", "metrics.csv", "summary.json", "stroke_dataset.csv")]
    dest = save_results("biomech", pngs + tables)
    print(f"\ncopied the table and figures to {dest}")
    if OPEN_PLOTS:
        for png in pngs:
            if png.exists():
                os.startfile(png) if hasattr(os, "startfile") else webbrowser.open(png.resolve().as_uri())


if __name__ == "__main__":
    start(__file__, main)
