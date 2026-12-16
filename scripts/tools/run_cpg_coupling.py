"""Phase 2 extension: left/right coupling of the CPG. Which coupling, and how strong?

Press Run (VS Code: the ▶ button top-right, IDLE: F5) or double-click this file.
Same as: python experiments/cpg_coupling.py ...

Compares three CPG walkers that differ only in how the two legs' rhythm generators are coupled:
  baseline     Phase 2 as delivered: w_lr = 0.5 same-type inhibition, whole-network phase reset
  matsuoka     same oscillator, each leg resets on its own, w_lr tuned        (optimal w_lr)
  commissural  biologically based: V0D / V0V / V3 / V3E crossed pathways between the legs plus
               hip-extension and load feedback (Danner et al. 2016/2017, Rybak et al. 2024)

Steps (switch them on/off below):
  network  the oscillators alone: w_lr trade-off, commissural pathway knockouts     (~1 min)
  sweep    walking at each w_lr (matsuoka coupling): falls, relock time, energy     (~1 min)
  compare  the three walkers + commissural ablations: walks with neural noise, a
           rhythm kick, push test                                                    (~2-3 min)
  asym     commissural walker with a weaker paretic side (stroke hook)               (~1 min)
Raw output goes to logs\\phase2\\coupling\\, the tables and figures to results\\phase2\\coupling\\.
Uses all but one CPU core.
"""
from _runner import run_experiment, start, to_args

# ---------------- settings: edit these, then press Run ----------------
SUBJECT = 2
NETWORK = True          # oscillator-only analysis
SWEEP = True            # walking w_lr sweep
COMPARE = True          # baseline vs matsuoka vs commissural
ASYM = True             # weaker paretic side
PUSH_TEST = True        # adds a push test to COMPARE (about 3 minutes)
SEEDS = 6               # walks per test (each 30 s): plain, with neural noise, with a rhythm kick
SECONDS = 30
NOISE = 0.05            # neural noise on the CPG drive (0 = none)
W_LR = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]   # values for the sweep
RETUNE = False          # True = re-tune the matsuoka and commissural walkers first (about 30-60 min)
TUNE_ROUNDS = 8
OPEN_PLOTS = True
# ----------------------------------------------------------------------

BASELINE = "results/phase2/cpg_params.json"
MATSUOKA = "results/phase2/cpg_params_matsuoka_leg.json"
COMMISSURAL = "results/phase2/cpg_params_commissural.json"


def main():
    import os
    import webbrowser

    from _runner import ROOT, save_results

    out = ROOT / "logs" / "phase2" / "coupling"
    if RETUNE:
        for coupling, dest, extra in (("matsuoka", MATSUOKA, {}), ("commissural", COMMISSURAL, {})):
            print("\n" + "=" * 78 + f"\nTuning the {coupling} walker\n" + "=" * 78, flush=True)
            start_from = dest if (ROOT / dest).exists() else BASELINE
            run_experiment("cpg_tune", to_args(subject=SUBJECT, start=start_from, coupling=coupling,
                                               random=40, generations=TUNE_ROUNDS, seeds=4, seconds=30,
                                               drive_noise=NOISE, kick=True, out=dest))
    parts = [p for p, on in (("network", NETWORK), ("sweep", SWEEP), ("compare", COMPARE), ("asym", ASYM)) if on]
    run_experiment("cpg_coupling", to_args(baseline=BASELINE, matsuoka=MATSUOKA, commissural=COMMISSURAL,
                                           subject=SUBJECT, seeds=SEEDS, seconds=SECONDS, noise=NOISE,
                                           wlr=W_LR, push=PUSH_TEST, out=str(out)) + ["--only", *parts])
    pngs = [out / n for n in ("coupling_network.png", "wlr_sweep.png", "coupling_comparison.png",
                              "coupling_asymmetry.png")]
    tables = [out / n for n in ("coupling_results.csv", "coupling_results.json", "wlr_sweep.csv",
                                "network_wlr_sweep.csv", "network_commissural_knockouts.csv",
                                "coupling_asymmetry.csv")]
    dest = save_results("phase2/coupling", pngs + tables)
    print(f"\ncopied the tables and figures to {dest}")
    if OPEN_PLOTS:
        for png in pngs:
            if png.exists():
                os.startfile(png) if hasattr(os, "startfile") else webbrowser.open(png.resolve().as_uri())


if __name__ == "__main__":
    start(__file__, main)
