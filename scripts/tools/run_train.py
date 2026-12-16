"""Train the biped with PPO to walk like the patient.

Press Run (VS Code: the ▶ button top-right, IDLE: F5) or double-click this file.
Same as: python experiments/train_biped.py --subject 2 ...
Stop any time (VS Code: the ■ stop button or Ctrl+C in the output panel); the model is saved.
Watch progress with run_tensorboard.py. Rough guide: 1-2 M steps per hour on a laptop CPU.
"""
from _runner import run_experiment, start, to_args

# ---------------- settings: edit these, then press Run ----------------
SUBJECT = 2             # patient 1-50
MIRROR = False          # True = learn the symmetric 'healthy mirror' target gait
TIMESTEPS = 3_000_000
N_ENVS = 8              # parallel simulations (about the number of CPU cores)
SEED = 0
MODEL = "stick"         # "stick" or "human"
EXO = "none"            # "none", "off" (worn, unpowered) or "pid" (human model)
WEAK = 1.0              # paretic-side strength, 1.0 = normal, 0.4 = 40 % (human model)
CONTROLLER = "rl"       # "rl" (reference + learned residual), "rl_only" (Phase 3, no reference) or "hybrid"
TERRAIN = "flat"
RESUME = None           # None = new run, or a run folder to continue, e.g. "logs/phase3/runs/s02_patient_seed0"
# ----------------------------------------------------------------------


def main():
    run_experiment("train_biped", to_args(subject=SUBJECT, mirror=MIRROR, timesteps=TIMESTEPS,
                                          n_envs=N_ENVS, seed=SEED, model=MODEL, exo=EXO, weak=WEAK,
                                          controller=CONTROLLER, terrain=TERRAIN, resume=RESUME))


if __name__ == "__main__":  # this guard matters: training starts worker processes
    start(__file__, main)
