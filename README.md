# exogait: CPG × RL walking control

**Can a biological rhythm generator and reinforcement learning walk better together than either one alone?**

This is an ongoing research project in Python and MuJoCo. It builds three walking controllers for the same simulated
biped, tests them on the same ground, and compares them with healthy human gait. The long-term aim is a controller
for a lower-limb exoskeleton that assists people after a stroke.

It follows on from my BEng dissertation at the University of Leeds, *A Multi-Disciplinary Approach to Exoskeleton
Control: Integrating Central Pattern Generators and Zero Moment Point Stability for Uneven Terrain Locomotion*
([MATLAB code](https://github.com/MHz-eng/MECH3890-MATLAB-Code-)).

![The learned walker crossing obstacles and uneven ground](docs/phase3/walk_mixed_terrain.gif)

*The RL-only walker on mixed ground, a kind of terrain it never met in training. It is blind: it only feels its own body.*

## Status

**Working on now: Phase 5, advanced terrain.** Last updated 30 December 2026.

| Phase | What it covers | State |
|---|---|---|
| 1. Simulation foundation | Biped model, contact physics, control loop, logging | ✅ Done |
| 2. CPG-only controller | Matsuoka oscillators, leg coupling, reflexes, joint PID | ✅ Done |
| 3. RL-only controller | PPO policy, reward design, terrain training, unseen terrain | ✅ Done |
| 4. CPG + RL hybrid | A policy that adjusts the CPG's parameters while walking | ✅ Done |
| 5. Advanced terrain | Stepping stones, changing friction, moving platforms, disturbances | 🔄 Next |
| 6. Comparative evaluation | Fixed CPG, RL-only and hybrid, with several seeds and statistics | Planned |
| 7. Further research | Terrain perception, foot placement, transfer to an exoskeleton | Planned |
| Later | Move the project to ROS 2 | Planned |

The step-by-step list is in [ROADMAP.md](ROADMAP.md).

## Results so far

Every walker uses the same 3D body (68 kg, scaled from one patient in the dataset), the same starts, courses and pushes.

| | CPG, human-like | CPG, sturdy | RL only | CPG + RL hybrid |
|---|---|---|---|---|
| Terrain courses completed (of 280) | 66 (24 %) | 162 (58 %) | **276 (99 %)** | 264 (94 %) |
| of which terrain kinds never trained on (of 120) | 13 (11 %) | 65 (54 %) | **117 (98 %)** | 108 (90 %) |
| Falls after random pushes, 100 to 300 N (of 120) | 55 | 38 | 31 | **21** |
| Energy: cost of transport (human 0.2 to 0.3) | 0.33 | 0.32 | 0.39 | **0.29** |
| Gait measures inside the healthy range (of 31) | 25 | 22 | **28** | 25 |
| Falls in 10 walks on level ground | 0 | 0 | 0 | 0 |
| Speed on level ground (m/s) | 1.00 | 0.96 | 1.05 | 1.03 |

![Success against terrain difficulty](results/phase4/eval/sweep.png)

What I take from this:

- **The CPG gives a regular, human-like rhythm, but it can't climb.** Tuned on level ground only, neither version
  completes a hard slope.
- **Letting RL adjust the CPG closes that gap.** The hybrid completes all 40 slope courses; the sturdy CPG it is built on completes 2.
- **Neither learned walker wins everything.** RL only is better on the hardest waves, obstacles and mixed ground. The hybrid
  uses about a quarter less energy, with half the training.
- **Terrain training made the difference.** Trained on level ground only, RL completes 153 courses and the hybrid 108.
- **The dissertation's oscillator is slower than assumed.** With its constants the period is 2.36 s, not about 1.33 s.
  The Python version sets the period explicitly.

How to read these numbers:

- Each learned walker comes from one training run, so the luck of training isn't measured yet, and RL only had 22.1 million
  steps against 11.1 for the hybrid. Phase 6 will use several seeds.
- The hybrid's lead over RL only after pushes (21 against 31 falls) could still be chance (p = 0.08).
- The reward uses about a dozen of the same human ranges as the gait score, so that score isn't independent evidence for the learned walkers.
- The hybrid still has no ankle push-off, and recovers from a disturbed rhythm no better than the CPG alone.
- The 3D body has no exoskeleton or stroke weakness yet. Those exist only in the earlier 2D model.

Full tables and findings: [docs/DETAILS.md](docs/DETAILS.md).

## How it works

| Controller | Idea | Main code |
|---|---|---|
| CPG-only | Two coupled Matsuoka oscillators set the rhythm. Reflexes handle foot placement, balance and push-off. | [`control/cpg3d.py`](src/exogait/control/cpg3d.py) |
| RL-only | One neural network trained with PPO. No recorded gait, no clock, no CPG. | [`sim/walk3d.py`](src/exogait/sim/walk3d.py) |
| Hybrid | The network adjusts the CPG's parameters, and the CPG keeps producing the steps. | [`sim/hybrid3d.py`](src/exogait/sim/hybrid3d.py) |

Physics runs at 1 kHz and control at 50 Hz. The reasons behind each choice, and what was tried and dropped, are written up in:

- [CPG walker: methodology](docs/phase2/METHODOLOGY_3D.md)
- [RL walker: methods](docs/phase3/METHODS.md)
- [CPG + RL hybrid: methods and results](docs/phase4/METHODS.md)
- [Gait rules from human biomechanics](docs/biomech/README.md)

## Run it

You need Python 3.10 to 3.13. The trained policies and tuned CPG parameters are included, so no training is needed.

**In VS Code (Windows):** open the folder, run `setup_environment.py` once, then open any script in `scripts/` and
press Run. [HOW_TO_RUN.md](HOW_TO_RUN.md) explains each script.

**From a terminal:**

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev,sim]"
pytest
python scripts/tools/run_walk_3d.py    # watch the RL walker on terrain
python scripts/tools/run_walk_cpg.py   # watch the CPG walker
python scripts/run_phase3.py           # tests and results for Phase 3
python scripts/run_phase4.py           # tests and results for Phase 4, all controllers compared
```

## Folders

```
scripts/       run_phase1.py to run_phase4.py, plus tools/ (viewers, tuning, studies)
src/exogait/   the package: sim/ (bodies, environment), control/ (CPG, PID), rl/, terrain/, biomech/
experiments/   training, tuning and evaluation programs that the scripts call
results/       result tables, plots, tuned parameters and trained policies
docs/          methods, reasons and detailed results
data/          reference gaits and gait measures derived from the public dataset
tests/         automatic tests
```

## Data

The gait data comes from a public dataset, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/):

> Van Criekinge, T., Saeys, W., Truijen, S., Vereeck, L., Sloot, L.H. and Hallemans, A. (2023). *A full-body motion
> capture gait dataset of 138 able-bodied adults across the life span and 50 stroke survivors.* Scientific Data, 10, 852.

The files in `data/` are derived from it (averaged strides and per-subject gait measures). The raw files are not included.
They are only needed for `run_baseline.py`, for rebuilding the derived data and for a few tests, which are skipped without them. To get them,
download `MAT_normalizedData_PostStrokeAdults_v27-02-23.mat` (2.9 GB) from
[Figshare](https://doi.org/10.6084/m9.figshare.c.6503791.v1) and put it in `data/`, or point `EXOGAIT_DATA` at it.

## Author

Mohammad Hashim Zafar. Developed with AI assistance (Claude), which the commit history shows.
