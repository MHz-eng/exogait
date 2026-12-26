# exogait

A Python port and extension of the MECH3890 MATLAB code: *A Multi-Disciplinary Approach to Exoskeleton Control: Integrating Central Pattern Generators and Zero Moment Point Stability for Uneven Terrain Locomotion* (M. H. Zafar, University of Leeds, 2026).

The goal is a clean, tested Python implementation of the three-layer controller (Matsuoka CPG rhythm, PID contralateral mirroring, ZMP balance). The port must reproduce the dissertation's numbers first. After that, the known limitations get fixed and the whole 50-subject cohort gets analysed.

## Status

| Milestone | State |
|---|---|
| 1. Data loading, body scaling, baseline asymmetry | **done**: reproduces Appendix A exactly |
| 2. PID mirroring and gap reduction (MPGR 7-41 %) | next |
| 3. Matsuoka CPG and ZMP balance, CPG wired into the balance layer, terrain fix | planned |
| 4. Per-subject gains, min-error threshold, 50-subject analysis, measured GRF | planned |

Research roadmap (CPG x RL): Phase 1 simulation foundation **done**, Phase 2 CPG-only walker **done** (2D, then 3D with a human-like gait),
Phase 3 RL-only walker **done** (2D on level ground, then 3D on terrain).

## Setup

**No terminal needed:** open the folder in VS Code and press Run on `scripts\\run_phase1.py`, `scripts\\run_phase2.py` and so on. See [HOW_TO_RUN.md](HOW_TO_RUN.md). The commands below do the same from a terminal.

```bash
pip install -e '.[dev]'
```

Download `MAT_normalizedData_PostStrokeAdults_v27-02-23.mat` (2.9 GB) from the
[Figshare collection](https://doi.org/10.6084/m9.figshare.c.6503791.v1) (article
"Post-processed MAT-files ... of 50 adults with stroke"). Put it in `data/` or point
`EXOGAIT_DATA` at it.

```bash
pytest                          # unit tests; dataset tests run if the .mat is present
python experiments/baseline.py  # writes results/phase1/baseline.csv for all 50 subjects
```

## MuJoCo biped (imitation learning)

A 7-link planar biped (torso, plus thigh, shank and foot per leg) is generated for each patient from their height, mass and leg length. A PPO policy then learns to walk by imitating that patient's recorded gait. Both legs come from the same strides, so their timing is real; the hip angle is corrected for pelvic tilt. The reference gaits for all 50 subjects ship as small JSON files in `data/references/`, so **the 2.9 GB dataset is not needed to train**.

### Run it in VS Code

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -e ".[dev,sim]"
pytest                                                    # includes an env smoke test
python experiments/view_reference.py --subject 2          # 1. check the model and recorded gait look right
python experiments/train_biped.py --subject 2             # 2. train (Ctrl+C saves; --resume logs/phase3/runs/... continues)
tensorboard --logdir logs/phase3/runs                                 #    watch ep_rew_mean / ep_len_mean rise
python experiments/eval_biped.py logs/phase3/runs/s02_patient_seed0   # 3. watch it walk and get tracking RMSE per joint
```

Choices worth knowing:
- `--subject N` picks the patient (1-50). sID 2 (FAC 4, 0.87 m/s) is the easiest start. FAC 2 patients walk slowly and unsteadily, so they are harder.
- `--mirror` trains on the symmetric target the exoskeleton aims for: both legs follow the non-paretic leg, half a cycle apart. Comparing a `patient` policy with a `mirror` policy for the same body is the bridge back to the exoskeleton controller.
- The policy outputs residuals on top of the reference joint angles, sent to PD servos. The reward is DeepMimic-style (pose, velocity, speed, upright). The details are in `src/exogait/sim/env.py`.

## Phase 1: simulation foundation

Everything later phases build on, in one place.

**Settings.** All physics and control numbers live in `src/exogait/sim/config.py`; both body models read them from there:

| Setting | Value |
|---|---|
| Physics timestep | 1 ms (1 kHz), implicitfast |
| Control rate | 50 Hz (every 20 physics steps, zero-order hold) |
| Episode length | 20 s (1000 control steps) |
| Friction (slide, torsion, roll) | 1, 0.02, 0.001 |
| Fall condition | hip < 60% of standing height or |pitch| > 0.8 rad |
| Hip range / damping | -40 to 100 deg / 5 Nm s/rad |
| Hip human torque limit / Kp (70 kg) | 150 Nm / 300 Nm/rad, scaled by mass/70 |
| Hip exo peak torque | 60 Nm |
| Knee range / damping | -5 to 120 deg / 5 Nm s/rad |
| Knee human torque limit / Kp (70 kg) | 150 Nm / 300 Nm/rad, scaled by mass/70 |
| Knee exo peak torque | 60 Nm |
| Ankle range / damping | -45 to 30 deg / 3 Nm s/rad |
| Ankle human torque limit / Kp (70 kg) | 100 Nm / 200 Nm/rad, scaled by mass/70 |
| Ankle exo peak torque | 50 Nm |

**One environment** (`src/exogait/sim/env.py`, `ExoGaitEnv`) with switches:
- `controller`: `rl` (reference + learned residual, used so far), `cpg` (rhythm generator only, no learning), `hybrid` (rhythm + learned residual). In Phase 1 the rhythm generator is a placeholder that replays the recorded gait (`control/rhythm.py`). Phase 2 adds `rhythm="matsuoka"`, the CPG walker (see below).
- `terrain`: `flat` (more in later phases).
- `model` (`stick`/`human`), `exo` (`none`/`off`/`pid`), `paretic_strength`.

**Logging.** `LoggingWrapper` writes `episode_XXXX.csv` (one row per 20 ms: joint angles, targets, velocities, human and exo torques, GRF per foot, contacts, work) and appends a `summary.csv` row per episode. The row holds falls, distance, speed, joint RMSE, measured step lengths and asymmetry, peak GRF and GRF asymmetry, positive work, and cost of transport (work / (m g d)).

```
python experiments\rollout.py --subject 2 --video playback.mp4             # no training needed
python experiments\plot_episode.py logs\s02_patient_stick_cpg_w1_exo-none\episode_0000.csv
python experiments\rollout.py --run logs\phase3\runs\s02_patient_seed0 --video walk.mp4  # a trained policy
```

## Phase 2: CPG-only walking controller

**Run it:** open `scripts\\run_phase2.py` and press Run. Outputs go to `logs\phase2\`.

The controller (`src/exogait/control/cpg.py`) has five layers:

1. **Matsuoka oscillator**: the dissertation's flexor/extensor neuron pair, same equations and constants as `controller_sim.m` (tau1 0.18 s, tau2 0.72 s, w_fe = beta = 2.5, s = 1).
2. **Left/right coupling**: one pair per leg; same-type neurons inhibit each other across legs (w_lr = 0.5), so the legs always settle in anti-phase, from any start. tau1 and tau2 are scaled together to set the stride period.
3. **Pattern formation**: flexor winning = swing. Across each flexor burst the swing targets blend from "early" (thigh forward, knee bent, ankle up) to "late" (straight knee, ready to land). Stance: knee slightly bent, push-off with the ankle late in stance.
4. **Reflexes** (sensory feedback): foot placement (step further when moving fast or falling forward), torso posture through the stance hip, phase reset when the swing foot lands late in swing (the contact-driven version of the dissertation's sensory pulses), and a short pause if the swing ends with the foot still in the air.
5. **Joint PID** at 1 kHz on top of the 50 Hz CPG. With `controller="cpg", rhythm="matsuoka"` the environment turns the human joint servos into torque motors and the CPG's own PID sets the torque.

Parameters live in `results/phase2/cpg_params.json` (tuned by `scripts\\tools\\run_tune_cpg.py` / `experiments/cpg_tune.py`). The tuner scores survival, speed (target 0.8 m/s), cost of transport, peak GRF, and how closely the measured stride matches the CPG period.

**Results (subject 2 body, 68 kg, flat ground, 10 random starts of 20 s):**

| Measure | Value |
|---|---|
| Episodes without a fall | 10 / 10 |
| Speed | 1.02 m/s |
| Stride time (CPG period 1.12 s) | 1.10 s, CV 1.7 %, cadence 109 steps/min |
| Torso pitch RMS | 2.5 deg |
| Cost of transport (positive mechanical work / m g d) | 1.01 |
| Largest push survived (0.1 s on the torso) | forward 50 N, backward 400 N |
| Period sweep (0.9 to 1.34 s) | walks at 0.90-1.12 s (0.88-1.02 m/s), falls at 1.23 s and above |

**Findings worth reporting:**
- With the dissertation's constants the oscillator's period is **2.36 s**, not the ~1.33 s (90 steps/min) the MATLAB comment assumed. The MATLAB code hid this by stepping the oscillator with dt = T_stride / n_samples. The Python version calibrates the period explicitly.
- When foot contact could reset the CPG early in swing, the parameter search found a fast shuffle: 0.42 s strides with a 1.04 s CPG period, 0.18 m steps, and 3 body-weight impacts. Scoring the stride against the CPG period fixed this, so the oscillator really sets the rhythm.
- A symmetric controller still gives 0-14 % step-length asymmetry from start to start, which is a useful noise floor for the asymmetry metrics.
- Weak spots for later phases: forward pushes (50 N) and slow rhythms (period >= 1.23 s) make it fall. These are the gaps the RL and hybrid phases should close.
- Adding an integral term to the joint PID (Ki 30 or 100) made no difference to survival and slightly raised energy use, so Ki = 0 by default (it is a PD in practice; the I term is there to switch on).

```
python experiments\cpg_eval.py                       # oscillator, walk, stability, speed/energy
python experiments\cpg_tune.py --random 60 --generations 25
python experiments\rollout.py --controller cpg --rhythm matsuoka --live
```

### The human-like walker in 3D (26 December, now the default)

The 2D walker landed on a knee bent 46 deg, never pushed off and could not be tested sideways. The 3D walker
(`src/exogait/sim/biped3d.py`, `src/exogait/control/cpg3d.py`) keeps the Matsuoka rhythm and adds human phases
and sideways balance, tuned against 118 healthy adults from the project's dataset.

| | 2D walker | 3D default | 3D sturdy |
|---|---|---|---|
| Healthy-gait bands met | 7 of 24 | 25 of 31 | 22 of 31 |
| Knee at landing (healthy 0-10 deg) | 46 | 11 | 9 |
| Cost of transport | 0.99 | 0.33 | 0.32 |
| Falls with noise on the CPG drive | 6/6 | 0/6 | 0/6 |
| Falls after a rhythm kick | 46/48 | 31/48 | 14/48 |
| Falls after random pushes of 100-250 N | sideways impossible | 35/96 | 13/96 |

Not reached: the ankle push-off (-4 deg, healthy -10 to -25). Neither version climbs slopes. Default =
`results/phase2/cpg3d_params.json` (commissural coupling), sturdy = `cpg3d_params_matsuoka.json` (w_lr). Methods,
reasons and all limits: [docs/phase2/METHODOLOGY_3D.md](docs/phase2/METHODOLOGY_3D.md).

## Phase 3: RL-only walking controller, 3D and terrain

**Run it:** open `scripts\\run_phase3.py` and press Run. Watch it: `scripts\\tools\\run_walk_3d.py`.
Methods and reasons: [docs/phase3/METHODS.md](docs/phase3/METHODS.md).

The controller is one neural network (PPO): no recorded gait, no gait clock, no CPG. It walks blind, on what the
body can feel. All four walkers below use the same body, starting states and test courses. The two RL walkers had
the same amount of training (22.1 M steps); only the ground differed. The CPG walkers were tuned on level ground only.

| | RL trained on terrain | RL trained on level ground | CPG human-like | CPG sturdy |
|---|---|---|---|---|
| Terrain courses completed (of 280) | **276 (99 %)** | 153 (55 %) | 66 (24 %) | 162 (58 %) |
| of which kinds never trained on (of 120) | **117 (98 %)** | 43 (36 %) | 13 (11 %) | 65 (54 %) |
| Gait measures inside the human range (of 31) | 28 | 27 | 25 | 22 |
| Falls in 10 level walks | 0 | 0 | 0 | 0 |
| Speed on level ground (m/s) | 1.04 | 1.05 | 1.00 | 0.96 |
| Largest push survived, forward / back / left / right (N, 0.1 s) | 325 / 400 / 125 / 125 | 275 / 350 / 125 / 175 | 200 / 275 / 100 / 50 | 400 / 325 / 100 / 225 |

![Obstacles, mixed ground and waves at full difficulty](docs/phase3/terrain_walks.png)
![Success against difficulty](results/phase3/eval3d/sweep.png)

- **Terrain training is what made the difference.** The level-ground walker falls on all 40 slope courses, even the medium ones (ramps of 3-5 deg).
- **Where it breaks:** above the training range. At 1.25 times it completes 30 % of the obstacle courses (7.5 cm) and
  40 % of the mixed ones; at 1.5 times, 10 to 40 % of everything except side slopes and uneven ground (still 100 %).
- **Not human yet:** feet 2.5 cm apart sideways (human 3.2-11.2), no upward ankle bend while standing (0 deg, human
  5-18), thigh 2 deg too far back. The narrow steps go with weaker resistance to sideways pushes than an
  earlier version of the same walker (125 against 175-200 N).
- **Limit:** one training run per walker, so the luck of training is not measured. That belongs in Phase 6.

Full tables: `results/phase3/eval3d/`.

## Phase 3, first part: the 2D walker on level ground (16 December, earlier baseline)

**Run it:** open `scripts\\tools\\run_phase3_2d.py` and press Run. Outputs go to `logs\phase3\` and `results\phase3\`.

The controller is a PPO policy (Stable-Baselines3, 2 x 256 MLP) and nothing else: no recorded gait, no gait
clock, no CPG. It is `ExoGaitEnv(controller="rl_only")` in `src/exogait/sim/env.py`.

- **Observation (27):** torso height and pitch, 6 joint angles, 3 root velocities, 6 joint velocities, 2 foot
  contacts, 2 foot timers (time on the ground or in the air), and the previous action.
- **Action (6, continuous):** joint angle targets, `centre + scale x action` around a slight crouch, sent to the
  same position servos (50 Hz policy, 1 kHz physics).
- **Reward:** forward speed up to 1 m/s, alive, upright torso, minus mechanical power (about the cost of
  transport), action changes and overspeed. Four terms define *walking* without saying how to move: a
  touchdown pays only if the landing heel is in front of the other one and the foot was in the air for
  more than 0.3 s; step lengths of the two legs should match; a foot on the ground for more than 1 s
  costs; both feet in the air costs.
- **Training:** 1.5 M steps (8.3 hours of simulated walking), 4 parallel environments, 38 min on 4 CPU cores.

**Results (subject 2 body, flat ground, 10 starts of 20 s it never trained on; both controllers measured by
the same code, `experiments/rl_eval.py`):**

| Measure | CPG only (Phase 2) | RL only (Phase 3) |
|---|---|---|
| Episodes without a fall | 10 / 10 | 10 / 10 |
| Speed | 1.02 m/s | 1.17 m/s |
| Stride time / cadence | 1.04 s / 116 steps/min | 1.51 s / 80 steps/min |
| Stride time variability (CV, from foot contacts) | 15.5 % | 0.6 % |
| Torso pitch RMS | 2.5 deg | 1.5 deg |
| Step length asymmetry | 8.0 % | 0.5 % |
| Time with both feet in the air | 4.4 % | 0 % |
| Peak vertical GRF | 3.1 body weights | 3.1 body weights |
| Cost of transport (positive mechanical work / m g d) | 1.01 | 0.27 |
| Largest push survived, 0.1 s forward / backward | 50 N / 400 N | 300 N / 400 N (test max) |

**Findings worth reporting:**
- The reward had to define walking. With speed + alive + upright only, PPO walked at 0.85 m/s leaning 24 deg
  forward and dragging one leg. Adding air-time and long-stance terms gave a gallop (flight phases, one leg
  always in front, 214 steps/min). Requiring the landing foot to be in front and penalising flight gave
  alternating steps but a 50-70 % step asymmetry (a limp) on a symmetric body. A step-symmetry term fixed it.
  So "RL-only" still carries designer knowledge, in the reward instead of in an oscillator.
- The RL gait is very regular and cheap (CoT 0.27 vs 1.01) and survives 6 x the forward push of the CPG, which
  was the CPG's weak spot. But it is not human-like: 80 steps/min (healthy about 100-120), long lunging steps
  with the hip at its -40 deg extension limit, about 20 cm of vertical bounce, and the same 3 body-weight
  heel-strike peaks as the CPG.
- Stride variability measured from foot contacts is 15.5 % for the CPG (Phase 2 reported 1.7 % from the
  oscillator's own swing onsets): its feet chatter on landing. The contact-based number is the fair one for
  comparing the two controllers.
- One training seed so far. Phase 6 needs several seeds for statistics.

## Human body with an exoskeleton

`--model human` swaps the stick figure for a human-shaped body (pelvis, chest, head, arms, shaped limbs, shoes). The skeleton underneath is the same, so training behaves the same. `--exo pid` straps a powered exoskeleton to the paretic leg: a pelvis belt, thigh and shank struts and cuffs, a foot plate, and motors at the hip, knee and ankle (about 5.4 kg).

**How it works (the theory).**
- *Bodies and joints.* MuJoCo simulates rigid bodies connected by joints. Gravity, inertia and foot-ground contact come from physics, not from a script.
- *Two torque sources per paretic joint.* The person's own joint actuator and the exo motor act on the same joint in parallel. Total torque = human + exo, and both are logged, so you can see who does the work.
- *Stroke weakness.* `--weak 0.4` caps the person's paretic-side torque at 40 %. The weak leg then physically cannot produce the target gait alone.
- *The exo has its own brain.* It runs the dissertation's PID contralateral mirroring (`src/exogait/control/pid.py`). It compares each paretic joint with the healthy leg's angle half a cycle earlier and applies `assist x (Kp e + Ki int e + Kd de/dt)`, capped at 60/60/50 Nm.
- *The person learns to walk with the device.* The RL policy is the person, not the exo. Training it with the exo on simulates human-exo co-adaptation.

**The core experiment.** Same patient, same weakness, same target gait, with and without the exo:

```
python experiments\train_biped.py --subject 2 --mirror --model human --weak 0.4 --exo off
python experiments\train_biped.py --subject 2 --mirror --model human --weak 0.4 --exo pid
python experiments\eval_biped.py logs\phase3\runs\s02_mirror_human_w0.4_exo-off_seed0
python experiments\eval_biped.py logs\phase3\runs\s02_mirror_human_w0.4_exo-pid_seed0
```

Eval prints falls, measured step lengths and step asymmetry (from foot touchdowns), joint tracking error, and the exo's mean torque and positive work. `exo off` means the device is worn but unpowered, so both runs carry the same mass and only the assistance differs.

The mirror target copies the non-paretic leg, which in many of these patients is itself compensating. A reference built from the able-bodied adults would be a more natural target later.

## Layout

```
src/exogait/
  data.py             HDF5 loader, Subject, MATLAB-compatible preprocessing
  anthropometrics.py  segment lengths/masses (Winter 2009 fractions)
  gait.py             step asymmetry, kinematic gap, gap reduction
  sim/                stick biped (biped.py), human + exo body (human.py), reference gait, Gymnasium env (env.py)
  control/            exo controllers: PID mirroring (pid.py); CPG and ZMP to come
  terrain/            terrain profiles (milestone 3)
data/references/      reference gait JSON per subject (exported by experiments/export_references.py)
experiments/          baseline.py, view_reference.py, train_biped.py, eval_biped.py, rollout.py, plot_episode.py
run_*.py              click-to-run scripts with editable settings (see HOW_TO_RUN.md)
tests/
```

## Milestone 1 results

**Reproduction.** For subjects 1-4, the clinical scores and the step asymmetry match Appendix A of the report to 0.1 %:

| sID | FAC | Appendix A | Python (MATLAB method) | Measured from heel markers |
|---|---|---|---|---|
| 1 | 3 | 62.9 % | 62.9 % | 47.5 % |
| 2 | 4 | 11.8 % | 11.8 % | 8.0 % |
| 3 | 2 | 23.0 % | 23.0 % | 88.2 % |
| 4 | 3 | 2.7 % | 2.7 % | 0.5 % |

Two details had to be matched for this to work. The MATLAB code flattens all strides of a subject into one vector (`data.x(:)`). It then spline-resamples the longer side down to the shorter one.

**Finding: the step asymmetry metric.** The MATLAB step length is a pendulum estimate from hip-angle extremes, `L·(sin(max) + sin(|min|))`, taken over all concatenated strides. Measured step length comes from heel-marker positions at initial contact. Across all 50 subjects the two agree poorly (Pearson r = 0.17, see `docs/baseline_asymmetry.png`). There are two reasons:

- For most subjects the hip angle never goes negative, because Vicon hip angles are measured relative to the pelvis. In that case `sin(|min|)` *adds* to the step instead of measuring the excursion.
- Taking the max and min over every stride lets a single outlier stride set the value.

Subject 3, the most impaired (FAC 2), shows the effect clearly: 23 % estimated against 88 % measured. A measured metric should be the baseline for the research version. The hip-angle estimate stays only so the port can be checked against the report.

Other notes from the port:
- The kinematic gap in `controller_sim.m` is a mean absolute error. The report calls it an RMSE. Both are provided here.
- The dataset includes measured ground reaction forces, moments and EMG per stride. The MATLAB GRF is synthesised partly from the step asymmetry value, so milestone 4 can use measured GRF and a force-plate ZMP instead.
