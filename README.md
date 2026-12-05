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

## Setup

```bash
pip install -e '.[dev]'
```

Download `MAT_normalizedData_PostStrokeAdults_v27-02-23.mat` (2.9 GB) from the
[Figshare collection](https://doi.org/10.6084/m9.figshare.c.6503791.v1) (article
"Post-processed MAT-files ... of 50 adults with stroke"). Put it in `data/` or point
`EXOGAIT_DATA` at it.

```bash
pytest                          # unit tests; dataset tests run if the .mat is present
python experiments/baseline.py  # writes results/baseline.csv for all 50 subjects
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
python experiments/train_biped.py --subject 2             # 2. train (Ctrl+C saves; --resume runs/... continues)
tensorboard --logdir runs                                 #    watch ep_rew_mean / ep_len_mean rise
python experiments/eval_biped.py runs/s02_patient_seed0   # 3. watch it walk and get tracking RMSE per joint
```

Choices worth knowing:
- `--subject N` picks the patient (1-50). sID 2 (FAC 4, 0.87 m/s) is the easiest start. FAC 2 patients walk slowly and unsteadily, so they are harder.
- `--mirror` trains on the symmetric target the exoskeleton aims for: both legs follow the non-paretic leg, half a cycle apart. Comparing a `patient` policy with a `mirror` policy for the same body is the bridge back to the exoskeleton controller.
- The policy outputs residuals on top of the reference joint angles, sent to PD servos. The reward is DeepMimic-style (pose, velocity, speed, upright). The details are in `src/exogait/sim/env.py`.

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
python experiments\eval_biped.py runs\s02_mirror_human_w0.4_exo-off_seed0
python experiments\eval_biped.py runs\s02_mirror_human_w0.4_exo-pid_seed0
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
experiments/          baseline.py, view_reference.py, train_biped.py, eval_biped.py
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
