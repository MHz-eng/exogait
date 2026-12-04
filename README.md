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

## Layout

```
src/exogait/
  data.py             HDF5 loader, Subject, MATLAB-compatible preprocessing
  anthropometrics.py  segment lengths/masses (Winter 2009 fractions)
  gait.py             step asymmetry, kinematic gap, gap reduction
  control/            CPG, PID, ZMP (milestones 2-3)
  terrain/            terrain profiles (milestone 3)
experiments/baseline.py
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
