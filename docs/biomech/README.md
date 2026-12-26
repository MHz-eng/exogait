# Gait decisions from human biomechanics

Run: `scripts\tools\run_biomech_analysis.py` (press Run, ~4 min). Code: `src/exogait/biomech/`
(norms, rules, assess), `experiments/biomech_eval.py`. Results: `results/biomech/`.

## Why
The CPG walker bounced: both feet were off the ground ~4-6 % of the time. A controller can be tuned
until a symptom goes away, but the rule for what it *should* do comes from how a human gets through a
stride. This module writes those rules down, measures any walker against human bands at 1 kHz, and
gives plain functions (no simulator dependency) that a CPG, an RL policy or an exoskeleton can call.

## What a human does in one stride (decisions in order)
| Phase (% stride) | What happens | Decision |
|---|---|---|
| Terminal swing (87-100) | hamstrings brake the leg, knee extends to ~0-5 deg, ankle neutral | arrive ready: straight knee, slow heel |
| Loading response (0-12) | knee yields 15-20 deg (eccentric quadriceps, ~3 Nm/rad/kg), ankle plantarflexes ~5 deg (heel rocker), GRF rises to 1.1-1.2 BW | accept the load gradually, both feet stay down |
| Contralateral toe-off (~10-12) | trailing foot lifts once the leading leg carries the body | lift only after load transfer |
| Mid/terminal stance (12-50) | knee re-extends, tibia rolls over the foot, heel rises ~40 %, thigh ~10-20 deg behind | |
| Pre-swing (50-62) | push-off: ankle to 15-20 deg plantarflexion, ~2.5-3 W/kg; knee flexes to ~35-40 deg | push off *before* the other foot lands (step-to-step transition) |
| Swing (62-100) | knee peaks 60-65 deg at ~73 %, toe clearance ~1-2 cm | start swing when the hip is extended and the leg unloaded |

## Rules (src/exogait/biomech/rules.py)
1. **Toe-off load gate** `toe_off_allowed(lead_bw, trail_bw, lead_settled_s, since_lead_contact_s, stride_time)`:
   trailing leg may start swing when the leading foot carries >= 80 % of the load for 30 ms, and at least
   6 % of a stride after its heel strike; after 25 % it is allowed anyway. `ToeOffGate` keeps the timers.
2. **Spring-like knee yield** `knee_yield_step(prev, load_bw, since_contact_s, dt, stride_time)`:
   0.26 rad per BW from the first newton (15 deg at 1 BW), cap 20 deg, may grow only in the first 20 %
   of the stride, then relaxes (0.15 s). Replaces "yield above 1 BW", which a human-like load (1.1-1.2 BW)
   would barely trigger.
3. **Landing check** `landing_ok(knee, heel_down_speed)`: knee <= 10 deg, heel <= 0.5 m/s (design value).

## Findings (subject 2, flat, 5 x 20 s)
See `results/biomech/table.md`. Short version:
- The walker lands on a knee bent ~46-50 deg with the ankle ~20 deg dorsiflexed and the heel arriving at
  ~1.1-1.3 m/s; then the knee straightens under load (human: lands ~5 deg, yields to ~18 deg).
- The ankle never plantarflexes (min ~+10 deg): no push-off. The trailing foot is lifted passively ~6 %
  after the leading heel strike, before the CPG switches it to swing (~17 %). Double support ~11-12 %
  (human ~20 %), CoM excursion 6.5-11 cm (human 4-5).
- Knee yield above 1 BW: flight gone, rebounds 1.39 -> 0.50 per stride. Spring-like yield (rule 2) plus
  gate: rebounds 0.00, stride CV 22.7 -> 14.1 %, CoM 7.7 -> 6.5 cm, speed 0.96 -> 0.92 m/s, no falls.
  The gate never had to hold (the CPG already waits); the early toe-off is physical and needs push-off.
- Changing single push-off or landing parameters by hand made it fall: the posture fixes need a
  re-tune with these bands as objectives.

Update 26 December: that re-tune is done, on a 3D body: `docs/phase2/METHODOLOGY_3D.md`. Two measures were
corrected on the way: mean trunk lean was missing, and push-off is now read around toe-off only.

## Stroke dataset (50 subjects, paretic leg, `results/biomech/stroke_dataset.csv`)
Knee at heel strike 20 +- 9 deg (healthy ~5), loading yield 3.8 +- 4 deg (healthy ~10-15; r = 0.66
with speed), swing knee 56 +- 10 deg, thigh extension -7.6 +- 7 deg (healthy -10 to -20), push-off
plantarflexion -3.7 +- 7.6 deg (healthy -15 to -20), speed 0.47 m/s. Non-paretic curves are averaged on
the paretic clock (peaks smeared) and are not used.

## Sources
Perry & Burnfield 2010 (Gait Analysis); Winter 2009 (Biomechanics and Motor Control of Human Movement);
Nilsson & Thorstensson 1989 (GRF vs speed); Shamaei et al. 2013 PLoS ONE (knee quasi-stiffness);
Donelan, Kram & Kuo 2002 (step-to-step transition work); Duysens & Pearson 1980, Pearson 1995 (load and
hip signals for stance/swing); Hof et al. 2005 (extrapolated CoM); Dean et al. 2019 (post-stroke
propulsion and swing); Awad et al. 2017 (paretic ankle exosuit).
