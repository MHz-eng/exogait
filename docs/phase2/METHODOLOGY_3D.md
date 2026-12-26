# The human-like 3D CPG walker: methods and why they were chosen

Written while the work was done (26 Dec 2026), as raw material for a methods chapter. Code:
`src/exogait/sim/biped3d.py` (body), `src/exogait/control/cpg3d.py` (controller),
`src/exogait/biomech/` (what "human" means, and measuring it), `experiments/cpg_tune_human.py`
(tuning), `experiments/cpg_human_eval.py` (evaluation). Results: `results/phase2/human/`.

## 1. Requirements

| Requirement | Where it comes from | What it ruled out |
|---|---|---|
| 3D, not a plane | the MATLAB project works in x, y, z and checks a two-axis ZMP | tuning the 2D walker further |
| Decisions grounded in human biomechanics, not tuned until a symptom goes | project rule since 18 Dec | copying a trajectory, or adding a penalty per symptom |
| The dissertation's Matsuoka oscillator stays the rhythm source | continuity with the dissertation | replacing the CPG by a planner or a learned policy |
| A few meaningful parameters | Phase 4: the RL policy will adjust CPG parameters | a large neural or spline controller |
| Same body and settings for CPG, RL and hybrid | Phase 6 compares them | a separate model per controller |
| Runs on a laptop, no new installs | how the project is used | GPU simulators, external optimisers |

## 2. The 3D body

| Choice | Why | Alternative not taken |
|---|---|---|
| Hip abduction + rotation, ankle inversion per leg (12 actuated joints) | the three sideways mechanisms people use are foot placement (hip), pelvis support (hip abductors) and ankle roll; rotation is needed to steer, because the standing foot is fixed to the floor by friction | hip abduction only: cannot hold a heading; a full muscle model: far more parameters than the question needs |
| Joint order flexion, abduction, rotation | Vicon Plug-in Gait / ISB order, so angles compare directly with the dataset | |
| Hip joints 0.10 x height apart (17 cm) | hip joint centre spacing; the 0.191 x height in the MATLAB code is the body width at the hips and gives a 33 cm wide stance | |
| Trunk and pelvis one rigid body, arms as fixed masses | keeps the dissertation's segment set; the arms give the trunk a realistic turning inertia | waist joint: 3 more joints without a question that needs them |
| Slides + yaw-roll-pitch hinges at the root | every coordinate stays a readable angle for controllers and logs; singular only when lying down | free joint with quaternion |
| Four contact spheres per foot | same support area as the sole, stable on uneven ground, cheap | box foot |

Checks (`tests/test_sim3d.py`): total mass equals the patient's, standing load equals body weight and is
shared equally, mirrored starts give mirrored motion, joint signs, sideways push, legs cannot cross.

## 3. What counts as human

Two sources, kept separate in `biomech/norms.py`:
- textbook bands (Perry & Burnfield 2010, Winter 2009, ...), as used since 18 December;
- the **able-bodied half of the project's own dataset** (Van Criekinge et al. 2023; 138 adults, 118 of
  them at 0.9-1.4 m/s): 5th-95th percentiles for speed, ankle and all sideways measures, and mean
  curves of every joint. `experiments/able_bodied_norms.py` extracts them once; the small result files
  ship in `data/norms/`, so the 6 GB file is not needed again. The dataset also confirms the textbook
  bands (for example swing knee 49-66 deg, median 58; knee at landing 0-16 deg, median 8).

Simulated walks are measured the same way at 1 kHz (`biomech/record.py`, `assess.py`), because the 50 Hz
log misses 20-60 ms foot bounces.

The stroke half of the dataset does have sideways data (hip abduction, pelvis, trunk, marker positions):
`data/norms/stroke_subjects.csv`. Stroke survivors walk with a wider step (median 11.8 against 6.9 cm)
and sway more (6.0 against 2.3 cm). This gives a target to compare against once weakness is simulated.

## 4. The controller

Kept: Matsuoka half-centres per leg, left/right coupling, swing targets blended over the flexor burst,
SIMBICON-style forward foot placement, stance hip holding the trunk, joint PD at 1 kHz.

| Added | Human counterpart | Why this form |
|---|---|---|
| Pre-swing phase: the first part of the flexor burst while the foot is still loaded | hip flexors switch on in pre-swing (50-60 % of the stride), before toe-off | the oscillator gives 50/50 bursts, so "flexor on = swing" cannot give the human 60/40 stance/swing or 20 % double support. Reading the burst this way fixes the timing without distorting the oscillator |
| Toe-off load gate | unloading the trailing leg triggers swing (Duysens & Pearson 1980) | rule from the biomechanics rule book; stops a leg lifting before the other carries the body |
| Push-off in late stance and pre-swing, scaled with speed | calf push-off supplies most of the forward energy and grows with speed | without the speed term, any strong push-off made the walker run away and fall |
| Undamped ankle during push-off | the calf releases energy quickly | stance damping at 5 rad/s cancelled the push-off torque |
| Spring-like knee yield in loading | eccentric quadriceps, about 3 Nm/rad/kg | rule 2 of the rule book; now part of the tuned gait, not bolted on |
| Near-critical swing damping at the knee | | the Phase 2 damping (30 Nm s/rad) made the knee lag about 0.1 s behind its target, which is why it landed at 46 deg |
| Foot placement at the extrapolated centre of mass | Hof et al. 2005, 2008 | the stepping strategy of the dissertation's ZMP layer: XcoM uses the same inverted pendulum as its ZMP fallback, and says where to step rather than only whether the ZMP is inside the foot |
| Abductor weight support + pelvis levelling | gluteus medius | the body hangs about 8 cm inside the stance hip; a PD alone would sag about 9 deg |
| Ankle roll towards the XcoM (max 2.5 cm) | subtalar ankle strategy | the first, smallest strategy in the dissertation's ankle-hip-step order |
| Hip rotation holds the heading | | |

## 5. Tuning

- **Objective**: survival first; then the distance outside each human band, scaled by half the band's
  width and passed through log(1 + x); plus the mean distance to the healthy joint curves in SDs, the
  cost of transport, and a term that makes the body step at the oscillator's rhythm. Inside a band there
  is nothing to gain. The logarithm stops one unreachable band from dominating.
- **Search**: random search for anything that walks, then CMA-ES. Reasons: no usable gradient through
  contacts and falls; 40 interacting parameters (hand-changing one made the old walker fall); and it
  needs only a few thousand evaluations, each a 10 s walk. The Phase 2 tuner (random perturbation of the
  best few) does not learn which parameters must move together.
- **Against overfitting**: every generation gets new random starts, half the walks have neural noise on
  the CPG drive, and pushes from random directions and moments are added in the later generations. The final
  tests use starts the tuner never saw.
- **Last round (`--robust`)**: every candidate walks once with neural noise, takes two pushes of 100-220 N
  from any side, and gets one quarter-cycle kick to its rhythm. Tuning on plain walks alone gave a gait
  that looked right and fell when its rhythm was disturbed.

### A measure that was missing: trunk lean

The first tuned walker met 26 of 29 bands and leaned 15 deg forward all the time. The bands limited how
much the trunk *moves* (range under 8 deg), not how it is *held*, so the search used the lean as free
propulsion: held upright, the same walker slowed down or fell. It showed up in an ordinary log column,
not in the bands. The fix is a band for the mean lean, measured in the dataset as the hip-to-shoulder line
(a one-piece trunk has no separate thorax): -4.3 to 6.9 deg, median -1.3, in 117 adults. It weighs as much
as speed and push-off. Both walkers were then tuned again from an upright start.

### A measure that looked at the wrong moment: push-off

The next version scored -8 deg of plantarflexion. The stride curves showed where it came from: the ankle
dropping just after landing. At toe-off the ankle was still at +4 deg, against -14 deg in healthy adults.
The measure took the minimum over the whole stride. It is now the minimum within 10 % of the stride either
side of toe-off (the healthy values stay the same), the ankle angle in swing has its own band, the push-off
has its own ankle damping (`kd_ank_pre`), and the distance to the whole joint curves weighs more, so one
good peak cannot stand in for a movement.

The general point: a search meets the measures it is given and pays with the ones it is not given. The band
table is therefore read together with the figures and the raw logs.

## 6. Body size

The parameters are tuned on one patient (subject 2) and scaled to other bodies by dynamic similarity: at an
equal Froude number, times and speeds go with the square root of leg length and distances with leg length
(Hof 1996), torques with mass. On an earlier version this cut falls on the 50 patients' bodies from 15 to 7
without tuning. Better than re-tuning per patient, because it is one rule instead of 50 parameter sets.

## 7. Left/right coupling

Both couplings of the December study were tuned with equal effort up to the push-off correction: `matsuoka`
(w_lr, the dissertation's) and `commissural` (V0D, V0V, V3 pathways with hip and load feedback).

- **Default: commissural.** At that point it met 26 of 30 bands against 22 for the best w_lr version, and it is the
  anatomically grounded design.
- **w_lr is sturdier** and is kept in `results/phase2/cpg3d_params_matsuoka.json` (table below).
- Only the commissural walker was tuned again after the push-off correction. The final table therefore
  compares two walkers, not the couplings as such.
- **For Phase 4 the w_lr version is the better starting point**: it is far steadier on uneven ground and under
  pushes, at the price of a less human ankle and trunk.

## 8. Results (subject 2, starts the tuner never saw)

| | 2D walker | 3D default (commissural) | 3D sturdy (w_lr) |
|---|---|---|---|
| Healthy-gait bands met | 7 of 24 | 25 of 31 | 22 of 31 |
| Knee at landing (healthy 0-10 deg) | 46 | 11.4 | 9.2 |
| Cost of transport | 0.99 | 0.33 | 0.32 |
| Speed (m/s) | 1.03 | 1.00 | 0.96 |
| Falls, 10 plain walks | 0 | 0 | 0 |
| Falls, noise on the drive | 6/6 | 0/6 | 0/6 |
| Falls, rhythm kick at a random moment | 46/48 | 31/48 | 14/48 |
| Falls, random pushes 100 / 150 / 200 / 250 N, any direction (24 each) | cannot be pushed sideways | 2 / 5 / 10 / 18 | 0 / 3 / 4 / 6 |
| Falls on the 50 patients' bodies | not tested | 15 | 2 |
| Ankle at push-off (healthy -10 to -25 deg) | +10.0 | -4.4 | +4.6 |
| Trunk lean (healthy -4.3 to 6.9 deg) | 0.1 | 6.4 | 8.1 |
| Courses completed of 10, medium / hard: side slope | not tested | 7 / 3 | 10 / 10 |
| ... uneven ground | not tested | 9 / 2 | 10 / 10 |
| ... obstacles | not tested | 5 / 0 | 8 / 0 |
| ... slope | not tested | 0 / 0 | 1 / 0 |
| Largest push forward / backward, no fall in 6 | 400 / 400 N | 250 / 150 N | 400 / 325 N |

Tables, curves and ablation: `results/phase2/human/`. Notes on reading them:
- The six kicks of the older test all come at 10.0 s and rise or fall together; the random-moment test is
  the reliable one. The same holds for "largest push survived", which depends on single walks.
- The ablation says what the walker cannot do without: sideways foot placement and its speed term, abductor
  support, ankle roll, heading control and knee yield (4 of 4 falls each). Pre-swing and the touchdown reset
  can be switched off without a fall in this version, so they are not needed for level walking.

## 9. What it does not reach

- **Ankle push-off.** The ankle reaches -4 deg, healthy is -10 to -25. Switching the push-off off costs speed
  (1.00 to 0.81 m/s) but leaves this angle unchanged, so the plantarflexion comes from early swing, about
  10 % of the stride after toe-off, and not from the push. Stronger push-off settings made it fall.
- Narrow misses: knee at landing 11.4 (0-10 deg), its yield peaks too early (5 against 8-20 % of the stride),
  peak load 1.34 (1.0-1.3 BW), load on the leading leg at toe-off 0.72 (0.8-1.3 BW), speed 1.00 (at the edge).
- Pushes forward and backward: weaker than the 2D walker, which cannot fall sideways.
- Slopes: tuned on level ground only, it completes 0 of 10 gentle slopes. This is what Phase 4 is for.
- Body: rigid trunk, no toe joint, no human or exoskeleton body in 3D yet, no stroke weakness. The missing toe
  joint may be one reason for the weak push-off; that was not tested.
