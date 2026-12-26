# Phase 3 in 3D: which methods, and why

Working record of the choices behind the RL-only walker on the 3D body and on terrain. Each entry gives the
requirement, the choice, the reason, and what was tried instead.

## Requirements
1. A controller that is learned only: no recorded gait, no gait clock, no CPG, so it can be compared with the
   CPG (Phase 2) and later with the hybrid (Phase 4).
2. Human-like walking, judged by the bands in `src/exogait/biomech/norms.py`, not only "does not fall".
3. Slopes, uneven ground and obstacles, tested on ground it has never seen.
4. The same body, ground, starts and measures for every controller.
5. Trainable on a 4-core computer without a GPU.

## Terrain (`src/exogait/terrain/`)
| Choice | Why |
|---|---|
| A course is a pure function of (family, difficulty, seed) | Every controller can be sent over exactly the same ground, so differences come from the controller. Paired tests become possible. |
| One height field plus boxes, compiled once and rewritten at each reset | A new course costs milliseconds; recompiling the model would dominate training time. Height maps cannot make the vertical face of an obstacle, so obstacles are boxes. |
| Level walking uses the plain floor plane | Flat results are identical with and without terrain in the model (tested). |
| Maximum slope 10 deg, cross-slope 6 deg | The accessibility limits are 4.8 deg (1:12) along a ramp and 1.2 deg (1:48) across it, so difficulty 0.5 is already an accessible ramp and 1.0 is a steep street. |
| Uneven ground: +-3 cm, bumps about 0.4 m apart | Longer than a foot and shorter than a step, so each foot lands at its own height and tilt. |
| Obstacles up to 6 cm high, 10-30 cm long, 1-2.5 m apart | The ADA guide limits an untreated level change to 6 mm (13 mm bevelled). The swing foot normally clears the floor by only 1-2 cm, so a walker that cannot see must recover from a trip above that. |
| Three families kept out of training: waves, steps, mixed | Generalisation is only shown on ground of a kind it has not met. New seeds of trained families test something weaker, and are reported separately. |

## Learning
| Choice | Why |
|---|---|
| PPO (Stable-Baselines3) | Continuous actions, stable, the standard for legged robots, and the project plan's choice. |
| Actions are joint angle targets for position servos, 50 Hz | Same as the 2D walker. The servo handles fast disturbances between decisions, which makes learning much easier than torques. |
| Blind policy, seeing critic (asymmetric actor-critic) | Terrain perception is Phase 7, and the CPG is blind too. The value estimate, which exists only in training, does see the ground ahead: that reduces noise in learning without giving the walker extra information. |
| Symmetry built into the network | The body is symmetric. The 2D walker limped (50-70 % step asymmetry) until asymmetry was punished. Building it in removes the problem instead of trading it off in the reward, and each step of experience teaches both legs. |
| Adaptive difficulty per terrain family | After Rudin et al. 2021: harder after success, easier after covering less than half the distance; mastered families return at random levels so they are not forgotten. |
| Helping hand that fades (`Assist`) | After Yu et al. 2018. Without it training stalled at falls after 1.2 s (see below). |
| 2 ms physics step in training, 1 ms in every test | Twice as fast. All reported numbers use the project's 1 ms step. |

## Reward: what each part is for
Weights are in `WEIGHTS` (`src/exogait/sim/walk3d.py`), limits come from `src/exogait/biomech/norms.py` where it has them.

| Group | Terms | Why |
|---|---|---|
| Task | speed, heading, upright, survival, effort, torque, smoothness | What a walker is for. Posture and survival pay in full only at walking speed. |
| Walking | no flight, no foot down for over 1 s, no step behind the other foot | Defines alternating steps without a clock. |
| Human gait | swing time, double support, knee at landing, knee yield, swing knee, step width, landing speed, peak load, push-off, toe lift, thigh behind the body | Each one is a human range, never a recorded curve. Inside the range there is no reward or cost, so the policy chooses its own gait there. |

## What went wrong on the way
| Trial | Result | Change |
|---|---|---|
| Few learning passes per batch | after 1.2 M steps still falling after 1.0 s | batches of 1024 instead of 4096, 6 passes instead of 5, less initial noise |
| No assist | stuck at falls after 1.2 s for 1.7 M steps while the exploration noise collapsed | assist, and a floor on the noise |
| Assist, posture always rewarded | learned to stand still for 20 s | posture only pays while moving; falling behind ends the episode; the assist also pulls forward |
| First unaided walk | 166 steps/min, 43 % double support, 32 deg swing knee | swing time scored linearly (the first version was flat far from the target), double support over 0.15 s penalised |
| Cadence fixed | landing force 2.3 body weights | load sampled every 4 ms in training: the spike lasts a few ms and a 50 Hz reward never saw it |
| First terrain policy | feet 3 cm apart sideways, like a tightrope | step width scored, first against 17 cm from the literature (Herssens et al.) |
| Terrain policy at full difficulty | toes lifted to 29 deg in swing, push-off 10 deg | toe lift, push-off and thigh terms |
| Step width target of 17 cm | contradicts this project's own healthy adults, whose heels are 3.2-11.2 cm apart (the papers do not all measure the same distance) | the dataset's range is used for both reward and test |

The shipped policies went through these stages, so their reward changed on the way. The last stage
(2 M steps on terrain; 5 M on level ground for the twin, which had missed the ankle stage) used the final weights. `TRAIN = True` in `run_phase3.py` uses the final weights from the start; that shorter recipe has
not been run end to end yet.

## How it is tested
- Success = no fall in 20 s and at least half the asked distance. A walker stuck against an obstacle fails.
- 20 courses per family and difficulty, the same courses and starting states for every controller, 95 % Wilson intervals.
- **Flat-only twin.** To know what terrain training adds, a second policy got the same number of steps from the
  same starting policy, on level ground. Comparing with the policy from before terrain training would mix up
  "more training" and "terrain training".
- Difficulty goes on to 1.5 to find where the walker breaks.

## Results (26 December 2026)
Training steps: terrain walker 6.04 M level + 11.04 M terrain + 3.01 M ankle stage + 2.02 M last stage = 22.1 M; level-ground
twin 6.04 M + 11.0 M + 5.01 M = 22.1 M. Tables: `results/phase3/eval3d/`; summary in the README.

The ankle and step-width stages were checked for what they cost. On the fixed suite the change is within chance (278 of
280 courses before, 276 after; hard mixed ground 20 of 20, then 18 of 20). Outside the training range the final walker is somewhat weaker: all
families together 80 % before and 79 % after at difficulty 1.25, but 59 % and 43 % at 1.5 (70 courses each).
Sideways push resistance fell from 175-200 N to 125 N. The final one is shipped because its ankle motion is human
(swing peak 2 deg, was 29) and Phase 3 is judged inside the training range; the older policy is not in the package.

## Limits of these results
- The reward and the gait table use the same human ranges for about a dozen measures (cadence, landing load, knee,
  ankle, step width). Being inside those ranges shows the training worked; it is not independent evidence of
  human-likeness. The measures with no term of their own in the reward (ankle moment, vertical and
  sideways centre-of-mass motion, cadence regularity) are the fairer check.
- One training seed per policy. The intervals cover courses and starts, not the luck of training. Phase 6 needs several seeds.
- The 20 starting states are reused for every family, so families are not independent samples.
- Obstacles span the whole path and are level across it. There is nothing to walk around.
- One body size (subject 2), with equal strength on both sides. The symmetric network is only right while the
  body is symmetric; a weak paretic leg will need it switched off.
- Torso and pelvis are one rigid body and the feet have no toe joint, which limits how human push-off can be.

## Sources
- Rudin et al. 2021, *Learning to Walk in Minutes Using Massively Parallel Deep RL*, https://arxiv.org/abs/2109.11978
- Yu, Turk, Liu 2018, *Learning Symmetric and Low-Energy Locomotion*, https://arxiv.org/abs/1801.08093
- Abdolhosseini et al. 2019, *On Learning Symmetric Locomotion*, https://www.cs.ubc.ca/~van/papers/2019-MIG-symmetry/2019-MIG-symmetry.pdf
- Pinto et al. 2018, *Asymmetric Actor Critic for Image-Based Robot Learning*
- Herssens et al. 2020, step width 17 +- 3 cm in adults (tried, then replaced by the dataset's range), https://pmc.ncbi.nlm.nih.gov/articles/PMC7276550
- US Access Board, floor surfaces, https://www.access-board.gov/ada/guides/chapter-3-floor-and-ground-surfaces, and ramps, https://www.access-board.gov/ada/guides/chapter-4-ramps-and-curb-ramps/
