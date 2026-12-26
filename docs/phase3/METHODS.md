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

## What went wrong on the way (3D, level ground)
| Trial | Result | Change |
|---|---|---|
| Few learning passes per batch | after 1.2 M steps still falling after 1.0 s | batches of 1024 instead of 4096, 6 passes instead of 5, less initial noise |
| No assist | stuck at falls after 1.2 s for 1.7 M steps while the exploration noise collapsed | assist, and a floor on the noise |
| Assist, posture rewarded always | learned to stand still for 20 s | posture and survival only pay in full at walking speed; falling behind ends the episode; the assist also pulls forward |

## Sources
- Rudin et al. 2021, *Learning to Walk in Minutes Using Massively Parallel Deep RL*, https://arxiv.org/abs/2109.11978
- Yu, Turk, Liu 2018, *Learning Symmetric and Low-Energy Locomotion*, https://arxiv.org/abs/1801.08093
- Abdolhosseini et al. 2019, *On Learning Symmetric Locomotion*, https://www.cs.ubc.ca/~van/papers/2019-MIG-symmetry/2019-MIG-symmetry.pdf
- Pinto et al. 2018, *Asymmetric Actor Critic for Image-Based Robot Learning*
- Herssens et al. 2020, step width 17 +- 3 cm in adults, https://pmc.ncbi.nlm.nih.gov/articles/PMC7276550
- US Access Board, floor surfaces, https://www.access-board.gov/ada/guides/chapter-3-floor-and-ground-surfaces, and ramps, https://www.access-board.gov/ada/guides/chapter-4-ramps-and-curb-ramps/
