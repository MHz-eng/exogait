# Roadmap

Each phase has to produce something that can be tested before the next one starts. Last updated 30 December 2026.

## ✅ Phase 1: simulation foundation
- [x] Python environment with MuJoCo and Gymnasium
- [x] Biped model, scaled to each patient's height, mass and leg length
- [x] Joints, actuators and contact physics
- [x] Fixed timestep (1 kHz physics, 50 Hz control)
- [x] One reusable simulation environment for every controller
- [x] Logging, plots and video

## ✅ Phase 2: CPG-only controller
- [x] Matsuoka oscillator from the dissertation
- [x] Oscillator coupling and left/right coordination, with a study of a biologically based (commissural) alternative
- [x] Oscillator output mapped to joint targets, with joint-level PID
- [x] Stable walking on level ground
- [x] Tuning for speed, stability and energy, then towards healthy human gait
- [x] Move from a 2D to a 3D body, so the walker has to balance sideways

Still open: the ankle push-off is weaker than in healthy gait, and the CPG alone can't walk up slopes.

## ✅ Phase 3: RL-only controller
- [x] Observations, continuous joint actions and reward
- [x] PPO with Stable-Baselines3, on level ground first
- [x] Randomised terrain: slopes, side slopes, uneven ground, obstacles
- [x] Evaluation on terrain kinds never seen in training (waves, steps, mixed)

Still open: steps are too narrow, and sideways pushes are the weak spot.

## ✅ Phase 4: CPG + RL hybrid
- [x] Architecture: the policy changes CPG parameters and does not drive the joints directly
- [x] Choice of parameters it may change: tempo, landing threshold, trunk lean, and thigh, knee, ankle, push-off and step-width settings per leg
- [x] Hybrid reward: the RL-only reward plus a small cost for changing the CPG
- [x] Pilot runs to choose the starting CPG (the sturdy version)
- [x] Training on level ground, then on progressively harder terrain
- [x] Adaptation (grades) and recovery (pushes, disturbed rhythm) tested against the other controllers

Still open: no ankle push-off, a disturbed rhythm is handled no better than by the CPG alone, and RL only is better on the hardest waves and obstacles.

## Phase 5: advanced terrain training
- [ ] Larger height changes, slopes and inclines
- [ ] Stepping stones and harder obstacles
- [ ] Changing friction
- [ ] Moving platforms
- [ ] External disturbances during training
- [ ] Generalisation to unseen terrain

## Phase 6: comparative evaluation
- [ ] Fixed CPG, RL-only and hybrid compared under the same conditions
- [ ] Success rate, falls, energy use, stability, recovery and generalisation
- [ ] Ablation studies
- [ ] Several training seeds and a statistical analysis

## Phase 7: further research
- [ ] Terrain perception
- [ ] Predictive foot placement
- [ ] Online adaptation
- [ ] Transfer to a lower-limb exoskeleton
- [ ] Human-in-the-loop assistance

## Later: ROS 2
- [ ] Move the project to ROS 2 (scope and timing not set yet)

## Parts of the dissertation still to port
- [x] Data loading, body scaling and baseline step asymmetry (matches the dissertation for the four subjects checked)
- [x] PID mirroring controller for the exoskeleton leg (2D model)
- [ ] Check the dissertation's gap-reduction results in Python
- [ ] Zero Moment Point balance layer
- [ ] Controlled results for all 50 stroke subjects
