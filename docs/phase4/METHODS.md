# Phase 4, the CPG + RL hybrid: which methods, and why

Working record of the choices behind the hybrid walker. Code: `src/exogait/sim/hybrid3d.py` (what the policy
sees, sets and is rewarded for), `Modulation` in `src/exogait/control/cpg3d.py` (where it enters the CPG),
`experiments/train_walk3d.py --base` (training), `experiments/hybrid_eval.py` (tests).

## 1. Requirements

| Requirement | Where it comes from | What it ruled out |
|---|---|---|
| The CPG stays the source of the gait; RL adjusts its parameters | project plan, Phase 4 | a policy that adds torques or joint angles on top of the CPG |
| It must be clear which parameters RL may change, and what each one means | project plan; later use on an exoskeleton | exposing all 60 tuned numbers |
| Harder ground than the CPG can handle, slopes above all | the CPG alone completes no hard slopes or obstacles | tuning the CPG further by hand |
| Comparable with CPG-only and RL-only (Phase 6) | project plan | a different body, reward, terrain or test per controller |
| Gait inside the human bands | project rule since 18 December | rewarding only speed and survival |
| Room for moving platforms, friction and pushes (Phase 5) | project plan | terrain-specific logic in the controller |
| Trains on a 4-core computer | how the project is used | large networks, GPU simulators |

## 2. Architecture

    body sensors + CPG phase -> policy, 50 Hz -> 17 parameter offsets -> CPG walker -> joint PD, 1 kHz -> 12 torques

| Choice | Why | Alternative not taken |
|---|---|---|
| The policy sets offsets on CPG parameters, never a joint | It mirrors the usual view of human control: the brain sets tempo, posture and movement size, the spinal rhythm and reflexes time the muscles. Every action has a name and a unit, so what was learned can be read. | Joint residuals on top of the CPG. They are stronger, but the policy can then override the CPG and the hybrid turns into RL with a clock. |
| Action 0 is the tuned CPG walker, exactly (tested bit for bit) | Training starts from a walker that walks. The RL-only walker needed a fading "helping hand" to learn at all; the hybrid does not. | Learning the parameters from random values |
| Offsets change at every control step, not once per stride | A trip has to be answered within the step it happens in | One setting per stride: smoother, too late for recovery |
| The phase logic, left/right coupling, touchdown reset and balance reflexes are not adjustable | They are what makes it a CPG walker, and they keep it standing while the policy is still poor | |
| Blind policy, critic that sees the ground, left/right symmetric network, 2 x 256 units | Same as the RL-only walker, so differences come from the CPG and not from the network | |
| The policy also sees each leg's place on the CPG cycle | Without it the policy cannot know what an offset will do next | |

## 3. What RL may change

| Setting | Range | Per leg | Human counterpart |
|---|---|---|---|
| tempo | +-35 % | no | cadence |
| landing: how far through the swing a touchdown must come to end it | +-60 % of the swing | no | foot-load reflex that ends the swing |
| trunk lean | +-14 deg | no | leaning into a slope |
| swing thigh target | +-20 deg | yes | step length |
| knee in early swing | +-29 deg | yes | foot clearance |
| ankle in swing | +-17 deg | yes | toe clearance and landing |
| knee at landing and in stance | +-23 deg | yes | leg length: stepping up or down |
| ankle in stance | +-14 deg | yes | matching the ground's slope |
| push-off | +-23 deg | yes | calf push-off |
| foot placement outside the extrapolated centre of mass | +-6 cm | yes | step width |

Left out on purpose: the oscillator constants and coupling weights (they define the CPG), the reflex and PD
gains (a policy that sets gains can hide a bad gait behind stiffness), and the neural noise. The groups
rhythm, posture, swing, stance, push and width can be switched off one at a time (`--freeze`), which is the
ablation Phase 6 needs.

## 4. Reward

The reward is the RL-only walker's, term by term (task, definition of walking, human bands; see
`docs/phase3/METHODS.md`), plus one term: `modulation`, -0.1 x mean(action^2). It makes departing from the
CPG's own gait cost something, so the policy steps in where it helps.
Sharing the reward matters more than a tuned one here: otherwise Phase 6 would compare rewards.

## 5. Which CPG to start from

There are two tuned CPG walkers: the default (closest to human gait) and the sturdy one. Both were trained on
the terrain curriculum with the same seed and settings (an earlier version of the reward), and stopped after
1.1 million steps:

| After 1.1 million steps | default (most human) | sturdy |
|---|---|---|
| difficulty reached: slopes / side slopes / uneven / obstacles | 0.17 / 0.14 / 0.15 / 0.19 | 0.23 / 0.32 / 0.32 / 0.29 |
| mean time walked (of 20 s) | 19.1 s | 19.8 s |
| reward per episode | 2134 | 2268 |

The sturdy walker was chosen. It is less human by itself (22 against 25 of 31 bands), which the reward can
correct; the default one spends its first training learning not to fall. This is one short run each.

## 6. Training

| Choice | Why |
|---|---|
| Same PPO code, network and batch settings as RL-only, minus the assist | like for like; the CPG already keeps it up |
| Discount 0.995 and credit horizon (GAE lambda) 0.98, against 0.99 and 0.95 for RL-only | the hybrid's settings act over whole strides, a joint target within a fraction of one (section 7) |
| Terrain curriculum from the start (one course in five is level); each kind of ground gets harder only as this walker succeeds on it | training on level ground first made climbing harder to learn (section 7) |
| A separate policy trained on level ground only (3 million steps) | shows what RL adds on the ground the CPG was tuned for, and what terrain training adds |
| 2 ms physics step in training, 1 ms in every test | as in Phase 3 |

## 7. What went wrong on the way

**It could not climb.** The first version (16 settings) trained for 6 million steps on terrain. It handled side
slopes, uneven ground and even kerb steps it had never met, but stopped improving on slopes at about 5 deg,
and fell on every steeper climb. The steps taken:

1. *Look at a fall.* On a 5 deg climb the walker lost speed over several strides. In the last strides a foot
   met the rising ground after only half of its swing. The CPG accepts a touchdown only after 75 % of the
   swing (that rule ignores toe scuffs on level ground), so the leg went on "swinging" with the body's whole
   weight on it: hip and knee did not support, and the walker was pushed back.
2. *Is the setting really missing, or did training miss it?* A direct search for constant offsets on a 10 deg
   climb (12 s, score = metres + seconds, 24 at best) reached 14.0 with the 16 settings. When 12 more CPG
   parameters were opened as well it reached 20.2. Putting them back one at a time showed that the touchdown
   threshold mattered most; the others that mattered can be imitated by settings the policy already had.
3. *Add it.* The threshold became the 17th setting, `landing`. The same search then reached 20.4 with the
   17 settings alone.

| | 16 settings, 5.0 M steps | 17 settings, 2.5 M steps |
|---|---|---|
| Medium slope courses completed | 5 of 10 | 10 of 10 |
| Three-quarter difficulty | 0 of 10 | 4 of 10 |

In people, load on the foot ends the swing and starts the stance reflexes whenever it comes; `landing` lets
the policy decide how readily that happens. More exploration noise (0.5 instead of 0.3) was tried at the
same time and learned more slowly, so it was not kept.

**It still climbed badly, because it never found out that leaning forward pays.** With the 17th setting, a run of
3 million steps on level ground and 6 million on terrain again fell on every 5 deg climb. Leaning is the
human answer, and the policy leaned slightly *back*. The test was to add a constant bias to one setting of an
already trained policy:

| Bias on lean (share of its range), 5 deg climb | -0.2 | 0 | +0.2 | +0.4 | +0.7 |
|---|---|---|---|---|---|
| distance in 20 s, 2.5 M step policy (m) | 6.0 | 10.5 | 16.0 | 17.0 | 18.1 |

With +0.7 the same policy also climbed 7.5 deg (1 fall in 4 walks instead of 4). So the setting works, the way there is
uphill all along, and training should have found it. What was missing was foresight: leaning forward costs speed
in the first moment and pays back over the next strides, while PPO's usual settings give credit over about
0.3 s and value about 2 s. Two remedies were compared, each for 2.5 million steps from the beginning:

| Courses completed of 10 | slope 0.5 | slope 0.75 | slope 1.0 | obstacles 1.0 | waves 1.0 | mixed 1.0 |
|---|---|---|---|---|---|---|
| before | 10 | 4 | 0 | 4 | 0 | 1 |
| **longer horizon** (0.995 / 0.98) | 10 | 9 | 3 | 8 | 3 | 7 |
| longer horizon + tempo, landing and lean smoothed over 0.4 s, with more noise | 10 | 4 | 1 | 4 | 3 | 1 |

The longer horizon alone was kept. That policy leans forward uphill without being told to. These are single runs,
on courses that are not in the final test.

**Level ground first was worse.** 2.5 million steps on the terrain curriculum from the beginning climbed better
(10.5 m on the 5 deg climb) than 3 million on level ground followed by 6 million on terrain (8.7 m). The level-ground
policy had learned habits that hurt uphill, such as asking for later landings. The plan's order (level ground,
then harder ground) is therefore kept inside the curriculum, which starts almost level.
