"""The one reusable environment for every phase of the project.

A patient-scaled body walks in MuJoCo. Physics runs at 1 kHz and the
controller at 50 Hz (both set in config.py). Each control step, joint targets
are sent to the body's position servos and held for 20 physics steps.

Switches
--------
controller  where the joint targets come from:
    "rl"      reference gait at the current phase + policy residual (imitation
              learning of the patient's gait; the action is 6 residuals in [-1, 1])
    "rl_only" Phase 3: the policy alone. No reference gait, no gait clock, no CPG.
              The action (6 values in [-1, 1]) is mapped straight to joint angle
              targets around a standing pose (see RL_ONLY_* below), and the reward
              asks only for walking forward at target_speed, staying upright and
              using little energy. Observation (27): torso height offset, pitch,
              6 joint angles, 3 root velocities, 6 joint velocities, 2 foot
              contacts, 2 foot timers (time on the ground +, in the air -),
              previous action (6).
    "cpg"     a rhythm generator alone; the policy action is ignored.
              rhythm="reference_playback": replay of the recorded gait (Phase 1).
              rhythm="matsuoka": the Phase 2 Matsuoka CPG walker
              (control/cpg.py). It drives the joints with torques from its own
              joint PID at 1 kHz, so the human joint actuators switch from
              position servos to torque motors.
    "hybrid"  with rhythm="human", dims=3 (Phase 4): the CPG walks and the policy adjusts its
              parameters (16 offsets, see sim/hybrid3d.py). With rhythm="reference_playback"
              (Phase 1 placeholder): recorded gait + policy residual, like "rl".
terrain     "flat"; with dims=3 also a terrain family ("slope", "side", "rough", "obstacles", "waves",
            "steps", "mixed": a random course at terrain_level every episode) or "train_mix" (the
            Phase 3 training curriculum, starting at terrain_level). reset(options={"course": make_course(...)}) walks one
            particular course. See exogait/terrain/.
model       "stick" (7-link biped) or "human" (same skeleton, human-shaped,
            can wear the exoskeleton)
exo         None, "off" (worn, unpowered) or "pid" (PID mirroring exo).
            The exo runs its own controller; the policy plays the person.
dims        2 (default): the planar 7-link body of Phases 1-3.
            3: the same body free in space, with hip abduction, hip rotation and ankle
            inversion added per leg (12 actuators; sim/biped3d.py explains the choices).
            Works with model="stick" and controller "cpg", "rl_only" or "hybrid".
paretic_strength  scales the person's paretic-side torque limits (stroke weakness)
rhythm_kwargs     passed to the rhythm generator, e.g. {"params": "results/phase2/cpg_params.json"}

push(force, duration, lateral=0) applies a horizontal push to the torso (stability tests);
lateral is the sideways part (+ towards +y, the paretic side), 3D only.

Where things are in qpos/qvel (use these, not numbers: 2D and 3D differ):
    env.ix     {"x", "z", "pitch"} and in 3D also {"y", "yaw", "roll"}
    env.qj     index of every actuated joint, in actuator order: P hip, knee, ankle, N hip, knee,
               ankle, and in 3D P hip_abd, hip_rot, ankle_inv, N hip_abd, hip_rot, ankle_inv
    env.n_act  number of actuated joints (6 or 12)
env.ground_height(x, y) is the floor height (0 here; terrains override it), env.heading_error()
the yaw angle away from straight ahead.

Observation (25): torso height offset from standing (rootz), torso pitch, 6
joint angles, 3 root velocities, 6 joint velocities, sin/cos of gait phase, 6
reference joint targets.

With dims=3 the observation and the reward are in sim/walk3d.py ("rl_only") and sim/hybrid3d.py ("hybrid").

Reward with controller="rl_only", dims=2 (Phase 3, see _reward_walk). No reference gait: only
what walking should achieve, plus two step terms that rule out shuffling and dragging a leg.
  1.0 * forward speed     min(vx, v_target) / v_target   (no bonus for going faster)
  0.5 * alive             for every step without a fall
  0.5 * torso upright     exp(-20 * pitch^2)
  - 0.2 * effort          sum of positive joint power / (m g v_target)   (~cost of transport)
  - 0.1 * smoothness      mean (action - previous action)^2
  - 0.5 * speeding        max(0, vx - 1.5 v_target)
  + 10 * step reward      at each touchdown where the landing heel ends up in front of the
                          other heel: min(air time, 0.4 s) - 0.3 s, so steps with a real
                          swing pay and shuffles cost; a touchdown behind the other foot
                          (skipping, one leg always leading) costs 0.3
  - 5 * step symmetry     at each such touchdown: |this step length - the other leg's last
                          step length| (m). The body is symmetric, so its gait should be.
  - 0.5 * long stance     per foot that has been on the ground for more than 1 s
                          (a foot that never lifts, or standing still)
  - 1.0 * flight          both feet in the air (that is running or hopping, not walking)
The last four define walking (alternate legs, always one foot down) without saying
how to move the joints or when to step.

Reward with controller="rl" (imitation, max 1 per step):
  0.55 * pose tracking    exp(-2 * sum (q - q_ref)^2)
  0.05 * velocity track.  exp(-0.1 * sum (dq - dq_ref)^2)
  0.20 * walking speed    exp(-4 * (vx - v_ref)^2)
  0.20 * torso upright    exp(-10 * pitch^2)
  - 0.01 * |action|^2

Episodes end on a fall (hip below 60 % of standing height, |pitch| > 0.8 rad, |roll| > 0.8 rad in 3D,
or the torso touching the floor) or after 20 s.

Per-step info (used by the logger): joint angles and velocities, human and exo
torques, ground reaction force per foot (world frame, N), foot contacts, and
the positive mechanical work done in that step by the person and by the exo
(integrated at 1 kHz, J).
"""
from __future__ import annotations

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from ..control.pid import CONTROLLERS
from ..control.rhythm import RHYTHMS
from ..terrain import KINDS, make_course
from ..terrain.curriculum import Assist, Curriculum
from ..terrain.ground import FlatGround, Ground, ground_xml
from .biped import biped_xml, standing_height
from .biped3d import biped3d_xml
from .config import (CONTROLLER_MODES, DEFAULT, EXO_PEAK_TORQUE, FALL_HEIGHT_FRACTION,
                     FALL_PITCH_RAD, FALL_ROLL_RAD, TERRAINS, SimConfig)
from .human import human_exo_xml
from .hybrid3d import HybridTask3D
from .reference import ReferenceGait, get_reference
from .walk3d import CENTRE, SCALE, WalkTask3D

ACTION_SCALE = 0.5   # rad of residual at |action| = 1
# controller="rl_only": joint target = RL_ONLY_CENTRE + RL_ONLY_SCALE * action (rad), order
# P hip, knee, ankle, N hip, knee, ankle. Action 0 = a slightly crouched stand; +-1 covers
# hip -57..57 deg, knee -6..74 deg (clipped at -5), ankle -34..34 deg: all of normal gait.
RL_ONLY_CENTRE = np.array([0.0, 0.6, 0.0] * 2)
RL_ONLY_SCALE = np.array([1.0, 0.7, 0.6] * 2)
RL_ONLY_STAND = np.array([0.05, 0.15, -0.05] * 2)   # starting pose (rad)
DEFAULT_TARGET_SPEED = 1.0   # m/s, the Phase 2 CPG walked at 1.02 m/s
N_ROOT = 3           # rootx, rootz, rooty
N_JOINTS = 6         # P hip, knee, ankle, N hip, knee, ankle (same order as the reference)
G = 9.81
TRAINING_CHUNK = 2   # physics steps per Python call with training=True (must divide frame_skip)


class ExoGaitEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(self, subject: int = 2, mirror: bool = False,
                 reference: ReferenceGait | None = None, render_mode: str | None = None,
                 init_noise: float = 0.02, model: str = "stick", exo: str | None = None,
                 paretic_strength: float = 1.0, exo_kwargs: dict | None = None,
                 controller: str = "rl", terrain: str = "flat",
                 rhythm: str = "reference_playback", rhythm_kwargs: dict | None = None,
                 config: SimConfig = DEFAULT, target_speed: float = DEFAULT_TARGET_SPEED,
                 dims: int = 2, terrain_level: float = 0.5,
                 reward_weights: dict | None = None, training: bool = False, assist: float = 0.0,
                 frozen_actions: tuple = (),
                 camera: str = "side", render_size: tuple[int, int] = (480, 640)):
        if controller not in CONTROLLER_MODES:
            raise ValueError(f"controller must be one of {CONTROLLER_MODES}")
        if terrain not in TERRAINS:
            raise ValueError(f"terrain must be one of {TERRAINS}")
        if terrain != "flat" and dims != 3:
            raise ValueError("terrain needs the 3D body: dims=3")
        if model == "stick" and (exo or paretic_strength != 1.0):
            raise ValueError("The exoskeleton and weakness options need model='human'.")
        if dims not in (2, 3):
            raise ValueError("dims must be 2 or 3")
        if dims == 3 and (model != "stick" or not (controller == "rl_only"
                                                   or (controller in ("cpg", "hybrid") and rhythm == "human"))):
            raise NotImplementedError("dims=3 needs model='stick' and controller 'rl_only', or 'cpg' / 'hybrid' with "
                                      "rhythm='human' (the other rhythms have no sideways control)")
        self.ref = reference or get_reference(subject, mirror=mirror)
        if self.ref.body is None:
            raise ValueError("Reference has no body model; re-export the references.")

        self.cfg, self.dims = config, dims
        self.controller_mode, self.terrain, self.model_name = controller, terrain, model
        if dims == 3:
            asset, world = ("", "") if terrain == "flat" else ground_xml(config.friction_str)
            xml = biped3d_xml(self.ref.body, timestep=config.timestep, extra_asset=asset,
                              extra_worldbody=world, ground=terrain == "flat")
        elif model == "human":
            xml = human_exo_xml(self.ref.body, exo=exo is not None,
                                paretic_strength=paretic_strength, timestep=config.timestep)
        else:
            xml = biped_xml(self.ref.body, timestep=config.timestep)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.ground = FlatGround(self.model) if terrain == "flat" else Ground(self.model)
        self.terrain_level = terrain_level
        self.curriculum = Curriculum(start_level=terrain_level) if terrain == "train_mix" else None
        self.assist = Assist(assist if training and dims == 3 else 0.0, target_speed)   # helping hand early in training
        self.training = training              # True: leave the measurements out of info (faster)
        adr = lambda j: int(self.model.joint(j).qposadr[0])   # every joint has 1 DOF: same index in qvel
        self.ix = {"x": adr("rootx"), "z": adr("rootz"), "pitch": adr("rooty")}
        if dims == 3:
            self.ix.update(y=adr("rooty_pos"), yaw=adr("rootyaw"), roll=adr("rootroll"))
        joints = [f"{s}_{j}" for s in ("P", "N") for j in ("hip", "knee", "ankle")]
        if dims == 3:
            joints += [f"{s}_{j}" for s in ("P", "N") for j in ("hip_abd", "hip_rot", "ankle_inv")]
        self.joint_names = tuple(joints)
        self.qj = np.array([adr(j) for j in joints])
        self.qs = self.qj[:N_JOINTS]                   # the 6 sagittal joints
        self.root_ix = np.array(list(self.ix.values()))
        self.n_act = len(joints)

        self.rhythm = RHYTHMS[rhythm](self.ref, **(rhythm_kwargs or {}))
        self.uses_rhythm = controller in ("cpg", "hybrid")
        self.rl_only = controller == "rl_only"
        if self.rl_only and (exo or model != "stick"):
            raise NotImplementedError("rl_only is set up for the stick model without an exo for now")
        self.target_speed = float(target_speed)
        self._prev_action = np.zeros(self.n_act)
        self._rl_centre, self._rl_scale = (CENTRE, SCALE) if dims == 3 else (RL_ONLY_CENTRE, RL_ONLY_SCALE)
        self._air = np.zeros(2)       # time each foot (P, N) has been in the air, s
        self._stance = np.zeros(2)    # time each foot has been on the ground, s
        self._was_down = np.ones(2, dtype=bool)
        self._last_step = np.full(2, np.nan)   # last step length of each leg, m
        self.torque_mode = self.uses_rhythm and getattr(self.rhythm, "torque_control", False)
        self.modulated = self.torque_mode and controller == "hybrid"     # the policy adjusts the CPG
        if self.modulated and dims != 3:
            raise NotImplementedError("the CPG + RL hybrid needs the 3D walker: dims=3, rhythm='human'")
        self.exo = exo
        self.exo_controller = CONTROLLERS[exo](**(exo_kwargs or {})) if exo else None
        self._exo_peak = np.array([EXO_PEAK_TORQUE[j] for j in ("hip", "knee", "ankle")])
        self._exo_ref = self.ref if self.ref.mirrored else self.ref.mirror_healthy()

        self.frame_skip = config.frame_skip
        self.dt = config.control_dt
        self.max_steps = config.max_steps
        self.render_mode = render_mode
        self.camera = camera                  # "side" (close), "wide" (whole walkway), "front3q" (human model)
        self.render_size = render_size        # (height, width) for videos
        self.init_noise = init_noise
        self.h0 = standing_height(self.ref.body)
        self.mass = float(np.sum(self.model.body_mass))

        if self.torque_mode:
            # Turn the human position servos into torque motors (force = ctrl, within the
            # same torque limits), so the CPG's own joint PID sets the torque.
            for i in range(self.n_act):
                self.model.actuator_gainprm[i, :] = 0.0
                self.model.actuator_gainprm[i, 0] = 1.0
                self.model.actuator_biasprm[i, :] = 0.0
                self.model.actuator_ctrlrange[i] = self.model.actuator_forcerange[i]
        self._ctrl_lo = self.model.actuator_ctrlrange[:self.n_act, 0].copy()   # human actuators only
        self._ctrl_hi = self.model.actuator_ctrlrange[:self.n_act, 1].copy()
        self._torso_body = self.model.body("torso").id
        self._foot_body = {leg: self.model.body(f"{leg}_foot").id for leg in ("P", "N")}
        self._push = np.zeros(3)
        self._push_steps = 0
        self._sites = [self.model.site(f"{s}_{p}").id for s in ("P", "N") for p in ("heel", "toe")]
        self._find_contact_geoms()

        self.task = None
        if self.modulated:
            self.task = HybridTask3D(self, self.target_speed, reward_weights, tuple(frozen_actions))
        elif self.rl_only and dims == 3:
            self.task = WalkTask3D(self, self.target_speed, reward_weights)
        self.action_space = spaces.Box(-1.0, 1.0, (self.task.n_act if self.task else self.n_act,), np.float32)
        n_obs = self.task.n_obs if self.task else 27 if self.rl_only else 25
        self.observation_space = spaces.Box(-np.inf, np.inf, (n_obs,), np.float32)
        self._renderer = None
        self._viewer = None
        self.phase0 = 0.0
        self.steps = 0
        self.substep_hook = None      # called as hook(env) after every 1 kHz physics step (measurement)

    # --- gait phase and state ------------------------------------------------
    @property
    def phase(self) -> float:
        """Gait phase in [0, 1), 0 = paretic initial contact. A CPG keeps its own phase."""
        if self.uses_rhythm and hasattr(self.rhythm, "phase"):
            return self.rhythm.phase
        return (self.phase0 + self.data.time / self.ref.stride_time) % 1.0

    def push(self, force: float, duration: float = 0.1, lateral: float = 0.0) -> None:
        """Horizontal push on the torso (N, + forward; lateral + towards +y) for `duration` seconds."""
        self._push = np.array([force, lateral if self.dims == 3 else 0.0, 0.0])
        self._push_steps = int(round(duration / self.model.opt.timestep))

    @property
    def torso_height(self) -> float:
        """Hip height above the ground under it. rootz is a slide joint, so it is an offset
        from the torso's starting height h0, not an absolute height."""
        q = self.data.qpos
        y = q[self.ix["y"]] if self.dims == 3 else 0.0
        return float(self.h0 + q[self.ix["z"]] - self.ground_height(q[self.ix["x"]], y))

    def ground_height(self, x: float, y: float = 0.0) -> float:
        """Height of the ground (or of an obstacle's top) at (x, y)."""
        return float(self.ground.height(x, y))

    def heading_error(self) -> float:
        """Yaw away from straight ahead (rad, + left); 0 in 2D."""
        return float(self.data.qpos[self.ix["yaw"]]) if self.dims == 3 else 0.0

    def exo_target(self, phase: float) -> np.ndarray:
        """Paretic hip, knee, ankle targets (rad) for the exo controller."""
        return self._exo_ref.at_phase(phase)[:3]

    def exo_target_velocity(self, phase: float) -> np.ndarray:
        return self._exo_ref.velocity_at_phase(phase)[:3]

    # --- gym API ------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        opts = options or {}
        self._lay_ground(opts.get("course"))        # looks at how the last episode ended, so before the reset
        course_mocap = self.data.mocap_pos.copy()
        mujoco.mj_resetData(self.model, self.data)
        self.data.mocap_pos[:] = course_mocap
        # Reference state initialisation: start at a random point in the gait cycle.
        self.phase0 = float(opts["phase0"]) if "phase0" in opts else float(self.np_random.uniform())
        self.rhythm.reset(self.phase0)
        self._push_steps = 0
        self.data.xfrc_applied[:] = 0.0
        if self.task is not None and not self.modulated:
            q0, dq0, v0 = self.task.initial_state(self.np_random)
            self.data.qpos[self.qj], self.data.qvel[self.qj] = q0, dq0
            self.data.qvel[self.ix["x"]] = v0
            self.data.ctrl[:self.n_act] = np.clip(q0, self._ctrl_lo, self._ctrl_hi)
        elif self.rl_only:
            # No reference: start from a stand with random joint noise and a random forward
            # speed between 0 and the target, so the policy learns to start and to keep going.
            noise = max(self.init_noise, 0.05)
            self.data.qpos[self.qj] = RL_ONLY_STAND + self.np_random.normal(0, noise, self.n_act)
            self.data.qvel[self.qj] = self.np_random.normal(0, noise, self.n_act)
            self.data.qvel[0] = float(self.np_random.uniform(0.0, self.target_speed))
            self._prev_action = (RL_ONLY_STAND - self._rl_centre) / self._rl_scale
            self._air[:], self._stance[:], self._was_down[:] = 0.0, 0.0, True
            self._last_step[:] = np.nan
            self.data.ctrl[:self.n_act] = np.clip(RL_ONLY_STAND, self._ctrl_lo, self._ctrl_hi)
        elif self.uses_rhythm and hasattr(self.rhythm, "initial_pose"):
            # A CPG starts from its own state: put the body in the matching pose.
            q0, v0 = self.rhythm.initial_pose()
            q0 = np.concatenate([q0, np.zeros(self.n_act - len(q0))])     # 3D: legs hang straight down
            self.data.qpos[self.qj] = q0 + self.np_random.normal(0, self.init_noise, self.n_act)
            self.data.qvel[self.qj] = self.np_random.normal(0, self.init_noise, self.n_act)
            self.data.qvel[0] = v0
            if self.dims == 3:      # sideways speed of a body swaying from the pushing-off leg to the other
                self.data.qvel[self.ix["y"]] = self.rhythm.initial_sway()
            self.data.ctrl[:self.n_act] = 0.0
        else:
            q_ref = self.ref.at_phase(self.phase0)
            dq_ref = self.ref.velocity_at_phase(self.phase0)
            self.data.qpos[N_ROOT:] = q_ref + self.np_random.normal(0, self.init_noise, N_JOINTS)
            self.data.qvel[N_ROOT:] = dq_ref + self.np_random.normal(0, self.init_noise, N_JOINTS)
            self.data.qvel[0] = self.ref.speed
            self.data.ctrl[:N_JOINTS] = np.clip(q_ref, self._ctrl_lo, self._ctrl_hi)
        if self.exo_controller is not None:
            self.exo_controller.reset()
        # Drop the body so the lowest foot point just touches the floor.
        mujoco.mj_forward(self.model, self.data)
        lowest = min(self.data.site_xpos[s][2] for s in self._sites)
        self.data.qpos[self.ix["z"]] -= lowest - 0.002
        mujoco.mj_forward(self.model, self.data)
        self.steps = 0
        if self.task is not None:
            self.task.start()
        return self._obs(), {}

    def _lay_ground(self, course) -> None:
        """Lay out the episode's course: the given one, or whatever `terrain` asks for."""
        if self.steps > 0 and self.training:
            self.assist.report(self._fallen(), self._distance, self.target_speed * self.max_steps * self.dt)
        if self.terrain == "flat":
            if course is not None and not course.is_flat:
                raise ValueError('this env was built with terrain="flat"; use terrain="mixed" (any family) to '
                                 "walk other courses")
            return
        if course is None:
            if self.curriculum is not None:
                if self.steps > 0:
                    self.curriculum.report(self._fallen(), self._distance,
                                           self.target_speed * self.max_steps * self.dt)
                course = self.curriculum.next_course(self.np_random)
            else:
                course = make_course(self.terrain, self.terrain_level, int(self.np_random.integers(1_000_000)))
        self.ground.set(course, self.data)

    def joint_targets(self, action: np.ndarray, phase: float) -> np.ndarray:
        if self.controller_mode == "rl":
            return self.ref.at_phase(phase) + ACTION_SCALE * action
        if self.rl_only:
            return self._rl_centre + self._rl_scale * action
        if self.torque_mode:
            if self.modulated:
                self.task.apply(action)
            return self.rhythm.command(self)
        base = self.rhythm.targets(phase, self.dt)
        if self.controller_mode == "cpg":
            return base
        return base + ACTION_SCALE * action   # hybrid

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=float), -1, 1)
        phase_next = (self.phase0 + (self.data.time + self.dt) / self.ref.stride_time) % 1.0
        target = self.joint_targets(action, phase_next)
        if not self.torque_mode:
            self.data.ctrl[:self.n_act] = np.clip(target, self._ctrl_lo, self._ctrl_hi)
        exo_tau = np.zeros(3)
        if self.exo_controller is not None:
            # Exo torque is computed at the control rate and held between updates.
            exo_tau = np.clip(self.exo_controller(self), -self._exo_peak, self._exo_peak)
            self.data.ctrl[N_JOINTS:N_JOINTS + 3] = exo_tau / self._exo_peak
        x0 = self.data.qpos[0]

        # Step the physics at 1 kHz, integrating positive mechanical work as we go.
        h = self.model.opt.timestep
        work_human = work_exo = 0.0
        push_ends = True            # clear the push force once it is over
        chunk = TRAINING_CHUNK if self.training and self._push_steps == 0 and not self.torque_mode else 1
        if chunk > 1:               # training: fewer Python calls, work sampled every few steps
            self.data.xfrc_applied[self._torso_body] = 0.0
            for _ in range(self.frame_skip // chunk):
                if self.assist.level > 0:
                    self.data.xfrc_applied[self._torso_body] = self.assist.wrench(self.data.qpos, self.data.qvel, self.ix)
                mujoco.mj_step(self.model, self.data, chunk)
                power = self.data.actuator_force[:self.n_act] * self.data.qvel[self.qj]
                work_human += float(power[power > 0].sum()) * h * chunk
                if self.task is not None:     # landing spikes last a few ms: a 50 Hz sample misses them
                    self.task.peak_load = np.maximum(self.task.peak_load, self.task.foot_loads())
        for _ in range(self.frame_skip if chunk == 1 else 0):
            if self.torque_mode:   # the CPG's joint PID runs at the physics rate
                self.data.ctrl[:self.n_act] = np.minimum(np.maximum(self.rhythm.torques(self), self._ctrl_lo), self._ctrl_hi)
                if self.modulated:        # landing spikes: the CPG already senses the load at this rate
                    self.task.peak_load = np.maximum(self.task.peak_load, self.rhythm.load)
            if self._push_steps > 0:
                self.data.xfrc_applied[self._torso_body, :3] = self._push
                self._push_steps -= 1
                if self._push_steps == 0:
                    push_ends = True
            elif push_ends:
                self.data.xfrc_applied[self._torso_body, :3] = 0.0
                push_ends = False
            mujoco.mj_step(self.model, self.data)
            if self.substep_hook is not None:
                self.substep_hook(self)
            dq = self.data.qvel[self.qj]
            power = self.data.actuator_force[:self.n_act] * dq
            work_human += float(power[power > 0].sum()) * h
            if self.exo_controller is not None:
                exo_force = self.data.actuator_force[N_JOINTS:N_JOINTS + 3]
                work_exo += float(np.clip(exo_force * dq[:3], 0, None).sum()) * h
        self.steps += 1

        terminated = self._fallen()
        if self.task is not None:
            reward, terms = self.task.reward(action, work_human, terminated)
        elif self.rl_only:
            reward, terms = self._reward_walk(action, work_human, terminated)
        else:
            reward, terms = self._reward(action)
        self._prev_action = action.copy()
        truncated = self.steps >= self.max_steps
        self._distance = float(self.data.qpos[self.ix["x"]])
        if self.training:
            # Standing still or marching on the spot is not worth simulating: end it early.
            behind = self._distance < 0.5 * self.target_speed * self.data.time - 1.5
            terminated = terminated or behind
            course = getattr(self.ground, "course", None)
            info = {"x": self._distance, "course": course.kind if course else "flat",
                    "level": course.difficulty if course else 0.0,
                    "assist": self.assist.level}
            return self._obs(), reward, terminated, truncated, info
        grf = {leg: self.foot_grf(leg) for leg in ("P", "N")}
        info = {**terms, "x": float(self.data.qpos[0]), "dx": float(self.data.qpos[0] - x0),
                "t": float(self.data.time), "phase": self.phase,
                "q": self.data.qpos[self.qs], "dq": self.data.qvel[self.qs],
                "q_target": np.asarray(target, dtype=float)[:N_JOINTS],
                "root": self.data.qpos[self.root_ix[:N_ROOT]], "root_vel": self.data.qvel[self.root_ix[:N_ROOT]],
                "torso_height": self.torso_height,
                "P_contact": bool(grf["P"][2] > 1e-6), "N_contact": bool(grf["N"][2] > 1e-6),
                "grf_P": grf["P"], "grf_N": grf["N"],
                "heel_x_P": float(self.data.site_xpos[self._heel["P"]][0]),
                "heel_x_N": float(self.data.site_xpos[self._heel["N"]][0]),
                "human_torque": self.data.actuator_force[:N_JOINTS].copy(),
                "exo_torque": exo_tau,
                "exo_power": exo_tau * self.data.qvel[N_ROOT:N_ROOT + 3],
                "work_human_J": work_human, "work_exo_J": work_exo,
                "fell": bool(terminated), "mass_kg": self.mass}
        if self.dims == 3:
            n = N_JOINTS
            info.update(y=float(self.data.qpos[self.ix["y"]]), roll=float(self.data.qpos[self.ix["roll"]]),
                        yaw=float(self.data.qpos[self.ix["yaw"]]), vy=float(self.data.qvel[self.ix["y"]]),
                        q_lat=self.data.qpos[self.qj[n:]], dq_lat=self.data.qvel[self.qj[n:]],
                        q_lat_target=np.asarray(target, dtype=float)[n:],
                        lat_torque=self.data.actuator_force[n:self.n_act].copy(),
                        foot_y_P=float(self.data.site_xpos[self._heel["P"]][1]),
                        foot_y_N=float(self.data.site_xpos[self._heel["N"]][1]))
        if self.torque_mode:
            info.update(cpg_net=self.rhythm.net.net.copy(), swing=self.rhythm.swing.copy(),
                        cpg_resets=self.rhythm.n_resets)
        if self.render_mode == "human":
            self.render()
        return self._obs(), reward, terminated, truncated, info

    # --- measurements ------------------------------------------------------------
    def _find_contact_geoms(self) -> None:
        """Which geoms are ground (floor, height field, obstacles) and which belong to each foot."""
        m = self.model
        self._geom_kind = np.full(m.ngeom, -1)             # 0 = P foot, 1 = N foot, 2 = ground, 3 = torso
        self._geom_kind[self.ground.is_ground] = 2
        for i, leg in enumerate(("P", "N")):
            self._geom_kind[m.geom_bodyid == self._foot_body[leg]] = i
        self._geom_kind[self.model.geom("torso").id] = 3
        self._heel = {leg: m.site(f"{leg}_heel").id for leg in ("P", "N")}

    def _ground_contacts(self, kind: int) -> list[tuple[int, bool]]:
        """Contacts between the ground and one part (0 P foot, 1 N foot, 3 torso):
        (contact number, True if the part is geom2)."""
        out = []
        n = self.data.ncon
        if n:
            for i, (a, b) in enumerate(self._geom_kind[self.data.contact.geom[:n]].tolist()):
                if a == 2 and b == kind:
                    out.append((i, True))
                elif b == 2 and a == kind:
                    out.append((i, False))
        return out

    def foot_grf(self, leg: str) -> np.ndarray:
        """Ground reaction force on one foot, world frame (x forward, y left, z up), in N."""
        total = np.zeros(3)
        f6 = np.zeros(6)
        for i, part_is_geom2 in self._ground_contacts(0 if leg == "P" else 1):
            mujoco.mj_contactForce(self.model, self.data, i, f6)
            # Contact frame rows: normal, tangent1, tangent2. The force acts on
            # geom2 along +normal, so flip it when the foot is geom1.
            world = self.data.contact.frame[i].reshape(3, 3).T @ f6[:3]
            total += world if part_is_geom2 else -world
        return total

    # --- internals ------------------------------------------------------------
    def _obs(self) -> np.ndarray:
        if self.task is not None:
            return self.task.obs()
        q, dq = self.data.qpos, self.data.qvel
        if self.rl_only:
            contacts = [float(self._foot_contact(leg)) for leg in ("P", "N")]
            timers = np.clip(self._stance - self._air, -1.5, 1.5)   # + on the ground, - in the air
            return np.concatenate([[q[1], q[2]], q[N_ROOT:], dq[:N_ROOT], dq[N_ROOT:],
                                   contacts, timers, self._prev_action]).astype(np.float32)
        ph = 2 * np.pi * self.phase
        return np.concatenate([
            q[self.root_ix[1:3]], q[self.qs], dq[self.root_ix[:3]], dq[self.qs],
            [np.sin(ph), np.cos(ph)], self.ref.at_phase(self.phase),
        ]).astype(np.float32)

    def _reward(self, action):
        q, dq = self.data.qpos[self.qs], self.data.qvel[self.qs]
        q_ref = self.ref.at_phase(self.phase)
        dq_ref = self.ref.velocity_at_phase(self.phase)
        pose = np.exp(-2.0 * np.sum((q - q_ref) ** 2))
        vel = np.exp(-0.1 * np.sum((dq - dq_ref) ** 2))
        speed = np.exp(-4.0 * (self.data.qvel[0] - self.ref.speed) ** 2)
        upright = np.exp(-10.0 * self.data.qpos[self.ix["pitch"]] ** 2)
        effort = 0.01 * float(np.sum(action ** 2))
        r = 0.55 * pose + 0.05 * vel + 0.20 * speed + 0.20 * upright - effort
        return float(r), {"r_pose": pose, "r_vel": vel, "r_speed": speed, "r_upright": upright,
                          "joint_err_rad": q - q_ref, "q_ref": q_ref}

    def _reward_walk(self, action, work_J, fell):
        """Phase 3 reward: walk forward at target_speed, stay up and upright, save energy.
        No reference gait and no gait timing: the policy has to find its own gait."""
        vx, v_t = float(self.data.qvel[0]), self.target_speed
        speed = min(vx, v_t) / v_t
        alive = 0.0 if fell else 1.0
        upright = float(np.exp(-20.0 * self.data.qpos[self.ix["pitch"]] ** 2))
        # Foot timing: reward steps with a real swing at touchdown, punish feet that never lift.
        down = np.array([self._foot_contact(leg) for leg in ("P", "N")])
        touchdown = down & ~self._was_down
        heel = np.array([self.data.site_xpos[self._heel[leg]][0] for leg in ("P", "N")])
        ahead = heel > heel[::-1]                    # this heel in front of the other heel
        step_r = float(np.sum(touchdown * np.where(ahead, np.minimum(self._air, 0.4) - 0.3, -0.3)))
        step_len = heel - heel[::-1]
        asym = 0.0
        for i in np.flatnonzero(touchdown & ahead):
            if np.isfinite(self._last_step[1 - i]):
                asym += abs(step_len[i] - self._last_step[1 - i])
            self._last_step[i] = step_len[i]
        flight = float(not down.any())
        self._air = np.where(down, 0.0, self._air + self.dt)
        self._stance = np.where(down, self._stance + self.dt, 0.0)
        self._was_down = down
        long_stance = float(np.sum(self._stance > 1.0))
        power = work_J / self.dt                                  # positive mechanical power, W
        effort = power / (self.mass * G * v_t)                    # instantaneous cost of transport
        smooth = float(np.mean((action - self._prev_action) ** 2))
        speeding = max(0.0, vx - 1.5 * v_t)
        r = (1.0 * speed + 0.5 * alive + 0.5 * upright - 0.2 * effort - 0.1 * smooth - 0.5 * speeding
             + 10.0 * step_r - 5.0 * asym - 0.5 * long_stance - 1.0 * flight)
        q = self.data.qpos[self.qs]
        q_ref = self.ref.at_phase(self.phase)    # logged only, to compare with the patient's gait
        return float(r), {"r_speed": speed, "r_alive": alive, "r_upright": upright, "r_effort": effort,
                          "r_smooth": smooth, "r_step": step_r, "r_long_stance": long_stance, "r_flight": flight, "r_step_asym": asym, "r_pose": 0.0, "r_vel": 0.0,
                          "joint_err_rad": q - q_ref, "q_ref": q_ref}

    def _fallen(self) -> bool:
        q = self.data.qpos
        if (self.torso_height < FALL_HEIGHT_FRACTION * self.h0
                or abs(q[self.ix["pitch"]]) > FALL_PITCH_RAD
                or (self.dims == 3 and abs(q[self.ix["roll"]]) > FALL_ROLL_RAD)):
            return True
        return bool(self._ground_contacts(3))

    def foot_load(self, leg: str) -> float:
        """Load on one foot in body weights (sum of contact normal forces; from the sole's touch
        sensor in 3D). Much cheaper than foot_grf, so controllers can read it at 1 kHz."""
        d, load = self.data, 0.0
        if self.dims == 3:
            return float(d.sensordata[0 if leg == "P" else 1]) / (self.mass * G)
        for i, _ in self._ground_contacts(0 if leg == "P" else 1):
            adr = d.contact.efc_address[i]
            if adr >= 0:                       # pyramidal cone: the edge forces add up to the normal force
                load += d.efc_force[adr:adr + 4].sum()
        return float(load) / (self.mass * G)

    def _foot_contact(self, leg: str) -> bool:
        return bool(self._ground_contacts(0 if leg == "P" else 1))

    # --- rendering ------------------------------------------------------------
    def render(self):
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, *self.render_size)
            self.ground.upload(renderer=self._renderer)
            self._renderer.update_scene(self.data, camera=self.camera)
            return self._renderer.render()
        if self.render_mode == "human":
            if self._viewer is None:
                from mujoco import viewer as mj_viewer
                self._viewer = mj_viewer.launch_passive(self.model, self.data)
                # Follow the body from the side; wide = far enough to see several strides.
                cam = self._viewer.cam
                cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                cam.trackbodyid = self.model.body("torso").id
                cam.distance = 7.0 if self.camera == "wide" else 3.0
                cam.azimuth, cam.elevation = 90.0, -8.0
            self.ground.upload(viewer=self._viewer)
            self._viewer.sync()

    def close(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


# Earlier scripts and saved runs use this name.
BipedImitationEnv = ExoGaitEnv


def register() -> None:
    gym.register(id="exogait/ExoGait-v0", entry_point="exogait.sim.env:ExoGaitEnv")
