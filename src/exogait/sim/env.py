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
    "hybrid"  rhythm generator + policy residual. With the Phase 1 placeholder
              this behaves like "rl"; it diverges once the CPG exists.
terrain     "flat" (others arrive with later phases)
model       "stick" (7-link biped) or "human" (same skeleton, human-shaped,
            can wear the exoskeleton)
exo         None, "off" (worn, unpowered) or "pid" (PID mirroring exo).
            The exo runs its own controller; the policy plays the person.
paretic_strength  scales the person's paretic-side torque limits (stroke weakness)
rhythm_kwargs     passed to the rhythm generator, e.g. {"params": "results/phase2/cpg_params.json"}

push(force, duration) applies a horizontal push to the torso (stability tests).

Observation (25): torso height offset from standing (rootz), torso pitch, 6
joint angles, 3 root velocities, 6 joint velocities, sin/cos of gait phase, 6
reference joint targets.

Reward with controller="rl_only" (Phase 3, see _reward_walk). No reference gait: only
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

Episodes end on a fall (hip below 60 % of standing height, |pitch| > 0.8 rad,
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
from .biped import biped_xml, standing_height
from .config import (CONTROLLER_MODES, DEFAULT, EXO_PEAK_TORQUE, FALL_HEIGHT_FRACTION,
                     FALL_PITCH_RAD, TERRAINS, SimConfig)
from .human import human_exo_xml
from .reference import ReferenceGait, get_reference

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


class ExoGaitEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(self, subject: int = 2, mirror: bool = False,
                 reference: ReferenceGait | None = None, render_mode: str | None = None,
                 init_noise: float = 0.02, model: str = "stick", exo: str | None = None,
                 paretic_strength: float = 1.0, exo_kwargs: dict | None = None,
                 controller: str = "rl", terrain: str = "flat",
                 rhythm: str = "reference_playback", rhythm_kwargs: dict | None = None,
                 config: SimConfig = DEFAULT, target_speed: float = DEFAULT_TARGET_SPEED,
                 camera: str = "side", render_size: tuple[int, int] = (480, 640)):
        if controller not in CONTROLLER_MODES:
            raise ValueError(f"controller must be one of {CONTROLLER_MODES}")
        if terrain not in TERRAINS:
            raise NotImplementedError(f"terrain '{terrain}' arrives in a later phase; use {TERRAINS}")
        if model == "stick" and (exo or paretic_strength != 1.0):
            raise ValueError("The exoskeleton and weakness options need model='human'.")
        self.ref = reference or get_reference(subject, mirror=mirror)
        if self.ref.body is None:
            raise ValueError("Reference has no body model; re-export the references.")

        self.cfg = config
        self.controller_mode, self.terrain, self.model_name = controller, terrain, model
        if model == "human":
            xml = human_exo_xml(self.ref.body, exo=exo is not None,
                                paretic_strength=paretic_strength, timestep=config.timestep)
        else:
            xml = biped_xml(self.ref.body, timestep=config.timestep)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)

        self.rhythm = RHYTHMS[rhythm](self.ref, **(rhythm_kwargs or {}))
        self.uses_rhythm = controller in ("cpg", "hybrid")
        self.rl_only = controller == "rl_only"
        if self.rl_only and (exo or model != "stick"):
            raise NotImplementedError("rl_only is set up for the stick model without an exo for now")
        self.target_speed = float(target_speed)
        self._prev_action = np.zeros(N_JOINTS)
        self._air = np.zeros(2)       # time each foot (P, N) has been in the air, s
        self._stance = np.zeros(2)    # time each foot has been on the ground, s
        self._was_down = np.ones(2, dtype=bool)
        self._last_step = np.full(2, np.nan)   # last step length of each leg, m
        self.torque_mode = self.uses_rhythm and getattr(self.rhythm, "torque_control", False)
        if self.torque_mode and controller == "hybrid":
            raise NotImplementedError("hybrid control with the Matsuoka CPG arrives in Phase 4")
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
            for i in range(N_JOINTS):
                self.model.actuator_gainprm[i, :] = 0.0
                self.model.actuator_gainprm[i, 0] = 1.0
                self.model.actuator_biasprm[i, :] = 0.0
                self.model.actuator_ctrlrange[i] = self.model.actuator_forcerange[i]
        self._ctrl_lo = self.model.actuator_ctrlrange[:N_JOINTS, 0].copy()   # human actuators only
        self._ctrl_hi = self.model.actuator_ctrlrange[:N_JOINTS, 1].copy()
        self._torso_body = self.model.body("torso").id
        self._foot_body = {leg: self.model.body(f"{leg}_foot").id for leg in ("P", "N")}
        self._push = np.zeros(3)
        self._push_steps = 0
        self._sites = [self.model.site(f"{s}_{p}").id for s in ("P", "N") for p in ("heel", "toe")]
        self._floor = self.model.geom("floor").id
        self._torso_geom = self.model.geom("torso").id
        self._foot_geom = {leg: self.model.geom(f"{leg}_foot").id for leg in ("P", "N")}
        self._heel = {leg: self.model.site(f"{leg}_heel").id for leg in ("P", "N")}

        self.action_space = spaces.Box(-1.0, 1.0, (N_JOINTS,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (27 if self.rl_only else 25,), np.float32)
        self._renderer = None
        self._viewer = None
        self.phase0 = 0.0
        self.steps = 0

    # --- gait phase and state ------------------------------------------------
    @property
    def phase(self) -> float:
        """Gait phase in [0, 1), 0 = paretic initial contact. A CPG keeps its own phase."""
        if self.uses_rhythm and hasattr(self.rhythm, "phase"):
            return self.rhythm.phase
        return (self.phase0 + self.data.time / self.ref.stride_time) % 1.0

    def push(self, force: float, duration: float = 0.1) -> None:
        """Horizontal push on the torso (N, + forward) for `duration` seconds."""
        self._push = np.array([force, 0.0, 0.0])
        self._push_steps = int(round(duration / self.model.opt.timestep))

    @property
    def torso_height(self) -> float:
        """Hip height above the floor. rootz (qpos[1]) is a slide joint, so it is an
        offset from the torso's starting height h0, not an absolute height."""
        return float(self.h0 + self.data.qpos[1])

    def exo_target(self, phase: float) -> np.ndarray:
        """Paretic hip, knee, ankle targets (rad) for the exo controller."""
        return self._exo_ref.at_phase(phase)[:3]

    def exo_target_velocity(self, phase: float) -> np.ndarray:
        return self._exo_ref.velocity_at_phase(phase)[:3]

    # --- gym API ------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        # Reference state initialisation: start at a random point in the gait cycle.
        opts = options or {}
        self.phase0 = float(opts["phase0"]) if "phase0" in opts else float(self.np_random.uniform())
        self.rhythm.reset(self.phase0)
        self._push_steps = 0
        self.data.xfrc_applied[:] = 0.0
        if self.rl_only:
            # No reference: start from a stand with random joint noise and a random forward
            # speed between 0 and the target, so the policy learns to start and to keep going.
            noise = max(self.init_noise, 0.05)
            self.data.qpos[N_ROOT:] = RL_ONLY_STAND + self.np_random.normal(0, noise, N_JOINTS)
            self.data.qvel[N_ROOT:] = self.np_random.normal(0, noise, N_JOINTS)
            self.data.qvel[0] = float(self.np_random.uniform(0.0, self.target_speed))
            self._prev_action = (RL_ONLY_STAND - RL_ONLY_CENTRE) / RL_ONLY_SCALE
            self._air[:], self._stance[:], self._was_down[:] = 0.0, 0.0, True
            self._last_step[:] = np.nan
            self.data.ctrl[:N_JOINTS] = np.clip(RL_ONLY_STAND, self._ctrl_lo, self._ctrl_hi)
        elif self.uses_rhythm and hasattr(self.rhythm, "initial_pose"):
            # A CPG starts from its own state: put the body in the matching pose.
            q0, v0 = self.rhythm.initial_pose()
            self.data.qpos[N_ROOT:] = q0 + self.np_random.normal(0, self.init_noise, N_JOINTS)
            self.data.qvel[N_ROOT:] = self.np_random.normal(0, self.init_noise, N_JOINTS)
            self.data.qvel[0] = v0
            self.data.ctrl[:N_JOINTS] = 0.0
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
        self.data.qpos[1] -= lowest - 0.002
        mujoco.mj_forward(self.model, self.data)
        self.steps = 0
        return self._obs(), {}

    def joint_targets(self, action: np.ndarray, phase: float) -> np.ndarray:
        if self.controller_mode == "rl":
            return self.ref.at_phase(phase) + ACTION_SCALE * action
        if self.rl_only:
            return RL_ONLY_CENTRE + RL_ONLY_SCALE * action
        if self.torque_mode:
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
            self.data.ctrl[:N_JOINTS] = np.clip(target, self._ctrl_lo, self._ctrl_hi)
        exo_tau = np.zeros(3)
        if self.exo_controller is not None:
            # Exo torque is computed at the control rate and held between updates.
            exo_tau = np.clip(self.exo_controller(self), -self._exo_peak, self._exo_peak)
            self.data.ctrl[N_JOINTS:N_JOINTS + 3] = exo_tau / self._exo_peak
        x0 = self.data.qpos[0]

        # Step the physics at 1 kHz, integrating positive mechanical work as we go.
        h = self.model.opt.timestep
        work_human = work_exo = 0.0
        for _ in range(self.frame_skip):
            if self.torque_mode:   # the CPG's joint PID runs at the physics rate
                self.data.ctrl[:N_JOINTS] = np.clip(self.rhythm.torques(self), self._ctrl_lo, self._ctrl_hi)
            if self._push_steps > 0:
                self.data.xfrc_applied[self._torso_body, :3] = self._push
                self._push_steps -= 1
            else:
                self.data.xfrc_applied[self._torso_body, :3] = 0.0
            mujoco.mj_step(self.model, self.data)
            dq = self.data.qvel[N_ROOT:]
            work_human += float(np.clip(self.data.actuator_force[:N_JOINTS] * dq, 0, None).sum()) * h
            if self.exo_controller is not None:
                exo_force = self.data.actuator_force[N_JOINTS:N_JOINTS + 3]
                work_exo += float(np.clip(exo_force * dq[:3], 0, None).sum()) * h
        self.steps += 1

        terminated = self._fallen()
        if self.rl_only:
            reward, terms = self._reward_walk(action, work_human, terminated)
        else:
            reward, terms = self._reward(action)
        self._prev_action = action.copy()
        truncated = self.steps >= self.max_steps
        grf = {leg: self.foot_grf(leg) for leg in ("P", "N")}
        info = {**terms, "x": float(self.data.qpos[0]), "dx": float(self.data.qpos[0] - x0),
                "t": float(self.data.time), "phase": self.phase,
                "q": self.data.qpos[N_ROOT:].copy(), "dq": self.data.qvel[N_ROOT:].copy(),
                "q_target": np.asarray(target, dtype=float),
                "root": self.data.qpos[:N_ROOT].copy(), "root_vel": self.data.qvel[:N_ROOT].copy(),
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
        if self.torque_mode:
            info.update(cpg_net=self.rhythm.net.net.copy(), swing=self.rhythm.swing.copy(),
                        cpg_resets=self.rhythm.n_resets)
        if self.render_mode == "human":
            self.render()
        return self._obs(), reward, terminated, truncated, info

    # --- measurements ------------------------------------------------------------
    def foot_grf(self, leg: str) -> np.ndarray:
        """Ground reaction force on one foot, world frame (x forward, z up), in N."""
        gid = self._foot_geom[leg]
        total = np.zeros(3)
        f6 = np.zeros(6)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if {c.geom1, c.geom2} != {self._floor, gid}:
                continue
            mujoco.mj_contactForce(self.model, self.data, i, f6)
            # Contact frame rows: normal, tangent1, tangent2. The force acts on
            # geom2 along +normal, so flip it when the foot is geom1.
            world = c.frame.reshape(3, 3).T @ f6[:3]
            total += world if c.geom2 == gid else -world
        return total

    # --- internals ------------------------------------------------------------
    def _obs(self) -> np.ndarray:
        q, dq = self.data.qpos, self.data.qvel
        if self.rl_only:
            contacts = [float(self._foot_contact(leg)) for leg in ("P", "N")]
            timers = np.clip(self._stance - self._air, -1.5, 1.5)   # + on the ground, - in the air
            return np.concatenate([[q[1], q[2]], q[N_ROOT:], dq[:N_ROOT], dq[N_ROOT:],
                                   contacts, timers, self._prev_action]).astype(np.float32)
        ph = 2 * np.pi * self.phase
        return np.concatenate([
            [q[1], q[2]], q[N_ROOT:], dq[:N_ROOT], dq[N_ROOT:],
            [np.sin(ph), np.cos(ph)], self.ref.at_phase(self.phase),
        ]).astype(np.float32)

    def _reward(self, action):
        q, dq = self.data.qpos[N_ROOT:], self.data.qvel[N_ROOT:]
        q_ref = self.ref.at_phase(self.phase)
        dq_ref = self.ref.velocity_at_phase(self.phase)
        pose = np.exp(-2.0 * np.sum((q - q_ref) ** 2))
        vel = np.exp(-0.1 * np.sum((dq - dq_ref) ** 2))
        speed = np.exp(-4.0 * (self.data.qvel[0] - self.ref.speed) ** 2)
        upright = np.exp(-10.0 * self.data.qpos[2] ** 2)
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
        upright = float(np.exp(-20.0 * self.data.qpos[2] ** 2))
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
        q = self.data.qpos[N_ROOT:]
        q_ref = self.ref.at_phase(self.phase)    # logged only, to compare with the patient's gait
        return float(r), {"r_speed": speed, "r_alive": alive, "r_upright": upright, "r_effort": effort,
                          "r_smooth": smooth, "r_step": step_r, "r_long_stance": long_stance, "r_flight": flight, "r_step_asym": asym, "r_pose": 0.0, "r_vel": 0.0,
                          "joint_err_rad": q - q_ref, "q_ref": q_ref}

    def _fallen(self) -> bool:
        if (self.torso_height < FALL_HEIGHT_FRACTION * self.h0
                or abs(self.data.qpos[2]) > FALL_PITCH_RAD):
            return True
        for c in self.data.contact[: self.data.ncon]:
            if {c.geom1, c.geom2} == {self._floor, self._torso_geom}:
                return True
        return False

    def _foot_contact(self, leg: str) -> bool:
        gid = self._foot_geom[leg]
        return any({c.geom1, c.geom2} == {self._floor, gid} for c in self.data.contact[: self.data.ncon])

    # --- rendering ------------------------------------------------------------
    def render(self):
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, *self.render_size)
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
