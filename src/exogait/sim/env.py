"""The one reusable environment for every phase of the project.

A patient-scaled body walks in MuJoCo. Physics runs at 1 kHz and the
controller at 50 Hz (both set in config.py). Each control step, joint targets
are sent to the body's position servos and held for 20 physics steps.

Switches
--------
controller  where the joint targets come from:
    "rl"      reference gait at the current phase + policy residual (the setup
              used so far; the policy action is 6 residuals in [-1, 1])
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

Reward (max 1 per step):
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
                 config: SimConfig = DEFAULT,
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
        self.observation_space = spaces.Box(-np.inf, np.inf, (25,), np.float32)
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
        if self.uses_rhythm and hasattr(self.rhythm, "initial_pose"):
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

        reward, terms = self._reward(action)
        terminated = self._fallen()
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
