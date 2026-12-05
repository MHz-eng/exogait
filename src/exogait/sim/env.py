"""Gymnasium environment: a patient-scaled biped learns to walk by imitating
that patient's recorded gait (DeepMimic-style imitation reward).

Action: 6 residuals in [-1, 1]. Each joint target = reference angle at the
current gait phase + residual * ACTION_SCALE, sent to the PD servos. Starting
from the reference makes learning much faster than raw torques.

Observation (25): torso height offset from standing (rootz), torso pitch, 6 joint angles,
3 root velocities, 6 joint velocities, sin/cos of gait phase, 6 reference
joint targets.

Reward (max 1 per step):
  0.55 * pose tracking    exp(-2 * sum (q - q_ref)^2)
  0.05 * velocity track.  exp(-0.1 * sum (dq - dq_ref)^2)
  0.20 * walking speed    exp(-4 * (vx - v_ref)^2)
  0.20 * torso upright    exp(-10 * pitch^2)
  - 0.01 * |action|^2

Episodes end when the torso drops below 60 % of standing hip height, pitches
more than ~45 deg, or after max_steps.

Model options:
  model="stick"  the 7-link biped (biped.py)
  model="human"  same skeleton, human-shaped, can wear an exoskeleton (human.py)
  exo=None       no exoskeleton
  exo="off"      exo worn but unpowered (adds its mass only)
  exo="pid"      exo driven by the PID mirroring controller (control/pid.py)
  paretic_strength  scales the human's paretic-side torque limits (stroke weakness)

The exo is not controlled by the policy. The policy is the *person*; the exo
runs its own controller, and the person learns to walk with it, which is how
human-exo co-adaptation is usually simulated.
"""
from __future__ import annotations

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from ..control.pid import CONTROLLERS
from .biped import biped_xml, standing_height
from .human import EXO_PEAK_TORQUE, human_exo_xml
from .reference import ReferenceGait, get_reference

ACTION_SCALE = 0.5   # rad of residual at |action| = 1
N_ROOT = 3           # rootx, rootz, rooty
N_JOINTS = 6         # P hip, knee, ankle, N hip, knee, ankle (same order as the reference)


class BipedImitationEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(self, subject: int = 2, mirror: bool = False,
                 reference: ReferenceGait | None = None, frame_skip: int = 10,
                 max_steps: int = 1000, render_mode: str | None = None,
                 init_noise: float = 0.02, model: str = "stick", exo: str | None = None,
                 paretic_strength: float = 1.0, exo_kwargs: dict | None = None):
        self.ref = reference or get_reference(subject, mirror=mirror)
        if self.ref.body is None:
            raise ValueError("Reference has no body model; re-export the references.")
        if model == "stick" and (exo or paretic_strength != 1.0):
            raise ValueError("The exoskeleton and weakness options need model='human'.")
        if model == "human":
            xml = human_exo_xml(self.ref.body, exo=exo is not None, paretic_strength=paretic_strength)
        else:
            xml = biped_xml(self.ref.body)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.exo = exo
        self.exo_controller = CONTROLLERS[exo](**(exo_kwargs or {})) if exo else None
        self._exo_peak = np.array([EXO_PEAK_TORQUE[j] for j in ("hip", "knee", "ankle")])
        # The exo's target: the non-paretic leg mirrored onto the paretic side.
        self._exo_ref = self.ref if self.ref.mirrored else self.ref.mirror_healthy()
        self.data = mujoco.MjData(self.model)
        self.frame_skip = frame_skip
        self.dt = self.model.opt.timestep * frame_skip
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.init_noise = init_noise
        self.h0 = standing_height(self.ref.body)

        self._ctrl_lo = self.model.actuator_ctrlrange[:N_JOINTS, 0].copy()   # human servos only
        self._ctrl_hi = self.model.actuator_ctrlrange[:N_JOINTS, 1].copy()
        self._sites = [self.model.site(f"{s}_{p}").id for s in ("P", "N") for p in ("heel", "toe")]
        self._floor = self.model.geom("floor").id
        self._torso_geom = self.model.geom("torso").id

        self.action_space = spaces.Box(-1.0, 1.0, (N_JOINTS,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (25,), np.float32)
        self._renderer = None
        self._viewer = None
        self.phase0 = 0.0
        self.steps = 0

    # --- gait phase -------------------------------------------------------
    @property
    def phase(self) -> float:
        return (self.phase0 + self.data.time / self.ref.stride_time) % 1.0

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
        q_ref = self.ref.at_phase(self.phase0)
        dq_ref = self.ref.velocity_at_phase(self.phase0)
        noise = self.init_noise
        self.data.qpos[N_ROOT:] = q_ref + self.np_random.normal(0, noise, N_JOINTS)
        self.data.qvel[N_ROOT:] = dq_ref + self.np_random.normal(0, noise, N_JOINTS)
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

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=float), -1, 1)
        t_next = self.data.time + self.dt
        phase_next = (self.phase0 + t_next / self.ref.stride_time) % 1.0
        target = self.ref.at_phase(phase_next) + ACTION_SCALE * action
        self.data.ctrl[:N_JOINTS] = np.clip(target, self._ctrl_lo, self._ctrl_hi)
        exo_tau = np.zeros(3)
        if self.exo_controller is not None:
            # Exo torque is updated at the policy rate (50 Hz) and held between steps.
            exo_tau = np.clip(self.exo_controller(self), -self._exo_peak, self._exo_peak)
            self.data.ctrl[N_JOINTS:N_JOINTS + 3] = exo_tau / self._exo_peak
        x0 = self.data.qpos[0]
        mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)
        self.steps += 1

        reward, terms = self._reward(action)
        terminated = self._fallen()
        truncated = self.steps >= self.max_steps
        info = {**terms, "x": float(self.data.qpos[0]), "dx": float(self.data.qpos[0] - x0),
                "phase": self.phase, "P_contact": self._foot_contact("P"),
                "N_contact": self._foot_contact("N"),
                "exo_torque": exo_tau,
                "exo_power": exo_tau * self.data.qvel[N_ROOT:N_ROOT + 3],
                "human_torque": self.data.actuator_force[:N_JOINTS].copy()}
        if self.render_mode == "human":
            self.render()
        return self._obs(), reward, terminated, truncated, info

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
                          "joint_err_rad": q - q_ref}

    def _fallen(self) -> bool:
        if self.torso_height < 0.6 * self.h0 or abs(self.data.qpos[2]) > 0.8:
            return True
        for c in self.data.contact[: self.data.ncon]:
            if {c.geom1, c.geom2} == {self._floor, self._torso_geom}:
                return True
        return False

    def _foot_contact(self, leg: str) -> bool:
        gid = self.model.geom(f"{leg}_foot").id
        return any({c.geom1, c.geom2} == {self._floor, gid} for c in self.data.contact[: self.data.ncon])

    # --- rendering ------------------------------------------------------------
    def render(self):
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, 480, 640)
            self._renderer.update_scene(self.data, camera="side")
            return self._renderer.render()
        if self.render_mode == "human":
            if self._viewer is None:
                from mujoco import viewer as mj_viewer
                self._viewer = mj_viewer.launch_passive(self.model, self.data)
            self._viewer.sync()

    def close(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


def register() -> None:
    gym.register(id="exogait/BipedImitation-v0", entry_point="exogait.sim.env:BipedImitationEnv")
