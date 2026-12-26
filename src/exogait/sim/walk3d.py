"""The walking task for a learned controller on the 3D body: what it observes and what it is rewarded for.

Used by ExoGaitEnv with controller="rl_only", dims=3. Like the 2D task it has no recorded gait, no gait
clock and no CPG. New in 3D: sideways balance and heading, terrain, and reward terms that pull the gait
towards the human bands in exogait.biomech.norms.

Observation
-----------
The first N_ACTOR values are proprioception, all a walking robot can sense itself. The policy sees only these:
  pelvis height above the lower foot, roll, pitch, yaw, sideways offset from the path, 12 joint angles,
  root velocities (x, y, z, roll, pitch, yaw), 12 joint velocities, load on each foot (body weights),
  time each foot has been on (+) or off (-) the ground, previous action (12).
The rest is for the critic (the training-time value estimate) only: N_SCAN ground heights around the body and
the training assist level. The policy walks blind, as terrain perception is Phase 7.

Symmetry: MIRROR_OBS and MIRROR_ACT swap left and right. Joint signs are already mirrored in the model
(+ is abduction, internal rotation, inversion on both legs), so only y, yaw and roll change sign.
"""
from __future__ import annotations

import mujoco
import numpy as np

from ..biomech.norms import HUMAN_WALKING, HUMAN_WALKING_EXTRA, HUMAN_WALKING_LATERAL

G = 9.81
N_ACT = 12       # P hip, knee, ankle; N hip, knee, ankle; P abd, rot, inv; N abd, rot, inv
SCAN_X = np.array([-0.2, 0.0, 0.15, 0.3, 0.45, 0.6, 0.8, 1.0])   # m ahead of the pelvis
SCAN_Y = 0.10                                                    # m to each side
_SCAN_DX, _SCAN_DY = np.tile(SCAN_X, 2), np.repeat([SCAN_Y, -SCAN_Y], len(SCAN_X))
N_ACTOR = 51
N_SCAN = 2 * len(SCAN_X)
N_OBS = N_ACTOR + N_SCAN + 1

# Joint target = CENTRE + SCALE * action (rad).
CENTRE = np.array([0.15, 0.35, 0.0] * 2 + [0.0, 0.0, 0.0] * 2)
SCALE = np.array([0.7, 0.7, 0.5] * 2 + [0.3, 0.2, 0.25] * 2)
STAND = np.array([0.05, 0.12, 0.05] * 2 + [0.0, 0.0, 0.0] * 2)

_SWAP = np.array([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8])


def _mirror_obs() -> tuple[np.ndarray, np.ndarray]:
    idx, sign = np.arange(N_OBS), np.ones(N_OBS)
    sign[[1, 3, 4]] = -1                    # roll, yaw, sideways offset
    idx[5:17] = 5 + _SWAP
    sign[[18, 20, 22]] = -1                 # vy, roll rate, yaw rate
    idx[23:35] = 23 + _SWAP
    idx[35:37], idx[37:39] = [36, 35], [38, 37]
    idx[39:51] = 39 + _SWAP
    n = len(SCAN_X)
    idx[N_ACTOR:N_ACTOR + n], idx[N_ACTOR + n:N_ACTOR + 2 * n] = np.arange(N_ACTOR + n, N_ACTOR + 2 * n), np.arange(N_ACTOR, N_ACTOR + n)
    return idx, sign


MIRROR_OBS = _mirror_obs()                  # mirrored obs = obs[idx] * sign
MIRROR_ACT = (_SWAP, np.ones(N_ACT))

# Reward weights. Group A is the task, B the definition of walking, C human gait (rule book).
WEIGHTS = {
    # A. task
    "speed": 1.0,        # exp(-((vx - v_target) / 0.3)^2) + 0.5 min(vx, v_target) / v_target
    "heading": 0.3,      # the next three count in full only at the target speed (see `moving`): exp(-(yaw / 0.25)^2 - (y / 0.5)^2)
    "upright": 0.4,      # exp(-10 (roll^2 + pitch^2))
    "alive": 0.4,
    "effort": -0.4,      # positive joint power / (m g v_target)
    "torque": -0.1,      # mean (torque / limit)^2
    "smooth": -0.15,     # mean (action change)^2
    # B. walking: alternate feet, always one down
    "flight": -1.0,
    "long_stance": -0.5,
    "bad_step": -2.0,    # touchdown behind the other foot or after < 0.15 s in the air
    # C. human gait
    "swing_time": 6.0,   # at touchdown: 1 inside the human swing time, falling by 1 for every 0.15 s outside
    "long_double": -1.0, # both feet down for longer than 0.15 s at a time
    "asym": -4.0,        # |this step length - the last one of the other leg| (m)
    "knee_land": -8.0,   # at touchdown: knee flexion beyond the human band (rad)
    "knee_swing": -8.0,  # at touchdown: peak swing knee flexion outside the human band (rad)
    "knee_yield": -12.0,  # 0.2 s after touchdown: knee yield under load outside 8-18 deg (rad)
    "push_off": -10.0,   # as a foot leaves the ground: ankle outside 12-25 deg of plantarflexion (rad)
    "toes_up": -3.0,     # ankle of a foot in the air pulled up beyond 9 deg (rad)
    "hip_back": -3.0,    # thigh further back than 25 deg (rad)
    "width": -30.0,      # at touchdown: step width outside the human band, 3-11 cm (m)
    "land_speed": -4.0,  # at touchdown: foot coming down faster than 0.5 m/s (m/s)
    "impact": -2.0,      # foot load above the human peak (body weights), highest value in the control step
    "crouch": -1.0,      # stance knee flexed beyond the loading-response band (rad)
    "bounce": -0.5,      # |vertical pelvis speed| above 0.25 m/s (m/s)
    "slip": -0.2,        # sideways or forward speed of a loaded foot (m/s)
    "off_plane": -0.5,   # mean square of abduction, rotation and inversion angles (rad^2)
}
_RAD = np.pi / 180
KNEE_LAND_MAX = HUMAN_WALKING["knee_at_contact_deg"].hi * _RAD
KNEE_LOADING_MAX = HUMAN_WALKING["knee_lr_peak_deg"].hi * _RAD
KNEE_SWING = (HUMAN_WALKING["knee_swing_peak_deg"].lo * _RAD, HUMAN_WALKING["knee_swing_peak_deg"].hi * _RAD)
GRF_MAX = HUMAN_WALKING["grf_peak_bw"].hi
LAND_SPEED_MAX = HUMAN_WALKING["heel_strike_speed_ms"].hi
# 100-125 steps/min is a 0.96-1.2 s stride; swing is ~40 % of it.
SWING_TIME = (0.38, 0.48)
DOUBLE_SUPPORT_MAX = 0.15        # s; about 12 % of a stride at each step
KNEE_YIELD = (8 * _RAD, 18 * _RAD)   # loading response: ~5 deg at contact to 15-20 deg
YIELD_WINDOW = 0.2               # s after touchdown
PUSH_OFF = (-25 * _RAD, -12 * _RAD)
TOES_UP_MAX = HUMAN_WALKING_EXTRA["ankle_swing_peak_deg"].hi * _RAD
THIGH_BACK_MAX = -HUMAN_WALKING["thigh_ext_peak_deg"].lo * _RAD
STEP_WIDTH = (HUMAN_WALKING_LATERAL["step_width_cm"].lo / 100, HUMAN_WALKING_LATERAL["step_width_cm"].hi / 100)


def outside(v: float, lo: float, hi: float) -> float:
    """Distance to the band [lo, hi], 0 inside it."""
    return max(lo - v, v - hi, 0.0)


class WalkTask3D:
    n_obs, n_act = N_OBS, N_ACT

    def __init__(self, env, target_speed: float = 1.0, weights: dict | None = None):
        self.env, self.v_t = env, float(target_speed)
        unknown = set(weights or {}) - set(WEIGHTS)
        if unknown:
            raise ValueError(f"unknown reward terms {sorted(unknown)}")
        self.w = {**WEIGHTS, **(weights or {})}
        m = env.model
        self._root = [env.ix[k] for k in ("x", "y", "z", "roll", "pitch", "yaw")]
        self._foot_of_geom = np.full(m.ngeom, -1)
        for i, leg in enumerate("PN"):
            self._foot_of_geom[m.geom_bodyid == m.body(f"{leg}_foot").id] = i
        self._heel = [m.site(f"{leg}_heel").id for leg in "PN"]
        self._toe = [m.site(f"{leg}_toe").id for leg in "PN"]
        self._tau_max = m.actuator_forcerange[:N_ACT, 1].copy()
        self._f6 = np.zeros(6)
        self.mg = env.mass * G
        self.start()

    # --- episode ----------------------------------------------------------------------------
    def start(self) -> None:
        """Call at reset, once the pose is set."""
        self.prev_action = (STAND - CENTRE) / SCALE
        self.air, self.stance = np.zeros(2), np.zeros(2)
        self.down = np.ones(2, dtype=bool)
        self.last_step = np.full(2, np.nan)
        self.peak_knee = np.zeros(2)
        self.double = 0.0                                    # time both feet have been down, s
        self.land_knee, self.load_knee = np.full(2, np.nan), np.zeros(2)
        self.load = self.foot_loads()
        self.foot_pos = self._feet()
        self.peak_load = self.load.copy()

    def initial_state(self, rng) -> tuple[np.ndarray, np.ndarray, float]:
        """Standing pose with noise, joint velocities, and forward speed."""
        return (STAND + rng.normal(0, 0.05, N_ACT) * np.array([1.0] * 6 + [0.5] * 6),
                rng.normal(0, 0.05, N_ACT), float(rng.uniform(0.0, self.v_t)))

    @staticmethod
    def targets(action) -> np.ndarray:
        return CENTRE + SCALE * action

    # --- sensing ----------------------------------------------------------------------------
    def foot_loads(self) -> np.ndarray:
        """Ground force on each foot along its contact normals (body weights)."""
        e, load = self.env, np.zeros(2)
        con = e.data.contact
        g1, g2 = con.geom1, con.geom2
        for i in range(e.data.ncon):
            a, b = g1[i], g2[i]
            foot = self._foot_of_geom[b] if e.ground.is_ground[a] else (
                self._foot_of_geom[a] if e.ground.is_ground[b] else -1)
            if foot >= 0:
                mujoco.mj_contactForce(e.model, e.data, i, self._f6)
                load[foot] += self._f6[0]
        return load / self.mg

    def _feet(self) -> np.ndarray:
        """Midpoint of each sole (2 x 3)."""
        s = self.env.data.site_xpos
        return np.array([0.5 * (s[h] + s[t]) for h, t in zip(self._heel, self._toe)])

    def obs(self) -> np.ndarray:
        e, d = self.env, self.env.data
        x, y, z, roll, pitch, yaw = d.qpos[self._root]
        vx, vy, vz, wr, wp, wy = d.qvel[self._root]
        sole = min(d.site_xpos[s][2] for s in (*self._heel, *self._toe))
        pelvis_z = e.h0 + z
        scan = e.ground.height(x + _SCAN_DX, y + _SCAN_DY) - sole
        return np.concatenate([
            [pelvis_z - sole - e.h0, roll, pitch, yaw, np.clip(y, -1, 1)], d.qpos[e.qj],
            [vx, vy, vz, wr, wp, wy], 0.1 * d.qvel[e.qj], np.minimum(self.load, 3.0),
            np.clip(self.stance - self.air, -1.5, 1.5), self.prev_action, scan, [e.assist.level]]).astype(np.float32)

    # --- reward -----------------------------------------------------------------------------
    def reward(self, action, work_J: float, fell: bool) -> tuple[float, dict]:
        """Call once per control step, after the physics."""
        e, d, dt = self.env, self.env.data, self.env.dt
        x, y, z, roll, pitch, yaw = d.qpos[self._root]
        vx, vy, vz, *_ = d.qvel[self._root]
        q = d.qpos[e.qj]
        self.load = self.foot_loads()
        feet = self._feet()
        foot_vel = (feet - self.foot_pos) / dt
        knee = q[[1, 4]]
        down = self.load > 0.02
        t = dict.fromkeys(WEIGHTS, 0.0)

        t["speed"] = float(np.exp(-((vx - self.v_t) / 0.3) ** 2)) + 0.5 * float(np.clip(vx / self.v_t, 0, 1))
        moving = 0.25 + 0.75 * float(np.clip(vx / self.v_t, 0, 1))     # good posture only counts while walking
        t["heading"] = moving * float(np.exp(-(yaw / 0.25) ** 2 - (y / 0.5) ** 2))
        t["upright"] = moving * float(np.exp(-10.0 * (roll ** 2 + pitch ** 2)))
        t["alive"] = 0.0 if fell else moving
        t["effort"] = work_J / dt / (self.mg * self.v_t)
        t["torque"] = float(np.mean((d.actuator_force[:N_ACT] / self._tau_max) ** 2))
        t["smooth"] = float(np.mean((action - self.prev_action) ** 2))
        t["flight"] = float(not down.any())
        t["long_stance"] = float(np.sum(self.stance > 1.0))
        t["impact"] = float(np.sum(np.maximum(np.maximum(self.load, self.peak_load) - GRF_MAX, 0.0)))
        self.peak_load[:] = 0.0
        t["crouch"] = float(np.sum(np.where(down & (self.load > 0.3), np.maximum(knee - KNEE_LOADING_MAX, 0), 0)))
        t["bounce"] = max(0.0, abs(vz) - 0.25)
        t["slip"] = float(np.sum(np.where(down & self.down, np.hypot(foot_vel[:, 0], foot_vel[:, 1]), 0.0)
                                 * np.minimum(self.load, 1.0)))
        t["off_plane"] = float(np.mean(q[6:] ** 2))

        ankle, thigh = q[[2, 5]], q[[0, 3]] - pitch
        t["toes_up"] = float(np.sum(np.where(down, 0.0, np.maximum(ankle - TOES_UP_MAX, 0.0))))
        t["hip_back"] = float(np.sum(np.maximum(-thigh - THIGH_BACK_MAX, 0.0)))
        for i in np.flatnonzero(~down & self.down):          # lift-offs
            t["push_off"] += outside(ankle[i], *PUSH_OFF)
        self.peak_knee = np.where(down, self.peak_knee, np.maximum(self.peak_knee, knee))
        for i in np.flatnonzero(down & ~self.down):          # touchdowns
            heel_x = d.site_xpos[self._heel[i]][0], d.site_xpos[self._heel[1 - i]][0]
            step = heel_x[0] - heel_x[1]
            if step <= 0 or self.air[i] < 0.15:
                t["bad_step"] += 1.0
            else:
                t["swing_time"] += max(-1.0, 1.0 - outside(self.air[i], *SWING_TIME) / 0.15)
                if np.isfinite(self.last_step[1 - i]):
                    t["asym"] += abs(step - self.last_step[1 - i])
                self.last_step[i] = step
                t["knee_land"] += outside(knee[i], 0.0, KNEE_LAND_MAX)
                t["knee_swing"] += outside(self.peak_knee[i], *KNEE_SWING)
                side = 1.0 if i == 0 else -1.0               # P is the left (+y) leg
                t["width"] += outside(side * (feet[i, 1] - feet[1 - i, 1]), *STEP_WIDTH)
                t["land_speed"] += outside(-foot_vel[i, 2], 0.0, LAND_SPEED_MAX)
                self.land_knee[i] = self.load_knee[i] = knee[i]
            self.peak_knee[i] = 0.0

        self.load_knee = np.maximum(self.load_knee, knee)
        for i in np.flatnonzero(down & np.isfinite(self.land_knee) & (self.stance + dt >= YIELD_WINDOW)):
            t["knee_yield"] += outside(self.load_knee[i] - self.land_knee[i], *KNEE_YIELD)
            self.land_knee[i] = np.nan
        self.double = self.double + dt if down.all() else 0.0
        t["long_double"] = float(self.double > DOUBLE_SUPPORT_MAX)
        self.air = np.where(down, 0.0, self.air + dt)
        self.stance = np.where(down, self.stance + dt, 0.0)
        self.down, self.foot_pos, self.prev_action = down, feet, np.asarray(action, float).copy()
        r = float(sum(self.w[k] * v for k, v in t.items()))
        return r, {f"r_{k}": v for k, v in t.items()}
