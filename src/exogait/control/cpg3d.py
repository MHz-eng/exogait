"""The human-like CPG walker, for the 3D body (it also runs on the 2D one).

It keeps the rhythm generators of cpg.py (Matsuoka half-centres, w_lr or commissural left/right
coupling) and the same idea of pattern formation + reflexes + joint PID. What changed is taken
from how people walk (docs/biomech/README.md), because the Phase 2 walker landed on a bent knee,
never pushed off, and had no sideways control at all.

Pattern formation: three phases per leg instead of two
------------------------------------------------------
The two legs' flexor bursts each last half a cycle, so "flexor on = swing" gives 50 % swing and
no double support. In people the hip flexors switch on in pre-swing, while the foot is still on
the ground and the calf is pushing off. So here:

    stance      extensor burst: the leg carries the body; push-off (plantarflexion) ramps up late
    pre-swing   first `preswing` of the flexor burst, foot still loaded: ankle pushes off, knee
                lets go (`knee_pre`), hip pulls the thigh forward (`hip_pull`)
    swing       the rest: starts when the toe-off load gate allows it (biomech/rules.py: the
                leading leg carries >= 80 % of the load), or as soon as the foot has left the ground

Loading response: the stance knee gives like a spring with the foot load in the first 20 % of the
stride (biomech.rules.knee_yield_step), then re-extends.

Sideways and turning reflexes (3D only)
---------------------------------------
    pelvis level     stance hip abductors hold the pelvis and trunk upright (k_roll, d_roll) and
                     carry the known sideways gravity moment (abd_ff): the body's weight hangs
                     inside the stance hip, which is why gluteus medius works in every stance
    foot placement   the swing foot is aimed at the extrapolated centre of mass
                     XcoM = y + k_lat * vy / sqrt(g / l), plus b_lat outside it (Hof et al. 2005;
                     Hof 2008). XcoM is where the inverted pendulum would come to rest, so a foot
                     outside it sends the body back. This is the stepping strategy of the
                     dissertation's ZMP balance layer, using the same pendulum model.
    ankle roll       the stance ankle shifts the centre of pressure under the foot towards the
                     XcoM (k_cop), up to 2.5 cm: the ankle strategy of the same balance layer
    heading          stance hip rotators turn the pelvis back to straight ahead (k_yaw, d_yaw);
                     the swing foot points forward with toe_out

All angles rad, torques Nm at 70 kg (scaled with body mass), distances m, loads in body weights.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from ..biomech.rules import DEFAULT_RULES, toe_off_allowed
from .cpg import CPGWalkParams, make_network, smoothstep

G = 9.81
REAL_SWING_S = 0.10     # airborne this long = a swing, so the next contact is a heel strike
ABD_LIMITS = (-0.25, 0.45)
MIN_LANDING = 0.15      # swing progress: any contact before this is a toe scuff, whatever `landing` says
COP_LIMIT = 0.025       # m, how far the ankle may shift the centre of pressure sideways


@dataclass
class HumanCPGParams(CPGWalkParams):
    """CPGWalkParams plus the human-like phases and the 3D reflexes."""
    # rhythm: each leg resets only itself at touchdown, so the coupling keeps the legs alternating
    reset_mode: str = "leg"
    w_lr: float = 0.8
    # pre-swing
    preswing: float = 0.2      # share of the flexor burst spent pushing off (0.2 = 10 % of the stride)
    ank_pre: float = 0.2       # plantarflexion target in pre-swing: the push-off once the other leg
                               # has landed (ank_push is the part before that, at the end of stance)
    k_push: float = 0.5        # push-off reflex: extra plantarflexion per m/s below v_ref (less above it)
    v_ref: float = 1.15        # walking speed the push-off reflex aims for (m/s)
    knee_pre: float = 0.5      # knee flexion target in pre-swing
    hip_pull: float = 10.0     # hip flexor torque in pre-swing (Nm)
    # stance ankle and swing damping
    kp_ank_st: float = 250.0   # stance ankle stiffness: lets the shank roll over the foot
    kd_ank_st: float = 10.0
    kd_knee_sw: float = 14.0   # swing knee / ankle damping: near critical, so the knee can extend in time
    kd_ank_sw: float = 3.0
    kd_ank_pre: float = 3.0    # ankle damping during the push-off
    lean: float = 0.0          # forward trunk lean to hold
    # knee yield (biomech.rules): rad per body weight, only in the first 20 % of the stride
    yield_gain: float = 0.26
    yield_load: float = 0.0
    # sideways
    b_lat: float = 0.03        # foot placement outside the XcoM
    k_lat: float = 1.0         # weight of the sideways speed in the XcoM (1 = pendulum theory)
    k_roll: float = 300.0
    d_roll: float = 30.0
    abd_ff: float = 0.8        # share of the sideways gravity moment carried by the abductors
    k_cop: float = 0.5         # centre-of-pressure shift per metre of XcoM offset
    min_step_width: float = 0.06
    # heading
    k_yaw: float = 60.0
    d_yaw: float = 6.0
    toe_out: float = 0.09      # ~5 deg
    vy0: float = 0.12          # start: sideways speed towards the standing leg (m/s)
    # body size
    tuned_height: float = 0.0  # hip height (m) of the body these numbers were tuned on; 0 = no scaling

    def for_body(self, hip_height: float) -> "HumanCPGParams":
        """The same gait on longer or shorter legs, by dynamic similarity (equal Froude number, Hof 1996):
        times and speeds go with the square root of leg length, distances with leg length."""
        if not self.tuned_height or not hip_height:
            return self
        r = hip_height / self.tuned_height
        s = math.sqrt(r)
        return self.replace(period=self.period * s, v0=self.v0 * s, v_ref=self.v_ref * s, vy0=self.vy0 * s,
                            cv=self.cv / s, cd=self.cd / r, b_lat=self.b_lat * r, min_step_width=self.min_step_width * r)


@dataclass
class Modulation:
    """What a higher level may change while the CPG walks (Phase 4: the RL policy, sim/hybrid3d.py).

    Offsets on the tuned parameters; all zero = the CPG alone, exactly. Per-leg entries are [P, N].
    They stand for descending drive: the brain sets tempo, posture and the size of each movement, the
    spinal rhythm and the reflexes still decide when each muscle group acts.
    """
    tempo: float = 0.0          # relative speed of the rhythm: 0.2 = 20 % faster
    landing: float = 0.0        # how far through its swing a leg must be before a touchdown ends the swing
                                # (offset on min_swing; negative = accept early landings, e.g. uphill)
    lean: float = 0.0           # trunk lean (rad, + forward)
    thigh: list = field(default_factory=lambda: [0.0, 0.0])      # swing thigh target: step length
    knee_swing: list = field(default_factory=lambda: [0.0, 0.0])    # early swing knee flexion: foot clearance
    knee_stance: list = field(default_factory=lambda: [0.0, 0.0])   # knee at landing and in stance: leg length
    ankle_swing: list = field(default_factory=lambda: [0.0, 0.0])   # swing ankle: toe clearance, landing
    ankle_stance: list = field(default_factory=lambda: [0.0, 0.0])  # stance ankle: leaning the body over the foot
    push: list = field(default_factory=lambda: [0.0, 0.0])       # push-off strength (rad of plantarflexion)
    width: list = field(default_factory=lambda: [0.0, 0.0])      # foot placement outside the XcoM (m)


class HumanCPGWalker:
    """Rhythm generator for ExoGaitEnv(controller="cpg", dims=3). Interface as cpg.CPGWalker:
    command(env) at 50 Hz, torques(env) at 1 kHz."""

    name = "matsuoka3d"
    torque_control = True

    def __init__(self, reference=None, params: HumanCPGParams | None = None):
        self.ref = reference
        self.p = params or HumanCPGParams()
        if reference is not None:
            from ..sim.biped import standing_height
            self.p = self.p.for_body(standing_height(reference.body))
        self.net = make_network(self.p)
        self.commissural = self.p.coupling == "commissural"
        self.per_leg = self.p.reset_mode == "leg" or self.commissural
        self.rules = DEFAULT_RULES
        self.mod = Modulation()
        self.reset()

    # --- start of an episode ---------------------------------------------------------
    def reset(self, phase0: float = 0.0) -> None:
        net = self.net
        net.reset_to_index(net.swing_start[0] + int(self.p.preswing * net.swing_len[0]))
        if hasattr(net, "set_feedback"):
            net.feedback = np.zeros((2, 2))
        self.flexor = [True, False]
        self.swing = np.array([True, False])       # leg is in its swing phase (after pre-swing)
        self.lift = [self.p.preswing, 0.0]         # burst progress at which the swing began
        self.w = [0.0, 0.0]                        # early -> late hand-over
        self.tgt = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]   # thigh, knee, ankle per leg
        self.preswing_on = [False, False]
        self.knee_yield = [0.0, 0.0]
        self.air = [0.0, 0.0]
        self.since = [math.inf, 0.0]               # time since this foot's heel strike
        self.settled = [0.0, 0.0]                  # time this leg has carried >= 80 % of the load
        self.load = [0.0, 0.0]
        self.n_resets = self.n_holds = 0
        self.waited = 0.0
        self._kick = None
        self._ready = False
        self.mod = Modulation()

    def initial_pose(self) -> tuple[np.ndarray, float]:
        """Paretic leg at toe-off behind, other leg in early stance in front."""
        p = self.p
        q = [-0.2, 0.5, -0.1, 0.25, p.knee_st + 0.1, 0.0]
        return np.array(q), p.v0

    def initial_sway(self) -> float:
        return -self.p.vy0           # towards -y: the non-paretic leg stands first

    @property
    def phase(self) -> float:
        return self.net.phase

    def kick(self, leg: int, cycles: float) -> None:
        """Move one leg's oscillator `cycles` of a cycle ahead at the next command."""
        self._kick = (leg, cycles)

    def burst_progress(self, leg: int) -> float:
        return self.net.swing_progress(leg, self.per_leg)

    def swing_progress(self, leg: int) -> float:
        """0 at toe-off, 1 at the end of the flexor burst."""
        s = self.lift[leg]
        return min(1.2, max(0.0, (self.burst_progress(leg) - s) / max(0.2, 1.0 - s)))

    def stance_progress(self, leg: int) -> float:
        net = self.net
        n = len(net.cycle)
        idx = net.leg_idx[leg] if self.per_leg else net.idx
        return ((idx - net.stance_start[leg]) % n) / (n - net.swing_len[leg])

    def _setup(self, env) -> None:
        self._ready = True
        self.scale = env.mass / 70.0
        self.mg = env.mass * G
        self.dims = env.dims
        self.iq = [int(i) for i in env.qj]
        self.ix = env.ix
        m = env.model
        self.hip_h = abs(float(m.body("P_thigh").pos[1])) if env.dims == 3 else 0.0
        self.leg_len = float(-m.body("P_shank").pos[2] - m.body("P_foot").pos[2])
        self.omega0 = math.sqrt(G / (self.leg_len * 1.1))
        self.foot_ids = [env._foot_body["P"], env._foot_body["N"]]

    # --- 50 Hz -----------------------------------------------------------------------
    def command(self, env) -> np.ndarray:
        if not self._ready:
            self._setup(env)
            self.load = [env.foot_load("P"), env.foot_load("N")]
        p, net, d, mod = self.p, self.net, env.data, self.mod
        contact = [env._foot_contact("P"), env._foot_contact("N")]
        pitch = float(d.qpos[self.ix["pitch"]])
        if self.commissural:
            thigh = np.array([d.qpos[self.iq[0]] - pitch, d.qpos[self.iq[3]] - pitch])
            net.set_feedback(np.where(contact, -thigh, 0.0), np.where(contact, self.load, 0.0))
        if self._kick is not None:
            leg, c = self._kick
            self._kick = None
            net.update_leg_index()
            net.reset_leg_to_index(leg, net.leg_idx[leg] + int(round(c * len(net.cycle))))

        # Touchdown wait: the rhythm pauses while a finished swing is still in the air.
        hold = any(self.flexor[i] and not contact[i] and self.burst_progress(i) > 0.97 for i in (0, 1))
        if hold and self.waited < p.wait_touchdown:
            self.waited += env.dt
        else:
            noise = 0.0
            if p.drive_noise > 0:
                noise = np.repeat(env.np_random.normal(0.0, p.drive_noise, 2)[:, None], 2, axis=1)
            net.step(env.dt * (1.0 + mod.tempo), noise)
            if not hold:
                self.waited = 0.0
        if self.per_leg:
            net.update_leg_index()

        # Heel strike late enough in the swing starts that leg's stance on the cycle.
        if p.phase_reset:
            for i in (0, 1):
                if (net.net[i] > 0 and self.swing[i] and contact[i]
                        and self.swing_progress(i) > max(MIN_LANDING, p.min_swing + mod.landing)):
                    if self.per_leg:
                        net.reset_leg_to_index(i, net.stance_start[i])
                    else:
                        net.reset_to_index(net.stance_start[i])
                    self.n_resets += 1
                    self.waited = 0.0
                    break
        flex = [bool(x > 0) for x in net.net]

        # Phase of each leg: stance, pre-swing or swing.
        for i in (0, 1):
            if not flex[i]:
                self.swing[i] = self.preswing_on[i] = False
            elif not self.swing[i]:
                b = self.burst_progress(i)
                lifted = self.air[i] > 0.02
                ready = b >= p.preswing
                if ready and not lifted:
                    o = 1 - i
                    ready, _ = toe_off_allowed(self.load[o], self.load[i], self.settled[o], self.since[o],
                                               net.period, self.rules)
                    self.n_holds += not ready
                if ready or lifted:
                    self.swing[i], self.preswing_on[i] = True, False
                    self.lift[i] = min(b, 0.6)
                else:
                    self.preswing_on[i] = True
        self.flexor = flex

        for i in (0, 1):
            t = self.tgt[i]
            if self.swing[i]:
                u = self.swing_progress(i)
                w = self.w[i] = smoothstep((u - p.switch + p.blend) / (2 * p.blend))
                t[0] = (1 - w) * p.hip_early + w * p.hip_late + mod.thigh[i]
                t[1] = max(0.0, (1 - w) * (p.knee_early + mod.knee_swing[i]) + w * (p.knee_late + mod.knee_stance[i]))
                t[2] = (1 - w) * p.ank_early + w * p.ank_late + mod.ankle_swing[i]
            else:
                self.w[i] = 0.0
                t[0] = math.nan
                knee_st, ank_st = max(0.0, p.knee_st + mod.knee_stance[i]), p.ank_st + mod.ankle_stance[i]
                ank_push = max(0.0, p.ank_push + mod.push[i])
                if self.preswing_on[i]:
                    s = smoothstep(self.burst_progress(i) / max(0.05, p.preswing))
                    t[1] = (1 - s) * knee_st + s * p.knee_pre
                    t[2] = ank_st - (1 - s) * ank_push - s * self._push_target(env, i)
                else:
                    push = smoothstep((self.stance_progress(i) - p.push_start) / max(1e-6, 1 - p.push_start))
                    t[1] = knee_st
                    t[2] = ank_st - ank_push * push

        out = np.zeros(env.n_act)                 # joint-space targets, for the log
        for i in (0, 1):
            a = 3 * i
            hip = float(d.qpos[self.iq[a]])
            out[a] = self.tgt[i][0] + self._placement(env, i) + pitch if self.swing[i] else hip
            out[a + 1], out[a + 2] = self.tgt[i][1] + self.knee_yield[i], self.tgt[i][2]
        if self.dims == 3:
            for i in (0, 1):
                q_abd, q_rot, q_inv = self._lateral_targets(env, i)
                out[6 + 3 * i:9 + 3 * i] = (q_abd, q_rot, q_inv) if self.swing[i] else \
                    [float(d.qpos[k]) for k in self.iq[6 + 3 * i:9 + 3 * i]]
        return out

    def _placement(self, env, i: int) -> float:
        """Forward foot placement: speed feedback early, centre-of-mass feedback late (SIMBICON)."""
        d, w = env.data, self.w[i]
        com_ahead = float(d.subtree_com[0][0] - d.xpos[self.foot_ids[1 - i]][0])
        return (1 - w) * self.p.cv * float(d.qvel[0]) + w * self.p.cd * com_ahead

    def _push_target(self, env, i: int) -> float:
        """Push-off strength in pre-swing. Push-off is what adds forward energy in people, and they
        scale it with speed; without this feedback a strong push-off makes the walker run away."""
        p = self.p
        return max(0.0, min(0.8, p.ank_pre + p.k_push * (p.v_ref - float(env.data.qvel[0])) + self.mod.push[i]))

    def xcom_y(self, env) -> float:
        """Sideways extrapolated centre of mass (Hof): y + k_lat * vy / omega0."""
        d = env.data
        return float(d.subtree_com[0][1]) + self.p.k_lat * float(d.qvel[self.ix["y"]]) / self.omega0

    def _lateral_targets(self, env, i: int) -> tuple[float, float, float]:
        """Swing leg: abduction that puts the foot outside the XcoM, rotation that points it
        forwards, inversion that keeps the sole level."""
        p, d = self.p, env.data
        s = 1.0 if i == 0 else -1.0
        roll, yaw = float(d.qpos[self.ix["roll"]]), float(d.qpos[self.ix["yaw"]])
        y_foot = self.xcom_y(env) + s * (p.b_lat + self.mod.width[i])
        y_other = float(d.xpos[self.foot_ids[1 - i]][1])
        if s * (y_foot - y_other) < p.min_step_width:              # never step across the other leg
            y_foot = y_other + s * p.min_step_width
        y_hip = float(d.qpos[self.ix["y"]]) + s * self.hip_h
        reach = max(-0.6, min(0.6, (y_foot - y_hip) / self.leg_len))
        q_abd = s * (math.asin(reach) - roll)
        q_abd = max(ABD_LIMITS[0], min(ABD_LIMITS[1], q_abd))
        q_rot = max(-0.5, min(0.5, s * (yaw - s * p.toe_out)))
        q_inv = max(-0.35, min(0.35, s * roll + q_abd))
        return q_abd, q_rot, q_inv

    # --- 1 kHz -----------------------------------------------------------------------
    def torques(self, env) -> np.ndarray:
        p, d, k = self.p, env.data, self.scale
        h = env.model.opt.timestep
        self._sense(env, h)
        iq = self.iq
        q = d.qpos.tolist()
        dq = d.qvel.tolist()
        pitch, dpitch = q[self.ix["pitch"]], dq[self.ix["pitch"]]
        tau = [0.0] * env.n_act
        lp, ln = self.load
        for i in (0, 1):
            a = 3 * i
            t = self.tgt[i]
            qk, dqk, qa, dqa = q[iq[a + 1]], dq[iq[a + 1]], q[iq[a + 2]], dq[iq[a + 2]]
            if self.swing[i]:
                thigh, dthigh = q[iq[a]] - pitch, dq[iq[a]] - dpitch
                tau[a] = k * (p.kp[0] * (t[0] + self._placement(env, i) - thigh) - p.kd[0] * dthigh)
                tau[a + 1] = k * (p.kp[1] * (t[1] - qk) - p.kd_knee_sw * dqk)
                tau[a + 2] = k * (p.kp[2] * (t[2] - qa) - p.kd_ank_sw * dqa)
            else:
                tau[a + 1] = k * (p.kp[1] * (t[1] + self.knee_yield[i] - qk) - p.kd[1] * dqk)
                # The stance ankle is damped; the push-off is not, or the damping would eat its power
                # (the ankle has to turn at about 5 rad/s).
                kd_a = p.kd_ank_pre if self.preswing_on[i] else p.kd_ank_st
                tau[a + 2] = k * (p.kp_ank_st * (t[2] - qa) - kd_a * dqa)
                if self.preswing_on[i]:
                    tau[a] = k * p.hip_pull
        # The standing hips share, by load, the torque that keeps the trunk upright.
        share = self._stance_share()
        if share is not None:
            on_torso = -k * (p.k_torso * (pitch - p.lean - self.mod.lean) + p.d_torso * dpitch) - tau[0] - tau[3]
            for i in (0, 1):
                tau[3 * i] += share[i] * on_torso
        if self.dims == 3:
            self._lateral_torques(env, q, dq, tau, share)
        return np.array(tau)

    def _stance_share(self):
        st = [0.0 if self.swing[i] else max(self.load[i], 0.02) for i in (0, 1)]
        total = st[0] + st[1]
        return None if total == 0 else (st[0] / total, st[1] / total)

    def _lateral_torques(self, env, q, dq, tau, share) -> None:
        p, k, iq = self.p, self.scale, self.iq
        roll, droll = q[self.ix["roll"]], dq[self.ix["roll"]]
        yaw, dyaw = q[self.ix["yaw"]], dq[self.ix["yaw"]]
        roll_sw = yaw_sw = 0.0                      # reaction of the swing leg on the trunk
        for i in (0, 1):
            s = 1.0 if i == 0 else -1.0
            b = 6 + 3 * i
            if self.swing[i]:
                q_abd, q_rot, q_inv = self._lateral_targets(env, i)
                tau[b] = k * (300.0 * (q_abd - q[iq[b]]) - 30.0 * (dq[iq[b]] + s * droll))
                tau[b + 1] = k * (60.0 * (q_rot - q[iq[b + 1]]) - 3.0 * dq[iq[b + 1]])
                tau[b + 2] = k * (60.0 * (q_inv - q[iq[b + 2]]) - 2.0 * dq[iq[b + 2]])
                roll_sw -= s * tau[b]
                yaw_sw += s * tau[b + 1]
            else:                                   # ankle strategy: move the CoP towards the XcoM
                y_foot = float(env.data.xpos[self.foot_ids[i]][1])
                c = p.k_cop * (self.xcom_y(env) - y_foot)
                c = max(-COP_LIMIT, min(COP_LIMIT, c))
                tau[b + 2] = s * c * self.load[i] * self.mg - k * 2.0 * dq[iq[b + 2]]
        if share is None:
            return
        gravity = -p.abd_ff * self.hip_h * self.mg * (self.load[0] - self.load[1])
        roll_t = gravity - k * (p.k_roll * roll + p.d_roll * droll) - roll_sw
        yaw_t = -k * (p.k_yaw * yaw + p.d_yaw * dyaw) - yaw_sw
        for i in (0, 1):
            if not self.swing[i]:
                s = 1.0 if i == 0 else -1.0
                tau[6 + 3 * i] = -s * share[i] * roll_t
                tau[7 + 3 * i] = s * share[i] * yaw_t

    def _sense(self, env, h: float) -> None:
        """Foot loads, heel strikes, load-transfer timer and the knee yield, every millisecond."""
        r, p, T = self.rules, self.p, self.net.period
        self.load = load = [env.foot_load("P"), env.foot_load("N")]
        total = load[0] + load[1]
        for i in (0, 1):
            self.since[i] += h
            if load[i] > r.contact_bw:
                if self.air[i] >= REAL_SWING_S:
                    self.since[i] = 0.0
                    self.settled[i] = 0.0
                self.air[i] = 0.0
            else:
                self.air[i] += h
            ok = total > r.contact_bw and load[i] / total >= r.toeoff_lead_share
            self.settled[i] = self.settled[i] + h if ok else 0.0
            if self.swing[i]:
                self.knee_yield[i] = 0.0
                continue
            y = self.knee_yield[i] * math.exp(-h / p.yield_decay)      # rules.knee_yield_step, inlined
            if self.since[i] <= r.yield_window_frac * T:
                y = max(y, min(r.yield_max, p.yield_gain * max(0.0, load[i] - p.yield_load)))
            self.knee_yield[i] = y


def load_walk_params(path) -> CPGWalkParams:
    """Reads either kind of parameter file: HumanCPGParams if it has the human-like phases (3D
    walker), else the Phase 2 CPGWalkParams (2D walker)."""
    names = json.loads(Path(path).read_text())
    return (HumanCPGParams if "preswing" in names else CPGWalkParams).load(path)


def human_cpg_walker(reference=None, params=None) -> HumanCPGWalker:
    """params: HumanCPGParams, a dict of its fields, or a JSON path."""
    if isinstance(params, dict):
        params = HumanCPGParams(**params)
    elif params is not None and not isinstance(params, CPGWalkParams):
        params = HumanCPGParams.load(params)
    elif isinstance(params, CPGWalkParams) and not isinstance(params, HumanCPGParams):
        params = HumanCPGParams(**asdict(params))
    return HumanCPGWalker(reference, params)
