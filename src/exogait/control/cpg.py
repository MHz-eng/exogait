"""Phase 2: CPG-only walking controller built on the dissertation's Matsuoka oscillator.

Layers, from the inside out
---------------------------
1. MatsuokaOscillator  one flexor/extensor neuron pair, exactly the equations in
                       controller_sim.m (tau1 = 0.18 s, tau2 = 0.72 s, w_fe = 2.5,
                       beta = 2.5, s = 1.0):

                           tau1 du_i/dt = -u_i - w_fe y_j - beta v_i + s_i
                           tau2 dv_i/dt = -v_i + y_i,       y_i = max(0, u_i)

2. MatsuokaNetwork     two of those pairs, one per leg (P = paretic, N = non-paretic),
                       coupled by mutual inhibition between same-type neurons
                       (flexor P <-> flexor N, extensor P <-> extensor N, weight w_lr).
                       This coupling makes the legs settle into anti-phase (one swings
                       while the other stands) from any starting state. The network is
                       calibrated so its period equals the chosen stride time: tau1 and
                       tau2 are scaled together, which keeps the waveform and changes
                       only the speed.

3. Pattern formation  the rhythm is turned into joint targets per leg (a two-layer CPG:
                       rhythm generator + pattern formation, as in Rybak & McCrea's model):
                         swing / stance   = which neuron is winning (flexor = swing)
                         swing progress   = how far the leg is through its flexor burst (0-1),
                                            read from the network's position on its limit cycle
                         swing targets    blend from "early" (thigh forward, knee bent, ankle up:
                                            lift the leg and clear the toe) to "late" (straight
                                            knee, ready to land) around swing progress `switch`
                         stance targets   knee slightly bent, ankle neutral, optional push-off
                                            (plantarflexion) late in stance

4. Reflexes (sensory feedback that the CPG needs to walk on a real body)
                         foot placement   early swing: thigh += cv * vx; late swing: thigh +=
                                          cd * d (d = centre of mass ahead of the stance ankle),
                                          so the robot steps further when it is falling forward
                                          or moving fast (the SIMBICON balance law)
                         torso posture    the stance hip holds the torso upright:
                                          tau_stance = -(k_torso * pitch + d_torso * pitch_rate)
                                                       - tau_swing_hip
                         phase reset      if the swinging foot lands late in swing (after
                                          min_swing), that leg's stance starts on the CPG cycle.
                                          This is the contact-driven version of the
                                          dissertation's sensory pulses (s_feedback), which used
                                          ankle angle as a proxy for contact.
                         touchdown wait   if the swing ends with the foot still in the air, the
                                          rhythm pauses (up to wait_touchdown s) until it lands

5. Joint PID           knee, ankle and swing hip track their targets with a PID at the
                       physics rate (1 kHz); the CPG and reflex targets update at the
                       control rate (50 Hz).

Why the reflexes: a pure open-loop oscillator on a free-standing biped falls within a
step or two (Phase 1 showed the playback falls in about 1 s), because nothing corrects
the torso or the step length. Every walking CPG in the literature (Taga 1991, Aoi &
Tsuchiya 2005, Righetti & Ijspeert 2006) has this kind of feedback; the rhythm and the
joint patterns still come from the oscillator. The starting target values are the
published SIMBICON walking gait (Yin, Loken & van de Panne 2007), then tuned.

Lesson from tuning: when contact could reset the CPG early in swing, the search found
a fast shuffle (0.42 s strides with a 1.04 s CPG period, 0.18 m steps, stamping at
3 body weights). The tuner now requires the measured stride to match the CPG period,
so the oscillator really sets the rhythm.

Finding: with the dissertation's constants the free-running period is about 2.36 s,
not the ~1.33 s (90 steps/min) the MATLAB comment assumed, because the MATLAB code
stepped the oscillator with dt = T_stride / n_samples. calibrate() fixes the period
explicitly.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np

H = 0.001   # oscillator integration step (s); 1 kHz, the same rate as the physics


# ---------------------------------------------------------------------------
# 1. the oscillator
# ---------------------------------------------------------------------------
@dataclass
class MatsuokaParams:
    """Dissertation values (controller_sim.m)."""
    tau1: float = 0.18     # rise time constant (s)
    tau2: float = 0.72     # adaptation time constant (s)
    w_fe: float = 2.5      # flexor <-> extensor mutual inhibition
    beta: float = 2.5      # self-inhibition (fatigue)
    s: float = 1.0         # tonic drive


class MatsuokaOscillator:
    """One flexor/extensor pair. Index 0 = flexor, 1 = extensor."""

    def __init__(self, p: MatsuokaParams | None = None):
        self.p = p or MatsuokaParams()
        self.reset()

    def reset(self) -> None:
        self.u = np.array([0.5, -0.5])   # flexor slightly dominant, as in the MATLAB code
        self.v = np.zeros(2)

    @property
    def y(self) -> np.ndarray:
        return np.maximum(self.u, 0.0)

    @property
    def output(self) -> float:
        """Net output y_flexor - y_extensor."""
        y = self.y
        return float(y[0] - y[1])

    def step(self, dt: float, s_extra=(0.0, 0.0)) -> float:
        p = self.p
        for _ in range(max(1, int(round(dt / H)))):
            y = self.y
            du = (-self.u - p.w_fe * y[::-1] - p.beta * self.v + p.s + np.asarray(s_extra)) / p.tau1
            dv = (y - self.v) / p.tau2
            self.u = self.u + H * du
            self.v = self.v + H * dv
        return self.output


def measure_period(signal: np.ndarray, dt: float) -> float:
    """Mean time between upward zero crossings (s); NaN if it does not oscillate."""
    s = np.asarray(signal)
    zc = np.where((s[:-1] < 0) & (s[1:] >= 0))[0]
    if len(zc) < 2 or np.std(s) < 1e-3:
        return float("nan")
    return float(np.mean(np.diff(zc)) * dt)


# ---------------------------------------------------------------------------
# 2. two coupled oscillators, one per leg
# ---------------------------------------------------------------------------
class MatsuokaNetwork:
    """Two Matsuoka pairs (row 0 = paretic leg, row 1 = non-paretic), coupled in anti-phase.

    State arrays u, v have shape (2 legs, 2 neurons [flexor, extensor]).
    """

    def __init__(self, p: MatsuokaParams | None = None, w_lr: float = 0.5, period: float | None = None):
        self.base = p or MatsuokaParams()
        self.w_lr = w_lr
        self.tau1, self.tau2 = self.base.tau1, self.base.tau2
        self.scale = 1.0
        self.u = np.array([[0.5, -0.5], [-0.5, 0.5]])
        self.v = np.zeros((2, 2))
        self.cycle: list[tuple[np.ndarray, np.ndarray]] = []
        self.idx = 0
        self.calibrate(period)

    # --- dynamics -------------------------------------------------------------
    @property
    def y(self) -> np.ndarray:
        return np.maximum(self.u, 0.0)

    @property
    def net(self) -> np.ndarray:
        """Net output per leg (flexor - extensor); > 0 means that leg is in swing."""
        y = self.y
        return y[:, 0] - y[:, 1]

    @property
    def adaptation_diff(self) -> np.ndarray:
        """v_flexor - v_extensor per leg: a smooth, lagging copy of the rhythm."""
        return self.v[:, 0] - self.v[:, 1]

    def _euler(self, s_extra) -> None:
        p, y = self.base, self.y
        inhibition = p.w_fe * y[:, ::-1] + self.w_lr * y[::-1, :]
        du = (-self.u - inhibition - p.beta * self.v + p.s + s_extra) / self.tau1
        dv = (y - self.v) / self.tau2
        self.u = self.u + H * du
        self.v = self.v + H * dv

    def step(self, dt: float, s_extra: np.ndarray | float = 0.0) -> None:
        n = max(1, int(round(dt / H)))
        for _ in range(n):
            self._euler(s_extra)
        if self.cycle:
            self.idx = (self.idx + n) % len(self.cycle)

    # --- calibration and phase handling ------------------------------------------
    def _free_run(self, seconds: float) -> np.ndarray:
        out = np.empty(int(seconds / H))
        for i in range(len(out)):
            self._euler(0.0)
            out[i] = self.net[0]
        return out

    def _to_next_burst(self) -> None:
        """Run until the paretic flexor burst starts (net_P crosses 0 upwards)."""
        prev = self.net[0]
        for _ in range(int(20 / H)):
            self._euler(0.0)
            n = self.net[0]
            if prev < 0 <= n:
                return
            prev = n
        raise RuntimeError("Matsuoka network does not oscillate with these parameters")

    def natural_period(self) -> float:
        self.u = np.array([[0.5, -0.5], [-0.5, 0.5]])
        self.v = np.zeros((2, 2))
        settle = max(15.0, 30 * self.tau2)
        sig = self._free_run(settle)
        return measure_period(sig[len(sig) // 2:], H)

    def calibrate(self, period: float | None) -> None:
        """Scale tau1 and tau2 together so the period equals `period` (s), then record
        one full limit cycle (used for phase reset and for reading the phase)."""
        self.tau1, self.tau2 = self.base.tau1, self.base.tau2
        self.free_period = self.natural_period()
        if not np.isfinite(self.free_period):
            raise RuntimeError("Matsuoka network does not oscillate with these parameters")
        if period is not None:
            for _ in range(3):   # the period is linear in the time constants; 1-2 passes suffice
                k = period / self.natural_period()
                self.tau1 *= k
                self.tau2 *= k
        self.scale = self.tau1 / self.base.tau1
        self.natural_period()
        self._to_next_burst()
        cycle, prev = [], self.net[0]
        while True:
            cycle.append((self.u.copy(), self.v.copy()))
            self._euler(0.0)
            n = self.net[0]
            if len(cycle) > 10 and prev < 0 <= n:
                break
            prev = n
        self.cycle = cycle
        self.period = len(cycle) * H
        nets = np.array([np.maximum(u[:, 0], 0) - np.maximum(u[:, 1], 0) for u, _ in cycle])
        self.dv_max = float(np.max(np.abs([v[0, 0] - v[0, 1] for _, v in cycle])))
        self.yf_max = float(np.max(nets[:, 0]))
        # Index on the cycle where each leg's stance (extensor burst) has just started.
        self.stance_start = [int(np.argmax((nets[:-1, i] >= 0) & (nets[1:, i] < 0))) + 10 for i in (0, 1)]
        # Where each leg's swing (flexor burst) starts on the cycle, and how long it lasts.
        n = len(cycle)
        self.swing_start = [int(np.argmax((nets[:, i] > 0) & (np.roll(nets[:, i], 1) <= 0))) for i in (0, 1)]
        self.swing_len = [int(np.sum(nets[:, i] > 0)) for i in (0, 1)]
        self.reset_to_index(0)

    def swing_progress(self, leg: int) -> float:
        """How far leg is through its flexor burst: 0 at toe-off, 1 at its nominal end."""
        n = len(self.cycle)
        return ((self.idx - self.swing_start[leg]) % n) / self.swing_len[leg]

    def reset_to_index(self, i: int) -> None:
        i %= len(self.cycle)
        u, v = self.cycle[i]
        self.u, self.v, self.idx = u.copy(), v.copy(), i

    @property
    def phase(self) -> float:
        """Gait phase in [0, 1), 0 = paretic initial contact (same convention as the reference)."""
        return ((self.idx - self.stance_start[0]) / len(self.cycle)) % 1.0


# ---------------------------------------------------------------------------
# 3-5. the walking controller
# ---------------------------------------------------------------------------
@dataclass
class CPGWalkParams:
    """Everything that defines a CPG gait. Saved and loaded as JSON (results/phase2/cpg_params.json).

    Angles in rad. Thigh angles are measured from vertical in the world (+ = forward),
    so they don't depend on how the torso leans.
    """
    # rhythm generator: the dissertation's Matsuoka constants; `period` rescales tau1, tau2
    tau1: float = 0.18
    tau2: float = 0.72
    w_fe: float = 2.5
    beta: float = 2.5
    s: float = 1.0
    w_lr: float = 0.5          # left/right coupling (same-type neurons inhibit each other)
    period: float = 1.0        # stride time (s)
    # pattern formation: swing targets blend from "early" to "late" across the flexor burst
    switch: float = 0.8        # swing progress (0-1) where early hands over to late
    blend: float = 0.1         # width of the hand-over (swing progress units)
    hip_early: float = 0.5     # thigh angle early in swing (lifts the leg forward)
    hip_late: float = -0.1     # thigh angle late in swing, before the placement reflex
    knee_early: float = 1.1    # knee flexion early in swing (toe clearance)
    knee_late: float = 0.05    # knee flexion late in swing (straight leg to land on)
    ank_early: float = 0.6     # ankle dorsiflexion early in swing
    ank_late: float = 0.15     # ankle dorsiflexion late in swing
    knee_st: float = 0.1       # stance knee flexion
    ank_st: float = 0.0        # stance ankle
    ank_push: float = 0.0      # push-off: plantarflexion added over the last part of stance
    push_start: float = 0.7    # stance progress (0-1) where push-off starts
    # reflexes (sensory feedback)
    cv: float = 0.2            # early swing: thigh += cv * forward speed (rad per m/s)
    cd: float = 1.0            # late swing: thigh += cd * (COM ahead of stance ankle) (rad/m)
    k_torso: float = 300.0     # torso posture stiffness on the stance hip (Nm/rad at 70 kg)
    d_torso: float = 30.0      # torso posture damping (Nm s/rad at 70 kg)
    phase_reset: bool = True   # touchdown starts that leg's stance on the CPG cycle
    min_swing: float = 0.8     # ...but only after this much of the swing (ignores toe scuffs)
    wait_touchdown: float = 0.2  # s the CPG may pause at the end of swing until the foot lands
    # joint PID, Nm/rad (Kp), Nm/(rad s) (Ki), Nm s/rad (Kd); scaled by body mass / 70 kg
    kp: tuple = (300.0, 300.0, 300.0)
    ki: tuple = (0.0, 0.0, 0.0)
    kd: tuple = (30.0, 30.0, 30.0)
    i_max: float = 0.2         # integral clamp (rad s)
    # start
    v0: float = 0.5            # initial forward speed (m/s)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "CPGWalkParams":
        d = json.loads(Path(path).read_text())
        names = {f.name for f in fields(cls)}
        return cls(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items() if k in names})

    def replace(self, **kw) -> "CPGWalkParams":
        d = asdict(self)
        d.update(kw)
        return CPGWalkParams(**d)


def smoothstep(x: float) -> float:
    """0 for x <= 0, 1 for x >= 1, smooth in between."""
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def swing_targets(p: CPGWalkParams, progress: float) -> tuple[float, float, float, float]:
    """Pattern formation for a swinging leg. Returns (w, thigh, knee, ankle), where w is
    the early -> late hand-over weight (0 = early, 1 = late), before the reflexes."""
    w = smoothstep((progress - p.switch + p.blend) / (2 * p.blend))
    lerp = lambda a, b: (1 - w) * a + w * b
    return w, lerp(p.hip_early, p.hip_late), lerp(p.knee_early, p.knee_late), lerp(p.ank_early, p.ank_late)


@dataclass
class JointPID:
    """Joint-level PID on angle error: tau = Kp e + Ki int(e) + Kd de/dt (de/dt = -dq,
    i.e. derivative on measurement, so target jumps from the CPG don't cause kicks)."""
    kp: np.ndarray
    ki: np.ndarray
    kd: np.ndarray
    i_max: float = 0.2
    integral: np.ndarray = field(default_factory=lambda: np.zeros(6))

    def reset(self, mask=None) -> None:
        if mask is None:
            self.integral[:] = 0.0
        else:
            self.integral[np.asarray(mask, bool)] = 0.0

    def __call__(self, err: np.ndarray, dq: np.ndarray, h: float) -> np.ndarray:
        self.integral = np.clip(self.integral + err * h, -self.i_max, self.i_max)
        return self.kp * err + self.ki * self.integral - self.kd * dq


class CPGWalker:
    """Rhythm generator for ExoGaitEnv(controller="cpg", rhythm="matsuoka").

    command(env) runs at the control rate (50 Hz): steps the oscillators, applies the
    phase reset, and sets the joint targets. torques(env) runs at the physics rate
    (1 kHz): PID on the targets plus the torso reflex on the stance hip.
    """

    name = "matsuoka"
    torque_control = True     # the env switches its joint actuators to torque mode

    def __init__(self, reference=None, params: CPGWalkParams | None = None):
        self.ref = reference
        self.p = params or CPGWalkParams()
        p = self.p
        self.net = MatsuokaNetwork(MatsuokaParams(p.tau1, p.tau2, p.w_fe, p.beta, p.s),
                                   w_lr=p.w_lr, period=p.period)
        self.swing = np.array([True, False])
        self.target = np.zeros(6)        # joint targets; hip entries are thigh angles from vertical
        self.blend_w = np.zeros(2)       # early -> late hand-over weight per leg
        self.n_resets = 0
        self.waited = 0.0
        self._pid = None

    # --- start of an episode ---------------------------------------------------------
    def reset(self, phase0: float = 0.0) -> None:
        self.net.reset_to_index(self.net.swing_start[0])   # start of the paretic swing
        self.swing = self.net.net > 0
        self.n_resets = 0
        self.waited = 0.0
        self._pid = None

    def initial_pose(self) -> tuple[np.ndarray, float]:
        """Joint angles and forward speed that match the oscillator's starting state:
        paretic leg at toe-off (behind), non-paretic leg just landed (in front)."""
        p = self.p
        return np.array([-0.2, p.knee_st, p.ank_st, 0.3, p.knee_st, p.ank_st]), p.v0

    @property
    def phase(self) -> float:
        return self.net.phase

    def stance_progress(self, leg: int) -> float:
        n = len(self.net.cycle)
        return ((self.net.idx - self.net.stance_start[leg]) % n) / (n - self.net.swing_len[leg])

    # --- 50 Hz -----------------------------------------------------------------------
    def command(self, env) -> np.ndarray:
        p, net = self.p, self.net
        if self._pid is None:
            s = env.mass / 70.0
            self._pid = JointPID(np.tile(p.kp, 2) * s, np.tile(p.ki, 2) * s, np.tile(p.kd, 2) * s, p.i_max)
            self._k_torso, self._d_torso = p.k_torso * s, p.d_torso * s
        before = self.swing.copy()
        contact = [env._foot_contact("P"), env._foot_contact("N")]

        # Touchdown wait: a swing leg that reaches the end of its burst in the air holds
        # the rhythm (up to wait_touchdown s) instead of being switched to stance mid-air.
        hold = any(before[i] and not contact[i] and net.swing_progress(i) > 0.97 for i in (0, 1))
        if hold and self.waited < p.wait_touchdown:
            self.waited += env.dt
        else:
            net.step(env.dt)
            self.waited = 0.0 if not hold else self.waited
        sw = net.net > 0

        # Phase reset at touchdown of the swing foot (late enough in swing).
        if p.phase_reset:
            for i in (0, 1):
                if sw[i] and contact[i] and net.swing_progress(i) > p.min_swing:
                    net.reset_to_index(net.stance_start[i])
                    self.n_resets += 1
                    self.waited = 0.0
                    sw = net.net > 0
                    break
        newly = sw != before
        if newly.any():
            self._pid.reset(np.repeat(newly, 3))
        self.swing = sw

        tgt = np.zeros(6)
        for i in (0, 1):
            a = 3 * i
            if sw[i]:
                self.blend_w[i], tgt[a], tgt[a + 1], tgt[a + 2] = swing_targets(p, net.swing_progress(i))
            else:
                self.blend_w[i] = 0.0
                tgt[a] = np.nan                                   # stance hip: torso reflex
                tgt[a + 1] = p.knee_st
                push = smoothstep((self.stance_progress(i) - p.push_start) / max(1e-6, 1 - p.push_start))
                tgt[a + 2] = p.ank_st - p.ank_push * push
        self.target = tgt
        # Joint-space targets for logging (hip = thigh angle + torso pitch).
        out = tgt.copy()
        pitch = env.data.qpos[2]
        for i in (0, 1):
            a = 3 * i
            out[a] = (tgt[a] + self._placement(env, i) + pitch) if sw[i] else env.data.qpos[3 + a] - pitch
        return out

    def _placement(self, env, i: int) -> float:
        """Foot placement reflex for swing leg i (rad of extra thigh angle): speed feedback
        early in swing, centre-of-mass feedback late in swing (as in SIMBICON)."""
        d = env.data
        stance_foot = env._foot_body["PN"[1 - i]]
        com_ahead = d.subtree_com[0][0] - d.xpos[stance_foot][0]
        w = self.blend_w[i]
        return (1 - w) * self.p.cv * d.qvel[0] + w * self.p.cd * com_ahead

    # --- 1 kHz -----------------------------------------------------------------------
    def torques(self, env) -> np.ndarray:
        d = env.data
        q, dq = d.qpos[3:9], d.qvel[3:9]
        pitch, dpitch = d.qpos[2], d.qvel[2]
        err = np.zeros(6)
        for i in (0, 1):
            a = 3 * i
            err[a + 1] = self.target[a + 1] - q[a + 1]
            err[a + 2] = self.target[a + 2] - q[a + 2]
            if self.swing[i]:   # thigh angle in the world = hip angle - torso pitch
                err[a] = self.target[a] + self._placement(env, i) - (q[a] - pitch)
        vel = dq.copy()
        vel[0] -= dpitch
        vel[3] -= dpitch
        tau = self._pid(err, vel, env.model.opt.timestep)
        stance = [i for i in (0, 1) if not self.swing[i]]
        if stance:
            # Torque the hips must put on the torso to keep it upright, minus what the
            # swing hip already puts on it (its reaction acts on the torso too).
            on_torso = -self._k_torso * pitch - self._d_torso * dpitch
            on_torso -= sum(tau[3 * i] for i in (0, 1) if self.swing[i])
            for i in stance:
                tau[3 * i] = on_torso / len(stance)
        return tau


def matsuoka_walker(reference=None, params: CPGWalkParams | str | Path | None = None) -> CPGWalker:
    if isinstance(params, (str, Path)):
        params = CPGWalkParams.load(params)
    return CPGWalker(reference, params)
