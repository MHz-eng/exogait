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
                       while the other stands) from any starting state. The two directions
                       can differ (w_n_to_p, w_p_to_n) to model a weaker paretic side. The network is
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
                                          reset_mode="both" (Phase 2 default) puts the whole
                                          network on the cycle, so it re-imposes perfect
                                          anti-phase at every step and w_lr has no effect on the
                                          gait. reset_mode="leg" resets only the landing leg's
                                          oscillator; the other leg keeps its own state and its
                                          own phase, so the left/right coupling is what keeps
                                          the legs in anti-phase (used by the coupling sweep).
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
from dataclasses import asdict, astuple, dataclass, field, fields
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
    N_X = 0   # interneuron states per leg

    def __init__(self, p: MatsuokaParams | None = None, w_lr: float = 0.5, period: float | None = None,
                 w_n_to_p: float | None = None, w_p_to_n: float | None = None):
        self.base = p or MatsuokaParams()
        self.w_lr = w_lr
        # inhibition each leg receives from the other: [onto P (from N), onto N (from P)]
        self.w_into = np.array([w_lr if w_n_to_p is None else w_n_to_p,
                                w_lr if w_p_to_n is None else w_p_to_n], float)
        self.leg_idx = np.zeros(2, int)
        self.x = np.zeros((2, self.N_X))       # interneuron states (none in this network)
        self.feedback = np.zeros((2, 2))       # sensory input per leg [hip extension, load]
        self.cycle_x: list[np.ndarray] = []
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
        inhibition = p.w_fe * y[:, ::-1] + self.w_into[:, None] * y[::-1, :]
        du = (-self.u - inhibition - p.beta * self.v + p.s + s_extra) / self.tau1
        dv = (y - self.v) / self.tau2
        self.u = self.u + H * du
        self.v = self.v + H * dv

    def step(self, dt: float, s_extra: np.ndarray | float = 0.0) -> None:
        n = max(1, int(round(dt / H)))
        self._advance(n, s_extra)
        if self.cycle:
            self.idx = (self.idx + n) % len(self.cycle)
            self.leg_idx = (self.leg_idx + n) % len(self.cycle)

    def _advance(self, n: int, s_extra, record: list | None = None) -> None:
        """n Euler steps of _euler in plain floats: same equations and order of operations, about
        5x faster than numpy on arrays this small (this loop runs at 1 kHz)."""
        p = self.base
        b, s0, wfe, t1, t2 = p.beta, p.s, p.w_fe, self.tau1, self.tau2
        (uf0, ue0), (uf1, ue1) = self.u.tolist()
        (vf0, ve0), (vf1, ve1) = self.v.tolist()
        w0, w1 = self.w_into.tolist()
        (xf0, xe0), (xf1, xe1) = np.broadcast_to(np.asarray(s_extra, float), (2, 2)).tolist()
        for _ in range(n):
            yf0, ye0, yf1, ye1 = max(uf0, 0.0), max(ue0, 0.0), max(uf1, 0.0), max(ue1, 0.0)
            df0 = (-uf0 - (wfe * ye0 + w0 * yf1) - b * vf0 + s0 + xf0) / t1
            de0 = (-ue0 - (wfe * yf0 + w0 * ye1) - b * ve0 + s0 + xe0) / t1
            df1 = (-uf1 - (wfe * ye1 + w1 * yf0) - b * vf1 + s0 + xf1) / t1
            de1 = (-ue1 - (wfe * yf1 + w1 * ye0) - b * ve1 + s0 + xe1) / t1
            uf0, ue0, uf1, ue1 = uf0 + H * df0, ue0 + H * de0, uf1 + H * df1, ue1 + H * de1
            vf0 += H * ((yf0 - vf0) / t2)
            ve0 += H * ((ye0 - ve0) / t2)
            vf1 += H * ((yf1 - vf1) / t2)
            ve1 += H * ((ye1 - ve1) / t2)
            if record is not None:
                record.append((max(uf0, 0.0) - max(ue0, 0.0)))
        self.u = np.array([[uf0, ue0], [uf1, ue1]])
        self.v = np.array([[vf0, ve0], [vf1, ve1]])

    # --- calibration and phase handling ------------------------------------------
    def _free_run(self, seconds: float) -> np.ndarray:
        """Net output of the paretic leg while running without input."""
        out: list = []
        self._advance(int(seconds / H), 0.0, out)
        return np.array(out)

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
        self.x = np.zeros_like(self.x)
        fb, self.feedback = self.feedback, np.zeros((2, 2))   # calibrate without sensory input
        try:
            settle = max(15.0, 30 * self.tau2)
            sig = self._free_run(settle)
        finally:
            self.feedback = fb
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
        fb, self.feedback = self.feedback, np.zeros((2, 2))
        self._to_next_burst()
        cycle, cycle_x, prev = [], [], self.net[0]
        while True:
            cycle.append((self.u.copy(), self.v.copy()))
            cycle_x.append(self.x.copy())
            self._euler(0.0)
            n = self.net[0]
            if len(cycle) > 10 and prev < 0 <= n:
                break
            prev = n
        self.feedback = fb
        self.cycle, self.cycle_x = cycle, cycle_x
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
        # Each leg's own (u, v) along the cycle, normalised, to read a leg's phase from its state.
        st = np.array([np.concatenate([u, v], axis=1) for u, v in cycle])   # (n, leg, 4)
        self._st_scale = st.reshape(-1, 4).std(axis=0) + 1e-9
        self._leg_states = st / self._st_scale
        self.reset_to_index(0)

    def leg_index(self, leg: int) -> int:
        """Where on the cycle this leg's own oscillator is (nearest point of the limit cycle)."""
        x = np.concatenate([self.u[leg], self.v[leg]]) / self._st_scale
        return int(np.argmin(np.sum((self._leg_states[:, leg] - x) ** 2, axis=1)))

    def update_leg_index(self) -> None:
        self.leg_idx = np.array([self.leg_index(0), self.leg_index(1)])
        self.idx = int(self.leg_idx[0])

    def desync(self) -> float:
        """Phase error between the legs in cycles: 0 = perfect anti-phase (as on the limit
        cycle), +-0.5 = in phase. Positive = non-paretic leg ahead."""
        n = len(self.cycle)
        return float(((self.leg_idx[1] - self.leg_idx[0] + n / 2) % n - n / 2) / n)

    def swing_progress(self, leg: int, per_leg: bool = False) -> float:
        """How far leg is through its flexor burst: 0 at toe-off, 1 at its nominal end."""
        n = len(self.cycle)
        idx = self.leg_idx[leg] if per_leg else self.idx
        return ((idx - self.swing_start[leg]) % n) / self.swing_len[leg]

    def reset_to_index(self, i: int) -> None:
        i %= len(self.cycle)
        u, v = self.cycle[i]
        self.u, self.v, self.idx = u.copy(), v.copy(), i
        self.x = self.cycle_x[i].copy()
        self.leg_idx = np.array([i, i])

    def reset_leg_to_index(self, leg: int, i: int) -> None:
        """Put one leg's oscillator at point i of the cycle; the other leg is left alone."""
        i %= len(self.cycle)
        u, v = self.cycle[i]
        self.u[leg], self.v[leg] = u[leg].copy(), v[leg].copy()
        self.x[leg] = self.cycle_x[i][leg]
        self.leg_idx[leg] = i
        if leg == 0:
            self.idx = i

    @property
    def phase(self) -> float:
        """Gait phase in [0, 1), 0 = paretic initial contact (same convention as the reference)."""
        return ((self.idx - self.stance_start[0]) / len(self.cycle)) % 1.0


# ---------------------------------------------------------------------------
# 2b. biologically based left/right coupling: commissural interneuron pathways
# ---------------------------------------------------------------------------
@dataclass
class CommissuralWeights:
    """Crossed (commissural) pathways between the two legs' rhythm generators, after the
    mouse spinal cord models of Danner et al. 2016 (J Physiol 594:6947), Danner et al. 2017
    (eLife 6:e31050) and Rybak et al. 2024 (eLife 13:RP98841). Each pathway starts at one leg's
    flexor (F) or extensor (E) half-centre and ends on the OTHER leg's flexor half-centre:

        V0D   F -> (inhibitory CIN)                      -| other F   alternation
        V0V   F -> (excitatory CIN V0V) -> (Ini)         -| other F   alternation, 2-neuron delay
        V3    F -> (excitatory CIN)                      -> other F   synchronisation
        V3E   E + hip feedback -> (V3) -> (InE)          -| other F   keeps the other leg in
                                                                    swing / stance until this
                                                                    leg's stance is far enough on

    Sensory feedback (only while the foot is on the ground), as in Rybak et al. 2024 and
    Ekeberg & Pearson 2005:
        hip    SF-E1, hip-flexor stretch: how far the thigh is extended behind the body,
               max(0, -thigh - hip_thr) (rad). Excites the same leg's F (starts swing) and
               drives V3E (holds the other leg's F off).
        load   SF-E2, Ib load: vertical ground force / body weight. Excites the same leg's E and
               inhibits its F (a loaded leg cannot start swing).

    gain_p / gain_n scale every crossed input arriving at the paretic / non-paretic side, and
    fb_p scales the paretic leg's sensory feedback: hooks for modelling a stroke-affected side.
    """
    v0d: float = 0.3
    v0v: float = 0.3
    v3: float = 0.0
    v3e: float = 0.0
    gain_p: float = 1.0
    gain_n: float = 1.0
    g_hip: float = 0.0
    hip_thr: float = 0.2
    g_load: float = 0.0
    fb_p: float = 1.0


class CommissuralNetwork(MatsuokaNetwork):
    """Two-level CPG with biologically based left/right coupling.

    Each leg has its own rhythm generator (the dissertation's Matsuoka flexor/extensor
    half-centres, mutual inhibition w_fe standing in for the InF/InE interneurons, adaptation
    standing in for the slow NaP current of the Rybak models). The legs talk only through the
    commissural interneurons in CommissuralWeights, which are first-order rate neurons with
    the same fast time constant as the half-centres (tau1). Interneuron state x per leg
    (the side the interneuron ends on): [V0V, Ini, InE].
    """
    N_X = 3

    def __init__(self, p: MatsuokaParams | None = None, weights: CommissuralWeights | None = None,
                 period: float | None = None):
        self.cw = weights or CommissuralWeights()
        self.gain = np.array([self.cw.gain_p, self.cw.gain_n])
        super().__init__(p, w_lr=0.0, period=period)

    def natural_period(self) -> float:
        self.x = np.zeros((2, 3))
        return super().natural_period()

    def _euler(self, s_extra) -> None:
        p, w, y = self.base, self.cw, self.y
        yo = y[::-1]                                 # the other leg's [F, E]
        sf1, sf2 = self.feedback[:, 0], self.feedback[:, 1]
        x = self.x
        # interneurons on side i, driven by the other leg (and its hip feedback for V3E)
        dx = np.stack([yo[:, 0] - x[:, 0],                                  # V0V <- other F
                       np.maximum(x[:, 0], 0) - x[:, 1],                    # Ini <- V0V
                       yo[:, 1] + sf1[::-1] - x[:, 2]], axis=1) / self.tau1  # InE <- V3 <- other E, hip
        crossed_f = (-w.v0d * yo[:, 0] - w.v0v * np.maximum(x[:, 1], 0) + w.v3 * yo[:, 0]
                     - w.v3e * np.maximum(x[:, 2], 0)) * self.gain
        inp = np.zeros((2, 2))
        inp[:, 0] = crossed_f + w.g_hip * sf1 - w.g_load * sf2
        inp[:, 1] = w.g_load * sf2
        du = (-self.u - p.w_fe * y[:, ::-1] - p.beta * self.v + p.s + inp + s_extra) / self.tau1
        dv = (y - self.v) / self.tau2
        self.u = self.u + H * du
        self.v = self.v + H * dv
        self.x = x + H * dx

    def _advance(self, n: int, s_extra, record: list | None = None) -> None:
        """Same equations as _euler in plain floats (see MatsuokaNetwork._advance)."""
        p, w = self.base, self.cw
        t1, t2 = self.tau1, self.tau2
        u, v, x, sf = self.u.tolist(), self.v.tolist(), self.x.tolist(), self.feedback.tolist()
        ext = np.broadcast_to(np.asarray(s_extra, float), (2, 2)).tolist()
        g = self.gain.tolist()
        for _ in range(n):
            y = [[max(a, 0.0) for a in row] for row in u]
            nu, nv, nx = [], [], []
            for i in (0, 1):
                (uf, ue), (vf, ve), (x0, x1, x2), (yf, ye) = u[i], v[i], x[i], y[i]
                of, oe = y[1 - i]
                sf1, sf2 = sf[i]
                crossed = (-w.v0d * of - w.v0v * max(x1, 0.0) + w.v3 * of - w.v3e * max(x2, 0.0)) * g[i]
                in_f = crossed + w.g_hip * sf1 - w.g_load * sf2
                in_e = w.g_load * sf2
                nu.append([uf + H * ((-uf - p.w_fe * ye - p.beta * vf + p.s + in_f + ext[i][0]) / t1),
                           ue + H * ((-ue - p.w_fe * yf - p.beta * ve + p.s + in_e + ext[i][1]) / t1)])
                nv.append([vf + H * ((yf - vf) / t2), ve + H * ((ye - ve) / t2)])
                nx.append([x0 + H * ((of - x0) / t1), x1 + H * ((max(x0, 0.0) - x1) / t1),
                           x2 + H * ((oe + sf[1 - i][0] - x2) / t1)])
            u, v, x = nu, nv, nx
            if record is not None:
                record.append(max(u[0][0], 0.0) - max(u[0][1], 0.0))
        self.u, self.v, self.x = np.array(u), np.array(v), np.array(x)

    def set_feedback(self, hip_ext: np.ndarray, load: np.ndarray) -> None:
        """Sensory input per leg [P, N]: hip extension (rad behind vertical) and load (body weights)."""
        w = self.cw
        sf1 = np.maximum(0.0, np.asarray(hip_ext, float) - w.hip_thr)
        sf2 = np.clip(np.asarray(load, float), 0.0, 1.5)
        scale = np.array([w.fb_p, 1.0])
        self.feedback = np.stack([sf1 * scale, sf2 * scale], axis=1)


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
    w_n_to_p: float | None = None  # optional asymmetric coupling: inhibition onto the paretic leg
    w_p_to_n: float | None = None  # ...and onto the non-paretic leg (None = use w_lr)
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
    reset_mode: str = "both"   # "both": reset the whole network; "leg": only the landing leg
    # left/right coupling design: "matsuoka" = same-type inhibition w_lr (Phase 2 baseline),
    # "commissural" = V0D / V0V / V3 / V3E crossed pathways + hip and load feedback (see
    # CommissuralWeights for what each weight does)
    coupling: str = "matsuoka"
    v0d: float = 0.3
    v0v: float = 0.3
    v3: float = 0.0
    v3e: float = 0.0
    gain_p: float = 1.0
    gain_n: float = 1.0
    g_hip: float = 0.0
    hip_thr: float = 0.2
    g_load: float = 0.0
    fb_p: float = 1.0
    drive_noise: float = 0.0   # sd of random tonic drive added to each leg's neurons (neural noise)
    # knee yield (loading response): when a stance foot carries more than yield_load body
    # weights, the knee target flexes by yield_gain rad per extra body weight, then relaxes
    # back with time constant yield_decay s. 0 = off (the Phase 2 gait).
    yield_gain: float = 0.0
    yield_load: float = 1.0
    yield_decay: float = 0.15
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
        return type(self)(**d)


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
        self.net = make_network(p)
        self.commissural = p.coupling == "commissural"
        self.per_leg = p.reset_mode == "leg" or self.commissural
        self.swing = np.array([True, False])
        self.target = np.zeros(6)        # joint targets; hip entries are thigh angles from vertical
        self.blend_w = np.zeros(2)       # early -> late hand-over weight per leg
        self.n_resets = 0
        self.waited = 0.0
        self._pid = None
        self.knee_yield = np.zeros(2)

    # --- start of an episode ---------------------------------------------------------
    def reset(self, phase0: float = 0.0) -> None:
        self.net.reset_to_index(self.net.swing_start[0])   # start of the paretic swing
        self.swing = self.net.net > 0
        self._kick = None
        self.n_resets = 0
        self.waited = 0.0
        self._pid = None
        self.knee_yield = np.zeros(2)

    def initial_pose(self) -> tuple[np.ndarray, float]:
        """Joint angles and forward speed that match the oscillator's starting state:
        paretic leg at toe-off (behind), non-paretic leg just landed (in front)."""
        p = self.p
        return np.array([-0.2, p.knee_st, p.ank_st, 0.3, p.knee_st, p.ank_st]), p.v0

    @property
    def phase(self) -> float:
        return self.net.phase

    def kick(self, leg: int, cycles: float) -> None:
        """Perturb the rhythm: move one leg's oscillator `cycles` of a cycle ahead (a phase
        error between the legs that the coupling has to remove). Applied at the next command."""
        self._kick = (leg, cycles)

    def swing_progress(self, leg: int) -> float:
        return self.net.swing_progress(leg, self.per_leg)

    def stance_progress(self, leg: int) -> float:
        n = len(self.net.cycle)
        idx = self.net.leg_idx[leg] if self.per_leg else self.net.idx
        return ((idx - self.net.stance_start[leg]) % n) / (n - self.net.swing_len[leg])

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
        if self.commissural:
            pitch = env.data.qpos[2]
            thigh = np.array([env.data.qpos[3] - pitch, env.data.qpos[6] - pitch])  # + = forward
            mg = env.mass * 9.81
            load = np.array([env.foot_grf("P")[2], env.foot_grf("N")[2]]) / mg
            net.set_feedback(np.where(contact, -thigh, 0.0), np.where(contact, load, 0.0))
        if self._kick is not None:
            leg, c = self._kick
            self._kick = None
            net.update_leg_index()
            net.reset_leg_to_index(leg, net.leg_idx[leg] + int(round(c * len(net.cycle))))
        hold = any(before[i] and not contact[i] and self.swing_progress(i) > 0.97 for i in (0, 1))
        if hold and self.waited < p.wait_touchdown:
            self.waited += env.dt
        else:
            noise = 0.0
            if p.drive_noise > 0:
                noise = np.repeat(env.np_random.normal(0.0, p.drive_noise, 2)[:, None], 2, axis=1)
            net.step(env.dt, noise)
            self.waited = 0.0 if not hold else self.waited
        if self.per_leg:
            net.update_leg_index()
        sw = net.net > 0

        # Phase reset at touchdown of the swing foot (late enough in swing).
        if p.phase_reset:
            for i in (0, 1):
                if sw[i] and contact[i] and self.swing_progress(i) > p.min_swing:
                    if self.per_leg:
                        net.reset_leg_to_index(i, net.stance_start[i])
                    else:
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
                self.blend_w[i], tgt[a], tgt[a + 1], tgt[a + 2] = swing_targets(p, self.swing_progress(i))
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
        if self.p.yield_gain > 0:
            self._update_knee_yield(env)
        for i in (0, 1):
            a = 3 * i
            err[a + 1] = self.target[a + 1] + self.knee_yield[i] - q[a + 1]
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


    def _update_knee_yield(self, env) -> None:
        """Loading-response reflex (1 kHz): a stance knee gives way in proportion to how much
        the foot load exceeds yield_load body weights, like the eccentric quadriceps action
        that flexes the human knee ~15 deg just after heel strike, then re-extends."""
        p, h = self.p, env.model.opt.timestep
        decay = np.exp(-h / max(1e-3, p.yield_decay))
        mg = env.mass * 9.81
        for i, leg in enumerate("PN"):
            if self.swing[i]:
                self.knee_yield[i] = 0.0
                continue
            excess = max(0.0, env.foot_grf(leg)[2] / mg - p.yield_load)
            self.knee_yield[i] = max(self.knee_yield[i] * decay, p.yield_gain * excess)


_NETWORK_CACHE: dict = {}


def make_network(p: CPGWalkParams) -> MatsuokaNetwork:
    """The rhythm generator for a parameter set: Phase 2 Matsuoka coupling or commissural.
    Calibrating the period takes a moment, so calibrated networks are cached and copied."""
    import copy
    mp = MatsuokaParams(p.tau1, p.tau2, p.w_fe, p.beta, p.s)
    if p.coupling == "commissural":
        cw = CommissuralWeights(**{f.name: getattr(p, f.name) for f in fields(CommissuralWeights)})
        key = ("commissural", astuple(mp), astuple(cw), p.period)
        make = lambda: CommissuralNetwork(mp, cw, period=p.period)  # noqa: E731
    else:
        key = ("matsuoka", astuple(mp), p.w_lr, p.w_n_to_p, p.w_p_to_n, p.period)
        make = lambda: MatsuokaNetwork(mp, w_lr=p.w_lr, period=p.period,  # noqa: E731
                                  w_n_to_p=p.w_n_to_p, w_p_to_n=p.w_p_to_n)
    if key not in _NETWORK_CACHE:
        if len(_NETWORK_CACHE) > 64:
            _NETWORK_CACHE.clear()
        _NETWORK_CACHE[key] = make()
    return copy.deepcopy(_NETWORK_CACHE[key])


def matsuoka_walker(reference=None, params: CPGWalkParams | str | Path | None = None) -> CPGWalker:
    if isinstance(params, (str, Path)):
        params = CPGWalkParams.load(params)
    return CPGWalker(reference, params)
