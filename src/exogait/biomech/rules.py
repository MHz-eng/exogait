"""Gait decisions taken from human biomechanics.

Each rule answers one question the controller (CPG, RL or exoskeleton) has to decide,
with plain inputs (loads in body weights, times in seconds, angles in rad) and no
simulator dependency, so cpg.py, an RL wrapper or a real exo can call it.

1. When may the trailing leg lift?          toe_off_allowed / ToeOffGate
   Humans keep both feet down for ~10 % of the stride after heel strike and lift the
   trailing foot only once the leading leg has taken the body weight (unloading of
   the trailing ankle extensors is a swing trigger; load on them holds stance:
   Duysens & Pearson 1980, Pearson 1995). Lifting at the moment of heel strike, as the
   touchdown phase reset did, leaves the body on a foot that is still bouncing.

2. How should the stance knee take the load?  knee_yield_step
   The knee lands nearly straight (~5 deg) and gives way to ~15-20 deg over the first
   ~15 % of the stride, then re-extends in mid-stance. The give is a spring-like
   response that starts with the first newton of load (quasi-stiffness ~3 Nm/rad/kg),
   not a reflex that switches on above 1 BW: normal walking loads only reach ~1.1-1.2 BW.

3. How should the foot arrive?               landing_ok
   Terminal swing decelerates the leg (hamstrings) so the heel arrives slowly with the
   knee nearly straight; impact is set by the arrival, not absorbed after it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BiomechRules:
    contact_bw: float = 0.02            # foot counts as loaded above 2 % body weight
    # 1. toe-off gate ---------------------------------------------------------------
    toeoff_lead_share: float = 0.8      # leading foot carries >= 80 % of the total load...
    toeoff_settle_s: float = 0.03       # ...continuously for 30 ms (so it is not bouncing)...
    toeoff_min_frac: float = 0.06       # ...and at least 6 % of a stride after its heel strike
    toeoff_max_frac: float = 0.25       # after 25 % of a stride, lift anyway (never stall)
    # 2. knee yield (weight acceptance) ------------------------------------------------
    yield_gain: float = 0.26            # rad of extra knee flexion per BW (15 deg at 1 BW)
    yield_load_bw: float = 0.0          # starts with the first load, no threshold
    yield_max: float = 0.35             # 20 deg cap
    yield_window_frac: float = 0.20     # yield may grow only in the first 20 % of the stride...
    yield_decay_s: float = 0.15         # ...then the knee re-extends (mid-stance)
    # 3. landing --------------------------------------------------------------------
    knee_at_contact_max: float = np.radians(10.0)
    heel_speed_max: float = 0.5         # m/s, design value


DEFAULT_RULES = BiomechRules()


def toe_off_allowed(lead_load_bw: float, trail_load_bw: float, lead_settled_s: float,
                    since_lead_contact_s: float, stride_time: float,
                    rules: BiomechRules = DEFAULT_RULES) -> tuple[bool, str]:
    """May the trailing leg start its swing now?

    lead_settled_s: how long the leading foot has continuously carried >= toeoff_lead_share
    of the load (the caller, or ToeOffGate, keeps that timer).
    Returns (allowed, reason) so the reason can be logged.
    """
    t = since_lead_contact_s / max(stride_time, 1e-6)
    if t >= rules.toeoff_max_frac:
        return True, "timeout"
    if t < rules.toeoff_min_frac:
        return False, "double support too short"
    total = lead_load_bw + trail_load_bw
    if total < rules.contact_bw or lead_load_bw / total < rules.toeoff_lead_share:
        return False, "leading leg not loaded"
    if lead_settled_s < rules.toeoff_settle_s:
        return False, "leading foot not settled"
    return True, "load transferred"


class ToeOffGate:
    """Stateful wrapper around toe_off_allowed for one controller loop.

    Call update(lead_load_bw, trail_load_bw, lead_in_contact, dt) every control or physics
    tick, with `lead` = the leg that most recently touched down; then allowed(stride_time).
    Call touchdown() when the leading foot strikes (the caller decides what counts as a
    real strike, e.g. after >= 0.1 s in the air).
    """

    def __init__(self, rules: BiomechRules = DEFAULT_RULES):
        self.rules = rules
        self.since_contact = np.inf
        self.settled = 0.0
        self.lead = trail = 0.0
        self.reason = ""

    def touchdown(self) -> None:
        self.since_contact = 0.0
        self.settled = 0.0

    def update(self, lead_load_bw: float, trail_load_bw: float, dt: float) -> None:
        self.lead, self.trail = lead_load_bw, trail_load_bw
        self.since_contact += dt
        total = lead_load_bw + trail_load_bw
        share = lead_load_bw / total if total > self.rules.contact_bw else 0.0
        self.settled = self.settled + dt if share >= self.rules.toeoff_lead_share else 0.0

    def allowed(self, stride_time: float) -> bool:
        ok, self.reason = toe_off_allowed(self.lead, self.trail, self.settled,
                                          self.since_contact, stride_time, self.rules)
        return ok


def knee_yield_step(prev_yield: float, load_bw: float, since_contact_s: float, dt: float,
                    stride_time: float, rules: BiomechRules = DEFAULT_RULES) -> float:
    """Extra stance-knee flexion target (rad) for one tick.

    In the weight-acceptance window the knee gives in proportion to the load (spring-like),
    holding its deepest point; afterwards it relaxes back with yield_decay_s. Set to 0 in swing.
    """
    decayed = prev_yield * np.exp(-dt / max(1e-3, rules.yield_decay_s))
    if since_contact_s > rules.yield_window_frac * stride_time:
        return float(decayed)
    want = min(rules.yield_max, rules.yield_gain * max(0.0, load_bw - rules.yield_load_bw))
    return float(max(decayed, want))


def landing_ok(knee_angle: float, heel_down_speed: float,
               rules: BiomechRules = DEFAULT_RULES) -> tuple[bool, str]:
    """Is the swing foot arriving the way a human foot does?"""
    if knee_angle > rules.knee_at_contact_max:
        return False, "knee too bent at contact"
    if heel_down_speed > rules.heel_speed_max:
        return False, "heel arriving too fast"
    return True, "ok"
