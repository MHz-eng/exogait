"""Biomechanics rules and gait assessment (no MuJoCo needed)."""
import numpy as np

from exogait.biomech import (HUMAN_WALKING, BiomechRules, ToeOffGate, assess_trace,
                             knee_yield_step, stroke_dataset_summary, toe_off_allowed)
from exogait.biomech.rules import landing_ok


def test_toe_off_gate_waits_for_load_transfer():
    r = BiomechRules()
    T = 1.0
    assert toe_off_allowed(1.0, 0.0, 0.05, 0.02, T, r) == (False, "double support too short")
    assert toe_off_allowed(0.3, 0.7, 0.05, 0.10, T, r)[1] == "leading leg not loaded"
    assert toe_off_allowed(0.9, 0.1, 0.01, 0.10, T, r)[1] == "leading foot not settled"
    assert toe_off_allowed(0.9, 0.1, 0.05, 0.10, T, r) == (True, "load transferred")
    assert toe_off_allowed(0.0, 1.0, 0.0, 0.30, T, r) == (True, "timeout")


def test_gate_settle_timer_resets_on_bounce():
    g = ToeOffGate()
    g.touchdown()
    for _ in range(40):
        g.update(1.0, 0.1, 0.001)
    assert g.settled > 0.03
    g.update(0.0, 0.1, 0.001)            # leading foot bounces off
    assert g.settled == 0.0


def test_knee_yield_is_spring_like_and_windowed():
    r = BiomechRules()
    y = 0.0
    for k in range(100):                 # 1 BW in the first 0.1 s of a 1 s stride
        y = knee_yield_step(y, 1.0, k * 0.001, 0.001, 1.0, r)
    assert np.isclose(y, r.yield_gain)   # ~15 deg at 1 BW, no threshold
    assert knee_yield_step(0.0, 5.0, 0.0, 0.001, 1.0, r) == r.yield_max
    late = knee_yield_step(y, 1.0, 0.5, 0.001, 1.0, r)   # mid-stance: only relaxes
    assert late < y


def test_landing_rule():
    assert landing_ok(np.radians(5), 0.2)[0]
    assert not landing_ok(np.radians(40), 0.2)[0]


def _synthetic_walk(T=1.1, seconds=12.0, flight=False):
    """Two feet, stance 60 %, double support 10 % + 10 %, loads ~1 BW."""
    t = np.arange(0, seconds, 0.001)
    ph = (t / T) % 1.0
    def load(p):
        x = np.where(p < 0.6, np.sin(np.pi * p / 0.6) * 0.2 + 0.9, 0.0)
        return x
    lp, ln = load(ph), load((ph + 0.5) % 1.0)
    if flight:
        gap = (ph % 0.5) < 0.03                      # both feet off just after each strike
        lp, ln = np.where(gap, 0.0, lp), np.where(gap, 0.0, ln)
    knee = lambda p: np.radians(np.where(p < 0.6, 5 + 13 * np.sin(np.pi * np.clip(p / 0.3, 0, 1)), 60 * np.sin(np.pi * (p - 0.6) / 0.4)))
    z = np.zeros_like(t)
    return {"t": t, "load_P": lp, "load_N": ln, "knee_P": knee(ph), "knee_N": knee((ph + 0.5) % 1),
            "thigh_P": np.radians(25 * np.cos(2 * np.pi * ph)), "thigh_N": np.radians(25 * np.cos(2 * np.pi * (ph + 0.5))),
            "ankle_P": np.radians(-15 * (ph > 0.5)), "ankle_N": np.radians(-15 * ((ph + 0.5) % 1 > 0.5)),
            "torso_height": 0.9 + 0.02 * np.cos(4 * np.pi * ph), "pitch": z}


def test_assess_human_like_walk_is_in_band():
    m = assess_trace(_synthetic_walk())
    assert m["flight_pct"] == 0.0
    assert m["rebounds_per_stride"] == 0.0
    assert HUMAN_WALKING["double_support_pct"].check(m["double_support_pct"]) == "ok"
    assert HUMAN_WALKING["contra_toe_off_pct"].check(m["contra_toe_off_pct"]) == "ok"
    assert HUMAN_WALKING["knee_at_contact_deg"].check(m["knee_at_contact_deg"]) == "ok"
    assert abs(m["stride_time_s"] - 1.1) < 0.01


def test_assess_flags_flight():
    m = assess_trace(_synthetic_walk(flight=True))
    assert m["flight_pct"] > 1.0
    assert HUMAN_WALKING["flight_pct"].check(m["flight_pct"]) == "high"


def test_stroke_dataset_summary():
    s = stroke_dataset_summary("data/references")
    assert s["n"] == 50
    assert 0.3 < s["mean"]["speed"] < 0.7
    assert s["mean"]["knee_at_contact_deg"] > 10      # stroke: lands on a bent knee
