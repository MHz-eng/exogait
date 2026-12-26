"""The human-like CPG walker (control/cpg3d.py) and the 1 kHz measurements it is judged by."""
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("gymnasium")

from exogait.biomech import TraceRecorder, all_bands, assess_trace, stride_curves  # noqa: E402
from exogait.control.cpg import CommissuralWeights, CommissuralNetwork, MatsuokaNetwork  # noqa: E402
from exogait.control.cpg3d import HumanCPGParams, load_walk_params  # noqa: E402
from exogait.sim.config import SimConfig  # noqa: E402
from exogait.sim.env import ExoGaitEnv  # noqa: E402

PARAMS = Path(__file__).resolve().parents[1] / "results" / "phase2" / "cpg3d_params.json"


def _env(seconds=10.0, **change):
    p = load_walk_params(PARAMS).replace(**change)
    return ExoGaitEnv(subject=2, controller="cpg", rhythm="human", dims=3, rhythm_kwargs={"params": p},
                      config=SimConfig(episode_seconds=seconds))


def _walk(env, seed=0):
    env.reset(seed=seed)
    while True:
        _, _, term, trunc, info = env.step(np.zeros(12))
        if term or trunc:
            return term, info


@pytest.fixture(scope="module")
def walked():
    env = _env(12.0)
    rec = TraceRecorder(env)
    fell, info = _walk(env)
    return env, rec.trace(), fell, info


def test_fast_network_step_matches_the_equations():
    """The plain-float loop is the same oscillator as the readable numpy version."""
    rng = np.random.default_rng(0)
    for make in (lambda: MatsuokaNetwork(w_lr=0.7, period=1.1),
                 lambda: CommissuralNetwork(weights=CommissuralWeights(v3=0.1, v3e=0.2, g_hip=0.3, g_load=0.2), period=1.1)):
        a, b = make(), make()
        s = rng.normal(0, 0.1, (2, 2))
        for net in (a, b):
            net.feedback = np.array([[0.1, 0.8], [0.0, 0.2]])
        a._advance(500, s)
        for _ in range(500):
            b._euler(s)
        assert np.allclose(a.u, b.u, atol=1e-12) and np.allclose(a.v, b.v, atol=1e-12)
        assert np.allclose(a.x, b.x, atol=1e-12)


def test_walks_in_3d_without_falling(walked):
    env, tr, fell, info = walked
    assert not fell, f"fell at {info['t']:.1f} s"
    assert info["x"] / info["t"] > 0.5
    assert abs(info["yaw"]) < 0.3                         # keeps its heading
    m = assess_trace(tr)
    assert m["stride_time_s"] == pytest.approx(env.rhythm.net.period, rel=0.1)   # steps at the CPG's rhythm


def test_gait_is_human_like_where_the_2d_walker_was_not(walked):
    """The bands the re-tune was for, with a little margin for other machines."""
    m = assess_trace(walked[1])
    assert m["knee_at_contact_deg"] < 20                  # the 2D walker landed on ~46 deg
    assert m["ankle_pf_peak_deg"] < 0                     # it never got below +10 deg
    assert m["flight_pct"] < 0.5 and m["rebounds_per_stride"] < 0.1
    assert 14 < m["double_support_pct"] < 32
    assert m["min_foot_gap_cm"] > 0                       # the feet never cross
    assert np.isfinite(stride_curves(walked[1])["knee"]).all()


def test_phase_order_and_load_gate():
    """Every swing is preceded by pre-swing or a lifted foot, and never both legs swing."""
    env = _env(6.0)
    env.reset(seed=1)
    w = env.rhythm
    saw_preswing = False
    for _ in range(300):
        _, _, term, _, _ = env.step(np.zeros(12))
        assert not term
        assert not (w.swing[0] and w.swing[1])
        saw_preswing |= any(w.preswing_on)
        for i in (0, 1):
            assert not (w.swing[i] and w.preswing_on[i])
            assert 0 <= w.knee_yield[i] <= w.rules.yield_max + 1e-9
    assert saw_preswing


def test_foot_is_aimed_outside_the_extrapolated_com():
    env = _env(4.0)
    env.reset(seed=0)
    for _ in range(100):
        env.step(np.zeros(12))
    w = env.rhythm
    i = 0 if w.swing[0] else 1
    s = 1 if i == 0 else -1
    q0 = w._lateral_targets(env, i)[0]
    env.data.qvel[env.ix["y"]] += 0.15 * s                # body now drifts towards the swing side...
    assert w._lateral_targets(env, i)[0] > q0             # ...so the foot goes further out


def test_every_band_is_measured(walked):
    m = assess_trace(walked[1])
    missing = [k for k in all_bands() if not np.isfinite(m.get(k, np.nan))]
    assert not missing


def test_params_file_kinds(tmp_path):
    f = tmp_path / "p.json"
    HumanCPGParams(preswing=0.17).save(f)
    p = load_walk_params(f)
    assert isinstance(p, HumanCPGParams) and p.preswing == 0.17
    old = load_walk_params(PARAMS.with_name("cpg_params.json"))
    assert not isinstance(old, HumanCPGParams)


def test_trunk_is_held_upright(walked):
    """A walker may not lean on gravity for propulsion: the first tuning held 15 deg without a band for it."""
    assert abs(assess_trace(walked[1])["trunk_lean_deg"]) < 10


def test_parameters_scale_with_leg_length():
    p = HumanCPGParams(tuned_height=0.9, period=1.1, v0=1.0, b_lat=0.03)
    q = p.for_body(0.9 * 1.21)
    assert q.period == pytest.approx(1.21) and q.v0 == pytest.approx(1.1) and q.b_lat == pytest.approx(0.0363)
    # equal Froude number: v^2 / leg length
    assert q.v0 ** 2 / 1.21 == pytest.approx(p.v0 ** 2)
    assert p.for_body(0.9) == p
    assert HumanCPGParams().for_body(1.1) == HumanCPGParams()      # tuned_height 0 = no scaling
