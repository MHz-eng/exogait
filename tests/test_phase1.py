"""Phase 1 checks: config, model files, environment switches, logging, plotting.

The config, model-file, logging and plotting tests run without MuJoCo.
The environment tests need MuJoCo and are skipped where it is not installed.
"""
import xml.dom.minidom as minidom

import numpy as np
import pandas as pd
import pytest

from exogait.sim import config as C
from exogait.sim.biped import biped_xml
from exogait.sim.episode_log import EpisodeRecorder
from exogait.sim.human import human_exo_xml
from exogait.sim.reference import get_reference


# --- 1. config -----------------------------------------------------------------
def test_timing_is_1khz_physics_50hz_control():
    assert C.DEFAULT.timestep == pytest.approx(0.001)
    assert 50 <= C.DEFAULT.control_hz <= 100
    assert C.DEFAULT.frame_skip == 20
    assert C.DEFAULT.max_steps == 1000


@pytest.mark.parametrize("hz", [20, 200, 60])   # out of range, out of range, not a whole number of 1 ms steps
def test_bad_control_rates_rejected(hz):
    with pytest.raises(ValueError):
        C.SimConfig(control_hz=hz)


def test_config_table_lists_everything():
    table = C.config_table()
    for text in ("1 ms", "50 Hz", "Friction", "Hip range", "Ankle exo peak torque"):
        assert text in table


def _model_dom(xml):
    dom = minidom.parseString(xml)
    joints = {j.getAttribute("name"): j for j in dom.getElementsByTagName("joint")}
    return dom, joints


@pytest.mark.parametrize("builder", ["stick", "human"])
def test_models_use_the_config(builder):
    body = get_reference(2).body
    xml = biped_xml(body) if builder == "stick" else human_exo_xml(body, exo=True)
    dom, joints = _model_dom(xml)
    opt = dom.getElementsByTagName("option")[0]
    assert float(opt.getAttribute("timestep")) == pytest.approx(C.PHYSICS_TIMESTEP)
    assert opt.getAttribute("integrator") == C.INTEGRATOR
    floor = [g for g in dom.getElementsByTagName("geom") if g.getAttribute("name") == "floor"][0]
    assert tuple(float(v) for v in floor.getAttribute("friction").split()) == C.FRICTION
    for side in ("P", "N"):
        for j in ("hip", "knee", "ankle"):
            lo, hi = (float(v) for v in joints[f"{side}_{j}"].getAttribute("range").split())
            assert (lo, hi) == C.JOINT_RANGE[j]
            assert float(joints[f"{side}_{j}"].getAttribute("damping")) == C.DAMPING[j]
    scale = body.mass / C.REFERENCE_MASS
    for p in dom.getElementsByTagName("position"):
        j = p.getAttribute("joint").split("_")[1]
        lim = float(p.getAttribute("forcerange").split()[1])
        assert lim == pytest.approx(C.TORQUE_LIMIT[j] * scale, abs=0.1)
    for m in dom.getElementsByTagName("motor"):
        j = m.getAttribute("joint").split("_")[1]
        assert float(m.getAttribute("gear")) == C.EXO_PEAK_TORQUE[j]


def test_weakness_scales_only_paretic_limits():
    body = get_reference(2).body
    dom, _ = _model_dom(human_exo_xml(body, exo=False, paretic_strength=0.4))
    lim = {p.getAttribute("joint"): float(p.getAttribute("forcerange").split()[1])
           for p in dom.getElementsByTagName("position")}
    assert lim["P_knee"] == pytest.approx(0.4 * lim["N_knee"], rel=0.01)


# --- 3. logging (synthetic data, no MuJoCo) ---------------------------------------
def _fake_episode(n=200, dt=0.02, mass=70.0, speed=1.0, stride=1.0):
    """Two legs alternating heel strikes every half stride, walking at `speed`."""
    rec = EpisodeRecorder()
    for i in range(n):
        t = (i + 1) * dt
        ph = (t / stride) % 1.0
        x = speed * t
        p_on, n_on = ph < 0.6, (ph >= 0.5) or (ph < 0.1)
        info = {"t": t, "phase": ph, "x": x, "torso_height": 0.9,
                "root": np.array([x, 0.0, 0.0]), "root_vel": np.array([speed, 0.0, 0.0]),
                "q": np.zeros(6), "q_ref": np.full(6, np.radians(2.0)), "q_target": np.zeros(6),
                "dq": np.zeros(6), "human_torque": np.ones(6), "exo_torque": np.array([10.0, 0, 0]),
                "grf_P": np.array([0, 0, 700.0 if p_on else 0]), "grf_N": np.array([0, 0, 600.0 if n_on else 0]),
                "P_contact": p_on, "N_contact": n_on,
                # paretic heel leads by 0.6 m at its strike, non-paretic by 0.4 m at its strike
                "heel_x_P": x + (0.3 if ph < 0.5 else -0.2), "heel_x_N": x + (0.2 if ph >= 0.5 else -0.3),
                "work_human_J": 1.0, "work_exo_J": 0.5, "fell": False, "mass_kg": mass}
        rec.add(info, reward=1.0, action=np.zeros(6))
    return rec


def test_summary_metrics():
    s = _fake_episode().summary(max_steps=200)
    assert not s["fell"]
    assert s["distance_m"] == pytest.approx(3.98, abs=0.01)
    assert s["rmse_P_hip_deg"] == pytest.approx(2.0)
    assert s["step_P_m"] == pytest.approx(0.6) and s["step_N_m"] == pytest.approx(0.4)
    assert s["step_asym_pct"] == pytest.approx(40.0)
    assert s["grf_asym_pct"] == pytest.approx(100 * 100 / 650)
    # CoT = (200 J + 100 J) / (70 kg * 9.81 * 3.98 m)
    assert s["cot_total"] == pytest.approx(300 / (70 * 9.81 * 3.98), rel=1e-3)
    assert s["exo_mean_abs_hip_Nm"] == pytest.approx(10.0)


def test_short_episode_counts_as_fall():
    assert _fake_episode(n=50).summary(max_steps=1000)["fell"]


def test_too_few_steps_gives_nan_not_huge_numbers():
    s = _fake_episode(n=40).summary(max_steps=1000)   # 0.8 s: under one valid step per leg
    assert np.isnan(s["step_asym_pct"]) and np.isnan(s["grf_asym_pct"])


def test_csv_files_written(tmp_path):
    rec = _fake_episode()
    rec.save(tmp_path, 0, extra={"name": "test"}, max_steps=200)
    rec.save(tmp_path, 1, extra={"name": "test"}, max_steps=200)
    ep = pd.read_csv(tmp_path / "episode_0000.csv")
    assert len(ep) == 200
    for col in ("q_P_knee_deg", "tau_N_ankle_Nm", "exo_hip_Nm", "grf_P_z_N", "work_human_J", "fell"):
        assert col in ep.columns
    summary = pd.read_csv(tmp_path / "summary.csv")
    assert list(summary.episode) == [0, 1]
    assert "cot_total" in summary.columns


# --- 3b. plotting ---------------------------------------------------------------
def test_plot_episode(tmp_path):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "plot_episode", Path(__file__).parents[1] / "experiments" / "plot_episode.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rec = _fake_episode()
    rec.save(tmp_path, 0, max_steps=200)
    out = mod.plot_episode(tmp_path / "episode_0000.csv")
    assert out.exists() and out.stat().st_size > 10_000


# --- 2. environment (needs MuJoCo) ------------------------------------------------
def _env(**kw):
    pytest.importorskip("mujoco")
    from exogait.sim.env import ExoGaitEnv
    return ExoGaitEnv(subject=2, **kw)


def test_env_uses_config_timing():
    env = _env()
    assert env.model.opt.timestep == pytest.approx(0.001)
    assert env.frame_skip == 20 and env.dt == pytest.approx(0.02)
    env.reset(seed=0, options={"phase0": 0.0})
    env.step(np.zeros(6, dtype=np.float32))
    assert env.data.time == pytest.approx(0.02)


def test_controller_switch():
    a = np.ones(6, dtype=np.float32) * 0.5
    states = {}
    for mode in ("rl", "cpg", "hybrid"):
        env = _env(controller=mode)
        env.reset(seed=0, options={"phase0": 0.2})
        _, _, _, _, info = env.step(a)
        states[mode] = info["q_target"]
    ref = _env().ref.at_phase((0.2 + 0.02 / _env().ref.stride_time) % 1)
    np.testing.assert_allclose(states["cpg"], ref, atol=1e-9)           # cpg ignores the action
    np.testing.assert_allclose(states["rl"], ref + 0.25, atol=1e-9)    # rl adds the residual
    np.testing.assert_allclose(states["hybrid"], states["rl"], atol=1e-9)  # same until the CPG exists


def test_bad_switches_rejected():
    with pytest.raises(ValueError):
        _env(controller="magic")
    with pytest.raises(ValueError):
        _env(terrain="stairs")
    with pytest.raises(ValueError):      # terrain needs the 3D body
        _env(terrain="slope")


def test_standing_grf_equals_body_weight():
    env = _env()
    env.reset(seed=0, options={"phase0": 0.0})
    env.data.qpos[3:] = 0.0                       # straight legs
    env.data.qvel[:] = 0.0
    import mujoco as mj
    mj.mj_forward(env.model, env.data)
    lowest = min(env.data.site_xpos[s][2] for s in env._sites)
    env.data.qpos[1] -= lowest
    totals = []
    for _ in range(15):                           # 0.3 s holding a straight-leg stance
        env.data.ctrl[:6] = 0.0
        for _ in range(env.frame_skip):
            mj.mj_step(env.model, env.data)
        totals.append(env.foot_grf("P")[2] + env.foot_grf("N")[2])
    weight = env.mass * 9.81
    assert np.mean(totals[5:]) == pytest.approx(weight, rel=0.15)


def test_logging_wrapper_with_env(tmp_path):
    from exogait.sim.config import SimConfig
    from exogait.sim.episode_log import LoggingWrapper
    env = LoggingWrapper(_env(controller="cpg", config=SimConfig(episode_seconds=0.6)), tmp_path)
    env.reset(seed=0, options={"phase0": 0.0})
    done = False
    while not done:
        _, _, term, trunc, info = env.step(np.zeros(6, dtype=np.float32))
        done = term or trunc
    assert "episode_summary" in info
    ep = pd.read_csv(tmp_path / "episode_0000.csv")
    assert 1 <= len(ep) <= 30
    assert (ep.grf_P_z_N + ep.grf_N_z_N).max() > 0      # the feet touched the floor


def test_video_frame():
    env = _env(model="human", exo="pid", paretic_strength=0.4, mirror=True, render_mode="rgb_array")
    env.reset(seed=0, options={"phase0": 0.0})
    env.step(np.zeros(6, dtype=np.float32))
    try:
        frame = env.render()
    except Exception as e:  # no OpenGL context on this machine
        pytest.skip(f"offscreen rendering unavailable: {e}")
    assert frame.shape == (480, 640, 3) and frame.std() > 1
    env.close()
