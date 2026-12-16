"""Phase 2 tests: Matsuoka oscillator, coupled network, joint PID, and CPG-only walking."""
import numpy as np
import pytest

from exogait.control.cpg import (CPGWalker, CPGWalkParams, JointPID, MatsuokaNetwork,
                                 MatsuokaOscillator, MatsuokaParams, measure_period, smoothstep,
                                 swing_targets)


def test_dissertation_oscillator_oscillates():
    osc = MatsuokaOscillator()     # tau1 0.18, tau2 0.72, w_fe 2.5, beta 2.5, s 1 (controller_sim.m)
    sig = np.array([osc.step(0.001) for _ in range(12000)])
    period = measure_period(sig[6000:], 0.001)
    assert period == pytest.approx(2.36, abs=0.05)
    assert 0.4 < sig[6000:].max() < 0.7 and sig[6000:].min() < -0.4


def test_oscillator_flat_without_drive():
    osc = MatsuokaOscillator(MatsuokaParams(s=0.0))
    sig = np.array([osc.step(0.001) for _ in range(5000)])
    assert np.abs(sig[-1000:]).max() < 1e-3


@pytest.mark.parametrize("u0", [[[0.5, -0.5], [-0.5, 0.5]], [[0.5, -0.5], [0.45, -0.5]], [[0.1, 0.0], [0.2, 0.1]]])
def test_network_settles_in_anti_phase(u0):
    net = MatsuokaNetwork(period=1.0)
    net.u, net.v = np.array(u0, float), np.zeros((2, 2))
    rec = []
    for _ in range(20000):
        net._euler(0.0)
        rec.append(net.net.copy())
    rec = np.array(rec[10000:])
    assert np.corrcoef(rec.T)[0, 1] < -0.95


@pytest.mark.parametrize("period", [0.8, 1.0, 1.3])
def test_network_calibrated_period(period):
    net = MatsuokaNetwork(period=period)
    assert net.period == pytest.approx(period, rel=0.02)
    # The stance of each leg starts about half a cycle apart.
    n = len(net.cycle)
    gap = (net.stance_start[0] - net.stance_start[1]) % n / n
    assert gap == pytest.approx(0.5, abs=0.05)


def test_phase_reset_and_phase():
    net = MatsuokaNetwork(period=1.0)
    net.reset_to_index(net.stance_start[0])
    assert net.phase == pytest.approx(0.0, abs=1e-9)        # 0 = paretic initial contact
    assert net.net[0] < 0 < net.net[1]                       # P in stance, N in swing
    net.step(0.25)
    assert net.phase == pytest.approx(0.25, abs=0.01)


def test_swing_progress_runs_through_the_burst():
    net = MatsuokaNetwork(period=1.0)
    net.reset_to_index(net.swing_start[0])
    assert net.net[0] > 0 and net.swing_progress(0) == pytest.approx(0.0)
    net.step(0.25)
    assert net.swing_progress(0) == pytest.approx(0.25 / (net.swing_len[0] * 0.001), abs=0.02)
    assert sum(net.swing_len) == pytest.approx(len(net.cycle), rel=0.02)   # each leg swings ~half


def test_pattern_formation():
    p = CPGWalkParams()
    w0, hip0, knee0, ank0 = swing_targets(p, 0.0)
    w1, hip1, knee1, ank1 = swing_targets(p, 1.0)
    assert (w0, hip0, knee0, ank0) == (0.0, p.hip_early, p.knee_early, p.ank_early)
    assert w1 == 1.0 and hip1 == pytest.approx(p.hip_late) and knee1 == pytest.approx(p.knee_late)
    assert smoothstep(-1) == 0 and smoothstep(0.5) == 0.5 and smoothstep(2) == 1


def test_params_roundtrip(tmp_path):
    p = CPGWalkParams(period=0.95, cd=1.1, hip_early=0.4)
    p.save(tmp_path / "p.json")
    q = CPGWalkParams.load(tmp_path / "p.json")
    assert q == p
    assert p.replace(period=1.2).period == 1.2 and p.period == 0.95


def test_joint_pid():
    pid = JointPID(np.full(6, 100.0), np.full(6, 10.0), np.full(6, 5.0), i_max=0.1)
    tau = pid(np.full(6, 0.1), np.zeros(6), 0.001)
    assert np.allclose(tau, 100 * 0.1 + 10 * 0.1 * 0.001)
    for _ in range(10000):
        pid(np.full(6, 1.0), np.zeros(6), 0.001)
    assert np.all(pid.integral <= 0.1)                      # anti-windup
    tau = pid(np.zeros(6), np.full(6, 2.0), 0.001)
    assert np.allclose(tau, 10 * 0.1 - 5 * 2.0)             # derivative on measurement
    pid.reset([True, False, False, False, False, False])
    assert pid.integral[0] == 0 and pid.integral[1] > 0


def test_walker_initial_pose_matches_oscillator():
    w = CPGWalker()
    w.reset()
    q, v0 = w.initial_pose()
    assert q.shape == (6,) and v0 > 0
    assert w.swing[0] and not w.swing[1]                    # starts at the paretic swing
    assert q[0] < q[3]                                      # swinging thigh behind the stance one


# --- with MuJoCo -------------------------------------------------------------
def _env(**kw):
    pytest.importorskip("mujoco")
    pytest.importorskip("gymnasium")
    from exogait.sim.config import SimConfig
    from exogait.sim.env import ExoGaitEnv
    return ExoGaitEnv(subject=2, controller="cpg", rhythm="matsuoka",
                      config=SimConfig(episode_seconds=kw.pop("seconds", 20.0)), **kw)


def test_cpg_env_checker_and_torque_mode():
    from gymnasium.utils.env_checker import check_env
    env = _env()
    check_env(env, skip_render_check=True)
    assert env.torque_mode
    assert np.allclose(env.model.actuator_biasprm[:6], 0)     # servos turned into torque motors
    assert np.allclose(env.model.actuator_ctrlrange[:6], env.model.actuator_forcerange[:6])
    _, _, _, _, info = env.step(np.zeros(6))
    assert "cpg_net" in info and 0 <= info["phase"] < 1


def test_cpg_walks_on_flat_ground():
    env = _env(seconds=10.0)
    env.reset(seed=0)
    x0 = env.data.qpos[0]
    onsets, was = [], True
    while True:
        _, _, term, trunc, info = env.step(np.zeros(6))
        if info["swing"][0] and not was:
            onsets.append(info["t"])
        was = bool(info["swing"][0])
        if term or trunc:
            break
    assert not term, f"fell at t = {info['t']:.2f} s"
    assert info["x"] - x0 > 3.0                               # > 0.3 m/s on average
    # The body steps at the CPG's rhythm: one paretic swing per CPG period.
    period = env.rhythm.net.period
    assert np.mean(np.diff(onsets)) == pytest.approx(period, rel=0.1)


def test_push_changes_forward_speed():
    speeds = []
    for force in (0.0, 300.0):
        env = _env(seconds=2.0)
        env.reset(seed=0)
        env.push(force, duration=0.1)
        for _ in range(5):          # 0.1 s
            env.step(np.zeros(6))
        speeds.append(env.data.qvel[0])
    assert env._push_steps == 0
    assert speeds[1] > speeds[0] + 0.2    # 30 N s on ~68 kg is ~0.44 m/s


# --- left/right coupling extension ------------------------------------------------------
from exogait.control.cpg import CommissuralNetwork, CommissuralWeights, MatsuokaParams  # noqa: E402


def _settle_corr(net, cycles=25):
    net.reset_to_index(0)
    net.u[1], net.v[1], net.x[1] = net.u[0] + 0.01, net.v[0].copy(), net.x[0].copy()   # start in phase
    out = []
    for _ in range(int(cycles * net.period / 0.02)):
        net.step(0.02)
        out.append(net.net.copy())
    out = np.array(out[len(out) * 2 // 3:])
    return np.corrcoef(out.T)[0, 1]


def test_commissural_v0_pathways_make_the_legs_alternate():
    net = CommissuralNetwork(MatsuokaParams(), CommissuralWeights(v0d=0.3, v0v=0.3), period=1.1)
    assert net.period == pytest.approx(1.1, abs=0.01)
    assert _settle_corr(net) < -0.5


def test_commissural_v3_alone_makes_the_legs_move_together():
    net = CommissuralNetwork(MatsuokaParams(), CommissuralWeights(v0d=0, v0v=0, v3=0.3), period=1.1)
    assert _settle_corr(net) > 0.9


def test_per_leg_reset_and_desync():
    net = MatsuokaNetwork(w_lr=0.5, period=1.1)
    net.reset_to_index(0)
    net.update_leg_index()
    assert abs(net.desync()) < 0.01
    n = len(net.cycle)
    net.reset_leg_to_index(1, n // 4)
    net.update_leg_index()
    assert net.desync() == pytest.approx(0.25, abs=0.02)
    for _ in range(int(10 * 1.1 / 0.02)):     # the coupling pulls it back into anti-phase
        net.step(0.02)
    net.update_leg_index()
    assert abs(net.desync()) < 0.05


def test_asymmetric_coupling_weights():
    net = MatsuokaNetwork(w_lr=0.5, period=1.1, w_n_to_p=0.2)
    assert list(net.w_into) == [0.2, 0.5]
    p = CPGWalkParams(coupling="commissural", gain_p=0.5, fb_p=0.5)
    from exogait.control.cpg import make_network
    cn = make_network(p)
    assert isinstance(cn, CommissuralNetwork) and list(cn.gain) == [0.5, 1.0]
    cn.set_feedback([0.5, 0.5], [1.0, 1.0])
    assert cn.feedback[0, 1] == pytest.approx(0.5) and cn.feedback[1, 1] == pytest.approx(1.0)


def test_commissural_walker_runs():
    from exogait.sim.config import SimConfig
    from exogait.sim.env import ExoGaitEnv
    p = CPGWalkParams.load("results/phase2/cpg_params.json").replace(coupling="commissural")
    env = ExoGaitEnv(subject=2, controller="cpg", rhythm="matsuoka", rhythm_kwargs={"params": p},
                     config=SimConfig(episode_seconds=3.0))
    env.reset(seed=0)
    env.rhythm.kick(1, 0.25)
    for _ in range(100):
        _, _, term, trunc, _ = env.step(np.zeros(6))
        if term or trunc:
            break
    assert env.rhythm.per_leg and env.rhythm.n_resets >= 0
