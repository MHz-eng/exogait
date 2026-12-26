"""The 3D body and environment (dims=3)."""
import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("gymnasium")

from exogait.sim.biped3d import HIP_SPACING, biped3d_xml  # noqa: E402
from exogait.sim.config import SimConfig  # noqa: E402
from exogait.sim.env import ExoGaitEnv  # noqa: E402
from exogait.sim.reference import get_reference  # noqa: E402


def _env(**kw):
    kw.setdefault("controller", "rl_only")
    return ExoGaitEnv(subject=2, dims=3, config=SimConfig(episode_seconds=kw.pop("seconds", 5.0)), **kw)


def _mirror(env, x):
    """Mirror image of a qpos/qvel vector: swap the legs, flip y, yaw and roll."""
    out = x.copy()
    for k in ("y", "yaw", "roll"):
        out[env.ix[k]] *= -1
    j = env.qj
    swap = np.r_[3:6, 0:3, 9:12, 6:9]
    out[j] = x[j[swap]]
    return out


def test_model_mass_joints_and_symmetry():
    body = get_reference(2).body
    m = mujoco.MjModel.from_xml_string(biped3d_xml(body))
    assert (m.nq, m.nv, m.nu) == (18, 18, 12)
    assert m.body_subtreemass[1] == pytest.approx(body.mass, rel=1e-3)
    p, n = m.body("P_thigh").pos, m.body("N_thigh").pos
    assert p[1] == pytest.approx(-n[1]) and p[1] - n[1] == pytest.approx(HIP_SPACING * body.height, abs=1e-3)
    for part in ("thigh", "shank", "foot"):
        assert np.allclose(m.body(f"P_{part}").inertia, m.body(f"N_{part}").inertia)
    for a in range(12):
        name = m.actuator(a).name
        other = m.actuator(("N" if name[0] == "P" else "P") + name[1:]).id
        assert np.allclose(m.actuator_forcerange[a], m.actuator_forcerange[other])


def test_joint_signs():
    """+abduction moves the foot away from the midline, +rotation turns the toes in, +inversion
    lifts the inner edge of the sole, on both legs."""
    env = _env()
    for i, side in enumerate(("P", "N")):
        s = 1 if side == "P" else -1
        def pose(joint, angle):
            mujoco.mj_resetData(env.model, env.data)
            env.data.qpos[env.model.joint(f"{side}_{joint}").qposadr[0]] = angle
            mujoco.mj_forward(env.model, env.data)
            return {k: env.data.site_xpos[env.model.site(f"{side}_{k}").id].copy() for k in ("heel", "toe")}, \
                {k: env.data.geom_xpos[env.model.geom(f"{side}_{k}").id].copy() for k in ("toe_in", "toe_out")}
        s0, _ = pose("hip", 0.0)
        assert s * (pose("hip_abd", 0.2)[0]["heel"][1] - s0["heel"][1]) > 0.1
        assert s * (pose("hip_rot", 0.2)[0]["toe"][1] - s0["toe"][1]) < -0.02
        g = pose("ankle_inv", 0.2)[1]
        assert g["toe_in"][2] > g["toe_out"][2]
        assert pose("hip", 0.2)[0]["heel"][0] > s0["heel"][0]
        assert pose("knee", 0.2)[0]["heel"][0] < s0["heel"][0]


def test_env_api_and_info():
    from gymnasium.utils.env_checker import check_env
    env = _env()
    check_env(env, skip_render_check=True)
    assert env.n_act == 12 and env.observation_space.shape == (env.task.n_obs,)
    env.reset(seed=0)
    _, _, _, _, info = env.step(np.zeros(12))
    assert info["q"].shape == (6,) and info["q_lat"].shape == (6,)
    assert np.allclose(info["q"][1], env.data.qpos[env.model.joint("P_knee").qposadr[0]])


def test_standing_load_equals_body_weight():
    """Held upright by its servos the body rests on both feet, evenly, with GRF = weight."""
    env = _env(init_noise=0.0)
    env.reset(seed=0)
    env.data.qpos[:] = 0.0
    env.data.qvel[:] = 0.0
    env.data.ctrl[:] = 0.0
    loads = []
    for k in range(600):
        env.data.qpos[[env.ix["pitch"], env.ix["roll"]]] = 0.0   # hold the torso up; the legs carry it
        env.data.qvel[[env.ix["pitch"], env.ix["roll"], env.ix["x"], env.ix["y"]]] = 0.0
        mujoco.mj_step(env.model, env.data)
        if k > 400:
            loads.append([env.foot_grf("P")[2], env.foot_grf("N")[2]])
    p, n = np.mean(loads, axis=0)
    assert p + n == pytest.approx(env.mass * 9.81, rel=0.03)
    assert p == pytest.approx(n, rel=0.03)


def test_dynamics_are_left_right_symmetric():
    """Mirrored start + mirrored torques give the mirrored motion."""
    env = _env()
    rng = np.random.default_rng(0)
    q0, v0, u = rng.normal(0, 0.05, 18), rng.normal(0, 0.1, 18), rng.uniform(-0.2, 0.2, 12)
    ends = []
    for mirrored in (False, True):
        mujoco.mj_resetData(env.model, env.data)
        env.data.qpos[:] = _mirror(env, q0) if mirrored else q0
        env.data.qvel[:] = _mirror(env, v0) if mirrored else v0
        env.data.ctrl[:] = u[np.r_[3:6, 0:3, 9:12, 6:9]] if mirrored else u
        for _ in range(200):
            mujoco.mj_step(env.model, env.data)
        ends.append(env.data.qpos.copy())
    assert np.allclose(_mirror(env, ends[0]), ends[1], atol=1e-3)


def test_sideways_push_and_roll_fall():
    env = _env(init_noise=0.0)
    vy = []
    for f in (0.0, 200.0):
        env.reset(seed=0)
        env.push(0.0, 0.1, lateral=f)
        for _ in range(5):
            env.step(np.zeros(12))
        vy.append(env.data.qvel[env.ix["y"]])
    assert vy[1] > vy[0] + 0.1
    env.reset(seed=0)
    env.data.qpos[env.ix["roll"]] = 1.0
    assert env._fallen()


def test_legs_collide_with_each_other():
    env = _env()
    mujoco.mj_resetData(env.model, env.data)
    env.data.qpos[env.ix["z"]] = 0.5                       # lift the body: no ground contact
    for s in ("P", "N"):
        env.data.qpos[env.model.joint(f"{s}_hip_abd").qposadr[0]] = -0.15
    mujoco.mj_forward(env.model, env.data)
    assert env.data.ncon > 0
    assert not env._foot_contact("P")                      # leg contact is not ground contact


def test_substep_hook_and_2d_rejects_nothing_new():
    env = _env()
    env.reset(seed=0)
    seen = []
    env.substep_hook = lambda e: seen.append(e.data.time)
    env.step(np.zeros(12))
    assert len(seen) == env.frame_skip
    with pytest.raises(NotImplementedError):
        ExoGaitEnv(subject=2, dims=3, controller="rl")
