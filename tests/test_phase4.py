"""Phase 4: the CPG + RL hybrid (sim/hybrid3d.py)."""
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("gymnasium")

from exogait.sim import hybrid3d as H  # noqa: E402
from exogait.sim.config import SimConfig  # noqa: E402
from exogait.sim.env import ExoGaitEnv  # noqa: E402

BASE = json.loads((Path(__file__).resolve().parents[1] / "results/phase2/cpg3d_params_matsuoka.json").read_text())


def _env(controller="hybrid", seconds=4.0, **kw):
    return ExoGaitEnv(subject=2, controller=controller, rhythm="human", dims=3, rhythm_kwargs={"params": BASE},
                      config=SimConfig(episode_seconds=seconds), **kw)


def _run(env, action, seed=0, steps=200):
    env.reset(seed=seed)
    out = []
    for _ in range(steps):
        _, _, term, trunc, _ = env.step(action)
        out.append(env.data.qpos.copy())
        if term or trunc:
            break
    return np.array(out)


def test_action_zero_is_exactly_the_cpg_walker():
    a = _run(_env("cpg"), np.zeros(12))
    b = _run(_env(), np.zeros(H.N_ACT))
    assert len(a) == 200 and np.array_equal(a, b)


@pytest.mark.parametrize("name", list(H.ACTIONS))
def test_every_action_changes_the_walk_and_freezing_stops_it(name):
    act = np.zeros(H.N_ACT)
    act[[i for i, (n, _) in enumerate(H._SLOTS) if n == name]] = 0.4
    plain = _run(_env(), np.zeros(H.N_ACT), steps=60)
    moved = _run(_env(), act, steps=60)
    assert not np.allclose(plain[:len(moved)], moved[:60], atol=1e-4)
    frozen = _run(_env(frozen_actions=(H.ACTIONS[name][2],)), act, steps=60)
    assert np.array_equal(plain, frozen)


def test_mirroring_twice_is_the_identity():
    for idx, sign in (H.MIRROR_OBS, H.MIRROR_ACT):
        assert np.array_equal(idx[idx], np.arange(len(idx)))
        assert np.array_equal(sign * sign[idx], np.ones(len(idx)))


def test_mirrored_body_gives_the_mirrored_observation():
    """Swap left and right in the body, the rhythm and the last action: the observation must be the mirrored one."""
    env = _env()
    env.reset(seed=1)
    rng = np.random.default_rng(0)
    for _ in range(37):
        env.step(rng.uniform(-0.3, 0.3, H.N_ACT))
    o = env.unwrapped.task.obs()
    ix, d, t, net = env.ix, env.data, env.task, env.rhythm.net
    swap = env.qj[[3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]]
    for v in (d.qpos, d.qvel):
        v[env.qj] = v[swap]
        for k in ("y", "yaw", "roll"):
            v[ix[k]] *= -1
    t.load, t.stance, t.air = t.load[::-1].copy(), t.stance[::-1].copy(), t.air[::-1].copy()
    t.prev_action = t.prev_action[H.MIRROR_ACT[0]]
    s, n = np.array(net.swing_start), len(net.cycle)
    net.leg_idx = (s + (net.leg_idx - s)[::-1]) % n
    env.rhythm.swing, env.rhythm.preswing_on = env.rhythm.swing[::-1], env.rhythm.preswing_on[::-1]
    import mujoco
    mujoco.mj_kinematics(env.model, d)
    idx, sign = H.MIRROR_OBS
    assert np.allclose(t.obs(), o[idx] * sign, atol=1e-5)


def test_training_mode_walks_the_same_and_uses_the_curriculum():
    env = _env(terrain="train_mix", training=True)
    obs, _ = env.reset(seed=3)
    assert obs.shape == (H.N_OBS,)
    obs, r, _, _, info = env.step(np.zeros(H.N_ACT))
    assert np.isfinite(r) and "level" in info


def test_unknown_frozen_group_is_an_error():
    with pytest.raises(ValueError):
        _env(frozen_actions=("knees",))
