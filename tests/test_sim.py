import numpy as np
import pytest

from exogait.sim.reference import get_reference, reference_path


def test_reference_json_roundtrip():
    ref = get_reference(2)
    assert ref.n_samples == 1001 and ref.body.mass == pytest.approx(68)
    assert 0.5 < ref.speed < 1.2
    q = ref.at_phase(0.0)
    assert q.shape == (6,)
    assert np.allclose(ref.at_phase(1.0), q)   # periodic
    m = get_reference(2, mirror=True)
    # mirrored target: paretic leg = non-paretic leg half a cycle later
    assert np.allclose(m.at_phase(0.0)[:3], ref.at_phase(0.5)[3:], atol=1e-2)


def test_all_subjects_exported():
    assert all(reference_path(s).exists() for s in range(1, 51))


def test_env_smoke():
    pytest.importorskip("mujoco")
    pytest.importorskip("gymnasium")
    from gymnasium.utils.env_checker import check_env
    from exogait.sim.env import BipedImitationEnv

    env = BipedImitationEnv(subject=2)
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=0, options={"phase0": 0.0})
    assert obs.shape == (25,)
    # standing at the start of the cycle must not count as a fall
    assert env.torso_height > 0.8 * env.h0
    _, _, term, _, _ = env.step(np.zeros(6, dtype=np.float32))
    assert not term, "episode ended after one step"
    total = 0.0
    for _ in range(50):  # zero residual = pure reference tracking by the PD servos
        obs, r, term, trunc, info = env.step(np.zeros(6, dtype=np.float32))
        total += r
        if term:
            break
    assert np.isfinite(total)
