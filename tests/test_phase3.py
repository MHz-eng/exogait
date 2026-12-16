"""Phase 3 tests: the RL-only environment (observation, action, reward) and the shipped policy."""
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
from exogait.sim.env import (RL_ONLY_CENTRE, RL_ONLY_SCALE, RL_ONLY_STAND,  # noqa: E402
                             ExoGaitEnv)

ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "results" / "phase3" / "policy"


@pytest.fixture(scope="module")
def env():
    return ExoGaitEnv(subject=2, controller="rl_only")


def test_spaces(env):
    obs, _ = env.reset(seed=0)
    assert obs.shape == (27,) and env.observation_space.shape == (27,)
    assert env.action_space.shape == (6,)
    assert np.all(np.isfinite(obs))
    # previous action at reset = the standing pose expressed as an action
    assert np.allclose(obs[-6:], (RL_ONLY_STAND - RL_ONLY_CENTRE) / RL_ONLY_SCALE, atol=1e-6)


def test_no_reference_in_observation(env):
    """RL-only must not see the patient's gait: two phases of the reference give the same obs."""
    o1, _ = env.reset(seed=3, options={"phase0": 0.1})
    o2, _ = env.reset(seed=3, options={"phase0": 0.6})
    assert np.allclose(o1, o2)


def test_action_maps_to_joint_targets(env):
    env.reset(seed=0)
    a = np.array([1, -1, 0.5, -0.5, 0, 1], dtype=float)
    _, _, _, _, info = env.step(a)
    assert np.allclose(info["q_target"], RL_ONLY_CENTRE + RL_ONLY_SCALE * a)
    # actuators receive the targets clipped to the joint ranges
    lo, hi = env.model.actuator_ctrlrange[:6].T
    assert np.allclose(env.data.ctrl[:6], np.clip(info["q_target"], lo, hi))


def test_reward_terms(env):
    env.reset(seed=1)
    _, r, term, _, info = env.step(np.zeros(6))
    assert not term
    assert 0.0 <= info["r_speed"] <= 1.0 and info["r_alive"] == 1.0
    assert info["r_effort"] >= 0.0
    expected = (info["r_speed"] + 0.5 + 0.5 * info["r_upright"] - 0.2 * info["r_effort"]
                - 0.1 * info["r_smooth"] - 0.5 * max(0.0, info["root_vel"][0] - 1.5 * env.target_speed)
                + 10.0 * info["r_step"] - 5.0 * info["r_step_asym"] - 0.5 * info["r_long_stance"] - 1.0 * info["r_flight"])
    assert r == pytest.approx(expected, abs=1e-6)


def test_long_stance_is_penalised():
    """A foot that stays on the ground for more than 1 s costs reward (no leg dragging)."""
    e = ExoGaitEnv(subject=2, controller="rl_only")
    e.reset(seed=0)
    for _ in range(5):
        e.step(np.zeros(6))
    e._stance[:] = 1.2
    _, _, _, _, info = e.step(np.zeros(6))
    down = sum(e._foot_contact(leg) for leg in ("P", "N"))
    assert down >= 1 and info["r_long_stance"] == down


def test_standing_still_falls_without_policy():
    """With a random forward speed and no stepping, the body falls: there is something to learn."""
    e = ExoGaitEnv(subject=2, controller="rl_only")
    falls = 0
    for seed in range(3):
        e.reset(seed=seed)
        for _ in range(e.max_steps):
            *_, term, trunc, _ = e.step(np.zeros(6))
            if term or trunc:
                falls += int(term)
                break
    assert falls == 3


@pytest.mark.skipif(not (POLICY / "model.zip").exists(), reason="no trained policy in results/phase3/policy")
def test_shipped_policy_walks():
    pytest.importorskip("stable_baselines3")
    import sys
    sys.path.insert(0, str(ROOT / "experiments"))
    from rl_eval import Policy, run_episode
    pol = Policy(POLICY)
    fell, t, dist, work = run_episode(pol, pol.make_env(seconds=8.0), seed=1000)
    assert not fell
    assert dist / t > 0.5
