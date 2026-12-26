"""Terrain courses, their MuJoCo ground, the curriculum and the 3D walking task."""
import numpy as np
import pytest

from exogait.terrain import KINDS, MAX, TRAIN_KINDS, UNSEEN_KINDS, make_course
from exogait.terrain.courses import LEAD_IN, N_BARS, XS
from exogait.terrain.curriculum import Curriculum
from exogait.terrain.suite import TEST_SEED0, test_courses as suite_courses

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("gymnasium")

from exogait.sim.config import SimConfig  # noqa: E402
from exogait.sim.env import ExoGaitEnv  # noqa: E402
from exogait.sim.walk3d import MIRROR_ACT, MIRROR_OBS, N_ACT, N_ACTOR, N_OBS, WEIGHTS  # noqa: E402

VISIBLE = np.array([1, 1, 1, 0, 0, 0], np.uint8)


@pytest.fixture(scope="module")
def env():
    return ExoGaitEnv(dims=3, controller="rl_only", terrain="mixed", config=SimConfig(episode_seconds=2.0))


@pytest.mark.parametrize("kind", KINDS)
def test_course_is_repeatable_and_starts_level(kind):
    a, b = make_course(kind, 1.0, 7), make_course(kind, 1.0, 7)
    assert np.array_equal(a.z, b.z) and a.bars == b.bars
    x = np.linspace(-1.0, LEAD_IN - 0.15, 50)
    assert np.allclose(a.height(x, 0.3), 0.0, atol=1e-9)


def test_difficulty_scales_the_size():
    for kind, size in (("slope", None), ("rough", MAX["rough_m"]), ("waves", MAX["wave_m"])):
        half, full = make_course(kind, 0.5, 3), make_course(kind, 1.0, 3)
        assert np.allclose(2 * half.z, full.z, atol=0.02 if kind == "slope" else 1e-9)
        if size:
            assert np.abs(full.z).max() <= size + 1e-9
    slope = np.degrees(np.arctan(np.gradient(make_course("slope", 1.0, 3).z[0], XS)))
    assert 5.0 < np.abs(slope).max() <= MAX["slope_deg"] + 0.01
    assert all(b.height <= MAX["obstacle_m"] for b in make_course("obstacles", 1.0, 3).bars)
    assert len(make_course("obstacles", 1.0, 3).bars) == N_BARS


@pytest.mark.parametrize("kind", KINDS)
def test_simulated_ground_matches_the_course(env, kind):
    """Rays shot down at the MuJoCo ground hit exactly the height the course reports."""
    c = make_course(kind, 1.0, 5)
    env.reset(seed=0, options={"course": c})
    d = env.data
    d.qpos[env.ix["z"]] = -30.0                       # take the body out of the way
    mujoco.mj_forward(env.model, d)
    rng, gid = np.random.default_rng(0), np.zeros(1, np.int32)
    for x, y in zip(rng.uniform(0, 25, 100), rng.uniform(-3, 3, 100)):
        dist = mujoco.mj_ray(env.model, d, np.array([x, y, 6.0]), np.array([0, 0, -1.0]), VISIBLE, 1, -1, gid)
        assert 6.0 - dist == pytest.approx(env.ground_height(x, y), abs=1e-5)


def test_feet_stand_on_the_ground(env):
    """Dropped on a slope, both feet carry load and stay at the surface."""
    env.reset(seed=0, options={"course": make_course("slope", 1.0, 5)})
    env.data.qpos[env.ix["x"]] = 3.0
    env.data.qpos[env.ix["z"]] += env.ground_height(3.0, 0.0) + 0.05
    env.data.qvel[:] = 0
    load = []
    for _ in range(300):
        mujoco.mj_step(env.model, env.data)
        load.append(env.task.foot_loads())
    assert np.all(np.max(load, axis=0) > 0.3)
    for s in env._sites:
        p = env.data.site_xpos[s]
        assert p[2] > env.ground_height(p[0], p[1]) - 0.015


def test_flat_course_is_the_plain_floor():
    """Level walking is the same simulation with and without the terrain in the model."""
    ends = []
    for terrain in ("flat", "mixed"):
        e = ExoGaitEnv(dims=3, controller="rl_only", terrain=terrain)
        e.reset(seed=4, options={"course": make_course("flat")})
        for _ in range(30):
            e.step(np.full(12, 0.1))
        assert e.mass == pytest.approx(e.ref.body.mass, rel=1e-3)      # the ground must not count as body
        ends.append(e.data.qpos.copy())
    assert np.allclose(ends[0], ends[1], atol=1e-9)


def test_flat_env_refuses_other_courses():
    e = ExoGaitEnv(dims=3, controller="rl_only")
    with pytest.raises(ValueError):
        e.reset(options={"course": make_course("slope")})


def test_held_out_families_and_seeds_never_reach_training():
    cur, rng = Curriculum(), np.random.default_rng(0)
    drawn = [cur.next_course(rng) for _ in range(150)]
    assert {c.kind for c in drawn} == set(TRAIN_KINDS)
    assert max(c.seed for c in drawn) < TEST_SEED0
    suite = suite_courses(2)
    assert {c.kind for c in suite} == set(KINDS) and set(UNSEEN_KINDS).isdisjoint(TRAIN_KINDS)
    assert min(c.seed for c in suite) >= TEST_SEED0


def test_curriculum_moves_with_success_and_falls():
    cur = Curriculum(kinds=("slope",), start_level=0.3)
    cur.next_course(np.random.default_rng(0))
    cur.report(fell=False, distance=15.0, expected=20.0)
    assert cur.level["slope"] == pytest.approx(0.4)
    cur.report(fell=True, distance=2.0, expected=20.0)
    cur.report(fell=True, distance=2.0, expected=20.0)
    assert cur.level["slope"] == pytest.approx(0.2)
    cur.report(fell=True, distance=15.0, expected=20.0)      # fell late: no change
    assert cur.level["slope"] == pytest.approx(0.2)


# --- the walking task --------------------------------------------------------------------------
def test_mirror_maps_undo_themselves():
    for (idx, sign), n in ((MIRROR_OBS, N_OBS), (MIRROR_ACT, N_ACT)):
        v = np.random.default_rng(0).normal(size=n)
        assert np.allclose((v[idx] * sign)[idx] * sign, v)
    assert set(MIRROR_OBS[0][:N_ACTOR]) == set(range(N_ACTOR))     # the policy part maps onto itself


def test_mirrored_state_gives_mirrored_observation_and_same_reward():
    """Two mirror-image simulations stay mirror images, as seen by the policy and the reward."""
    a, b = (ExoGaitEnv(dims=3, controller="rl_only") for _ in range(2))
    a.reset(seed=2)
    b.reset(seed=2)
    swap = MIRROR_ACT[0]
    for v in ("qpos", "qvel"):
        va, vb = getattr(a.data, v), getattr(b.data, v)
        vb[:] = va
        vb[b.qj] = va[a.qj][swap]
        for k in ("y", "yaw", "roll"):
            vb[b.ix[k]] = -va[a.ix[k]]
    for e in (a, b):
        mujoco.mj_forward(e.model, e.data)
        e.task.start()
    assert np.allclose(b.task.obs(), a.task.obs()[MIRROR_OBS[0]] * MIRROR_OBS[1], atol=1e-5)
    act = np.random.default_rng(0).uniform(-0.3, 0.3, 12)
    for _ in range(5):
        oa, ra, *_ = a.step(act)
        ob, rb, *_ = b.step(act[swap])
    assert np.allclose(ob, oa[MIRROR_OBS[0]] * MIRROR_OBS[1], atol=2e-2)
    assert ra == pytest.approx(rb, abs=1e-2)


def test_reward_is_the_weighted_sum_of_its_terms():
    e = ExoGaitEnv(dims=3, controller="rl_only", reward_weights={"effort": -1.0})
    e.reset(seed=0)
    _, r, _, _, info = e.step(np.zeros(12))
    w = {**WEIGHTS, "effort": -1.0}
    assert r == pytest.approx(sum(w[k] * info[f"r_{k}"] for k in w))
    with pytest.raises(ValueError):
        ExoGaitEnv(dims=3, controller="rl_only", reward_weights={"typo": 1.0})


def test_policy_is_symmetric_and_blind():
    torch = pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from exogait.rl.policy import SymmetricActor, SymmetricCritic
    pi, v = SymmetricActor(N_ACTOR, N_ACT, (32,), *MIRROR_OBS, *MIRROR_ACT), SymmetricCritic(N_OBS, (32,), *MIRROR_OBS)
    torch.nn.init.normal_(pi.net[-1].weight)
    o = torch.randn(5, N_OBS)
    m = o[:, MIRROR_OBS[0]] * torch.as_tensor(MIRROR_OBS[1], dtype=torch.float32)
    assert torch.allclose(pi(m), pi(o)[:, MIRROR_ACT[0]], atol=1e-5)
    assert torch.allclose(v(m), v(o), atol=1e-5)
    o2 = o.clone()
    o2[:, N_ACTOR:] += 1.0                                  # change only the terrain heights
    assert torch.allclose(pi(o2), pi(o)) and not torch.allclose(v(o2), v(o))
