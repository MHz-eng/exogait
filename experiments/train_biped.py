"""Train the patient-scaled biped to walk like the patient, with PPO.

    python experiments/train_biped.py --subject 2 --timesteps 3000000
    python experiments/train_biped.py --subject 2 --mirror      # learn the symmetric target gait
    python experiments/train_biped.py --subject 2 --mirror --model human --weak 0.4 --exo pid
                                     # weak paretic leg, wearing the PID exoskeleton
    tensorboard --logdir logs/phase3/runs                                    # watch progress

Rough guide on a laptop CPU with 8 envs: about 1-2 M steps per hour. Expect stable
walking after roughly 2-5 M steps for a mild patient (sID 2, FAC 4). Slow, severe
patients (FAC 2) are harder because the reference is slow and unsteady.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from exogait.sim.config import CONTROLLER_MODES, TERRAINS
from exogait.sim.env import ExoGaitEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", type=int, default=2)
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--timesteps", type=int, default=3_000_000)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", choices=["stick", "human"], default="stick")
    ap.add_argument("--exo", choices=["none", "off", "pid"], default="none",
                    help="none = no exo, off = worn but unpowered, pid = PID mirroring exo")
    ap.add_argument("--weak", type=float, default=1.0,
                    help="paretic-side strength, 1.0 = normal, 0.4 = 40%% (human model only)")
    ap.add_argument("--controller", choices=CONTROLLER_MODES, default="rl",
                    help="rl = reference + learned residual; hybrid = rhythm + residual; cpg = no learning")
    ap.add_argument("--terrain", choices=TERRAINS, default="flat")
    ap.add_argument("--target-speed", type=float, default=1.0, help="rl_only: walking speed to aim for (m/s)")
    ap.add_argument("--out", type=Path, help="run folder (default logs/phase3/runs/<tag>)")
    ap.add_argument("--resume", type=Path, help="run dir to continue from")
    a = ap.parse_args()

    env_kwargs = dict(subject=a.subject, mirror=a.mirror, model=a.model,
                      exo=None if a.exo == "none" else a.exo, paretic_strength=a.weak,
                      controller=a.controller, terrain=a.terrain)
    if a.controller == "rl_only":
        env_kwargs.update(target_speed=a.target_speed)
        env_kwargs.pop("mirror")
    if a.controller == "cpg":
        ap.error("controller 'cpg' has nothing to learn; use experiments/rollout.py instead")
    tag = f"s{a.subject:02d}_{'mirror' if a.mirror else 'patient'}"
    if a.controller == "rl_only":
        tag = f"s{a.subject:02d}_rlonly_v{a.target_speed:g}"
    if a.model == "human":
        tag += f"_human_w{a.weak:g}_exo-{a.exo}"
    if a.controller not in ("rl", "rl_only"):
        tag += f"_{a.controller}"
    tag += f"_seed{a.seed}"
    out = a.resume or a.out or Path("logs/phase3/runs") / tag
    out.mkdir(parents=True, exist_ok=True)
    if not a.resume:
        (out / "config.json").write_text(json.dumps(env_kwargs, indent=2))

    env = make_vec_env(ExoGaitEnv, n_envs=a.n_envs, seed=a.seed, monitor_dir=str(out / "monitor"),
                       env_kwargs=env_kwargs, vec_env_cls=SubprocVecEnv)
    if a.resume:
        env = VecNormalize.load(str(out / "vecnormalize.pkl"), env)
        model = PPO.load(out / "model.zip", env=env)
    else:
        env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0)
        model = PPO("MlpPolicy", env, seed=a.seed, verbose=1, tensorboard_log=str(out.parent),
                    n_steps=2048, batch_size=512, n_epochs=10, gamma=0.99, gae_lambda=0.95,
                    learning_rate=3e-4, clip_range=0.2, ent_coef=0.0,
                    policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), log_std_init=-0.5 if a.controller == "rl_only" else -1.0))

    ckpt = CheckpointCallback(save_freq=max(250_000 // a.n_envs, 1), save_path=str(out / "checkpoints"),
                              save_vecnormalize=True)
    try:
        model.learn(total_timesteps=a.timesteps, callback=ckpt, tb_log_name=tag,
                    reset_num_timesteps=not a.resume)
    finally:  # save even on Ctrl+C
        model.save(out / "model.zip")
        env.save(str(out / "vecnormalize.pkl"))
        print(f"saved to {out}")


if __name__ == "__main__":
    main()
