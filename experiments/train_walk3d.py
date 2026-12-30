"""Train a walker on the 3D body with PPO: level ground first, then randomised terrain.

The RL-only walker (Phase 3) by default, the CPG + RL hybrid (Phase 4) with --base <CPG parameter file>.

    python experiments/train_walk3d.py --out logs/phase3/runs/flat3d --steps 15000000
    python experiments/train_walk3d.py --out logs/phase3/runs/terrain3d --terrain train_mix \
                                       --init logs/phase3/runs/flat3d --steps 20000000
    python experiments/train_walk3d.py --out logs/phase4/runs/flat --steps 3000000 \
                                       --base results/phase2/cpg3d_params_matsuoka.json

--init starts from another run's policy (new run, new curriculum); --resume continues the run in --out.
A run folder holds model.zip, vecnormalize.pkl, config.json, progress.csv and checkpoints/.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import time
from collections import defaultdict, deque
from functools import partial
from pathlib import Path

import numpy as np


def make_env(timestep=0.002, **cfg):
    from exogait.sim.config import SimConfig
    from exogait.sim.env import ExoGaitEnv
    return ExoGaitEnv(**cfg, training=True, config=SimConfig(timestep=timestep))


def _callback(out: Path, every: int, mirror_dir: Path | None, min_std: float):
    import torch
    from stable_baselines3.common.callbacks import BaseCallback

    class Progress(BaseCallback):
        """Writes progress.csv and saves the policy regularly."""

        def _on_training_start(self):
            self.ep = deque(maxlen=200)
            self.kind = defaultdict(lambda: deque(maxlen=60))
            self.next_save, self.t0 = self.num_timesteps + every, time.time()
            self.start = self.num_timesteps
            self.rewards = []

        def _on_step(self):
            for info in self.locals["infos"]:
                if "episode" in info:
                    self.ep.append((info["episode"]["r"], info["episode"]["l"], info.get("x", 0.0), info.get("assist", 0.0)))
                    if "course" in info:
                        self.kind[info["course"]].append(info["level"])
            return True

        def _on_rollout_end(self):
            with torch.no_grad():
                self.model.policy.log_std.clamp_(min=float(np.log(min_std)))
            if not self.ep:
                return
            r, l, x, assist = np.mean(self.ep, axis=0)
            fps = (self.num_timesteps - self.start) / (time.time() - self.t0)
            row = {"steps": self.num_timesteps, "minutes": round((time.time() - self.t0) / 60, 2),
                   "ep_reward": round(r, 2), "ep_steps": round(l, 1), "ep_distance_m": round(x, 2),
                   "assist": round(assist, 3), "fps": round(fps), "kl": round(self.model.logger.name_to_value.get("train/approx_kl", 0.0).__float__(), 4),
                   "std": round(float(self.model.policy.log_std.detach().exp().mean()), 3)}
            levels = {f"level_{k}": round(float(np.mean(v)), 3) for k, v in sorted(self.kind.items())}
            path, new = out / "progress.csv", not (out / "progress.csv").exists()
            with open(path, "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow([*row, "levels"])
                w.writerow([*row.values(), json.dumps(levels)])
            print("  ".join(f"{k} {v}" for k, v in {**row, **levels}.items()), flush=True)
            if self.num_timesteps >= self.next_save:
                self.next_save += every
                save(self.model, self.training_env, out, mirror_dir)

    return Progress()


def save(model, venv, out: Path, mirror_dir: Path | None = None) -> None:
    ck = out / "checkpoints" / f"{model.num_timesteps // 1000:06d}k"
    ck.mkdir(parents=True, exist_ok=True)
    for folder in (ck, out):
        model.save(folder / "model.zip")
        venv.save(str(folder / "vecnormalize.pkl"))
    shutil.copy2(out / "config.json", ck / "config.json")
    if mirror_dir:       # a second copy somewhere safe, for long runs
        mirror_dir.mkdir(parents=True, exist_ok=True)
        for name in ("model.zip", "vecnormalize.pkl", "config.json", "progress.csv"):
            if (out / name).exists():
                shutil.copyfile(out / name, mirror_dir / name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--subject", type=int, default=2)
    ap.add_argument("--terrain", default="flat", help="flat, train_mix, or one terrain family")
    ap.add_argument("--start-level", type=float, default=0.1, help="difficulty the curriculum starts from")
    ap.add_argument("--target-speed", type=float, default=1.0)
    ap.add_argument("--weights", type=json.loads, default={}, help="reward weights to change, as JSON")
    ap.add_argument("--steps", type=int, default=15_000_000)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--envs-per-worker", type=int, default=16)
    ap.add_argument("--timestep", type=float, default=0.002,
                    help="physics step while training (s); 2 ms is about twice as fast, tests always use 1 ms")
    ap.add_argument("--rollout", type=int, default=256, help="control steps per simulation and update")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-std", type=float, default=0.2, help="floor of the exploration noise")
    ap.add_argument("--assist", type=float, default=0.0,
                    help="starting strength of the helping hand (1 when learning from nothing; it fades by itself)")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--log-std", type=float, default=-1.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", type=Path)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--safe-copy", type=Path, help="also copy the newest policy to this folder")
    ap.add_argument("--base", type=Path, help="train the hybrid: CPG parameter file (JSON) the policy starts from and adjusts")
    ap.add_argument("--gamma", type=float, default=0.99, help="discount; the hybrid needs 0.995 (docs/phase4/METHODS.md)")
    ap.add_argument("--gae-lambda", type=float, default=0.95, help="credit horizon; the hybrid needs 0.98")
    ap.add_argument("--ent-coef", type=float, default=0.002, help="reward for exploring; 0 when refining a trained policy")
    ap.add_argument("--freeze", nargs="*", default=[], help="hybrid only: action groups the policy may not use (ablations)")
    a = ap.parse_args()

    import torch
    from stable_baselines3 import PPO
    from exogait.rl.policy import SymmetricPolicy, SymmetricVecNormalize
    from exogait.rl.vec_env import BatchedVecEnv
    if a.base:
        from exogait.sim.hybrid3d import MIRROR_ACT, MIRROR_OBS, N_ACTOR
    else:
        from exogait.sim.walk3d import MIRROR_ACT, MIRROR_OBS, N_ACTOR
    torch.set_num_threads(a.workers)

    a.out.mkdir(parents=True, exist_ok=True)
    cfg = dict(subject=a.subject, dims=3, controller="rl_only", terrain=a.terrain, terrain_level=a.start_level,
               target_speed=a.target_speed, reward_weights=a.weights)
    if a.base:           # the CPG's numbers go into config.json, so a trained folder is complete on its own
        cfg.update(controller="hybrid", rhythm="human", frozen_actions=a.freeze,
                   rhythm_kwargs={"params": json.loads(a.base.read_text())})
    if not a.resume:
        (a.out / "progress.csv").unlink(missing_ok=True)
        (a.out / "config.json").write_text(json.dumps(cfg, indent=2))
        (a.out / "training.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items() if k != "safe_copy"}, indent=2))
    venv = BatchedVecEnv(partial(make_env, timestep=a.timestep, assist=a.assist, **cfg), a.workers, a.envs_per_worker, seed=a.seed)
    n = venv.num_envs * a.rollout
    source = a.out if a.resume else a.init
    if source:
        venv = SymmetricVecNormalize.load(str(source / "vecnormalize.pkl"), venv)
        venv.training = True
        model = PPO.load(source / "model.zip", env=venv, device="cpu",
                         custom_objects={"learning_rate": a.lr, "n_steps": a.rollout, "gamma": a.gamma, "gae_lambda": a.gae_lambda,
                                         "batch_size": a.batch, "n_epochs": a.epochs, "ent_coef": a.ent_coef})
    else:
        venv = SymmetricVecNormalize(venv, mirror_obs=MIRROR_OBS, clip_obs=10.0, gamma=a.gamma)
        model = PPO(SymmetricPolicy, venv, seed=a.seed, device="cpu", n_steps=a.rollout, batch_size=a.batch,
                    n_epochs=a.epochs, gamma=a.gamma, gae_lambda=a.gae_lambda, learning_rate=a.lr, clip_range=0.2,
                    ent_coef=a.ent_coef, target_kl=0.03, max_grad_norm=1.0,
                    policy_kwargs=dict(mirror_obs=MIRROR_OBS, mirror_act=MIRROR_ACT, n_actor=N_ACTOR,
                                       hidden=(256, 256), log_std_init=a.log_std))
    try:
        model.learn(a.steps, callback=_callback(a.out, 1_000_000, a.safe_copy, a.min_std), reset_num_timesteps=not a.resume)
    except KeyboardInterrupt:
        print("stopped: keeping what was learned so far")
    finally:
        save(model, venv, a.out, a.safe_copy)
        venv.close()
        print(f"saved {a.out}")


if __name__ == "__main__":
    main()
