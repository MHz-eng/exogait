"""Many simulations per CPU core.

Stable-Baselines3's SubprocVecEnv uses one process per simulation and waits for a message from each at every
step. Here each worker process steps a batch of simulations and answers once, which keeps the cores busy with
physics.
"""
from __future__ import annotations

import multiprocessing as mp
import time

import numpy as np
from stable_baselines3.common.vec_env import VecEnv


def _worker(pipe, make_env, indices, seed):
    import torch
    torch.set_num_threads(1)
    envs = [make_env() for _ in indices]
    ret, length, t0 = np.zeros(len(envs)), np.zeros(len(envs), int), time.time()
    seeds = [seed + i for i in indices]
    try:
        while True:
            cmd, arg = pipe.recv()
            if cmd == "spaces":
                pipe.send((envs[0].observation_space, envs[0].action_space))
            elif cmd == "reset":
                pipe.send(np.stack([e.reset(seed=s)[0] for e, s in zip(envs, seeds)]))
                ret[:], length[:] = 0, 0
            elif cmd == "step":
                obs, rew, done, infos = [], np.zeros(len(envs)), np.zeros(len(envs), bool), {}
                for i, (e, a) in enumerate(zip(envs, arg)):
                    o, r, term, trunc, info = e.step(a)
                    ret[i] += r
                    length[i] += 1
                    rew[i], done[i] = r, term or trunc
                    if done[i]:
                        infos[i] = {"terminal_observation": o, "TimeLimit.truncated": trunc and not term,
                                    "episode": {"r": float(ret[i]), "l": int(length[i]), "t": time.time() - t0},
                                    **{k: info[k] for k in ("course", "level", "x", "assist") if k in info}}
                        ret[i], length[i] = 0.0, 0
                        o, _ = e.reset()
                    obs.append(o)
                pipe.send((np.stack(obs), rew, done, infos))
            elif cmd == "call":
                name, args, kw = arg
                pipe.send([getattr(e, name)(*args, **kw) for e in envs])
            elif cmd == "close":
                break
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        for e in envs:
            e.close()


class BatchedVecEnv(VecEnv):
    """n_workers processes with envs_per_worker simulations each. make_env must be picklable."""

    def __init__(self, make_env, n_workers: int, envs_per_worker: int, seed: int = 0):
        ctx = mp.get_context("spawn" if mp.get_start_method(allow_none=True) == "spawn" else None)
        self.k, self.pipes, self.procs = envs_per_worker, [], []
        for w in range(n_workers):
            here, there = ctx.Pipe()
            idx = range(w * envs_per_worker, (w + 1) * envs_per_worker)
            p = ctx.Process(target=_worker, args=(there, make_env, list(idx), seed * 10_000), daemon=True)
            p.start()
            there.close()
            self.pipes.append(here)
            self.procs.append(p)
        self.pipes[0].send(("spaces", None))
        super().__init__(n_workers * envs_per_worker, *self.pipes[0].recv())

    def _all(self, cmd, args=None):
        for i, p in enumerate(self.pipes):
            p.send((cmd, None if args is None else args[i]))
        return [p.recv() for p in self.pipes]

    def reset(self):
        return np.concatenate(self._all("reset"))

    def step_async(self, actions):
        for i, p in enumerate(self.pipes):
            p.send(("step", actions[i * self.k:(i + 1) * self.k]))

    def step_wait(self):
        parts = [p.recv() for p in self.pipes]
        infos = [{} for _ in range(self.num_envs)]
        for w, part in enumerate(parts):
            for i, info in part[3].items():
                infos[w * self.k + i] = info
        return (np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]).astype(np.float32),
                np.concatenate([p[2] for p in parts]), infos)

    def close(self):
        for p, proc in zip(self.pipes, self.procs):
            try:
                p.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
            proc.join(timeout=5)

    def env_method(self, method_name, *args, indices=None, **kw):
        return sum(self._all("call", [(method_name, args, kw)] * len(self.pipes)), [])

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs

    def get_attr(self, attr_name, indices=None):
        if attr_name == "render_mode":
            return [None] * self.num_envs
        raise NotImplementedError("use env_method")

    def set_attr(self, attr_name, value, indices=None):
        raise NotImplementedError("use env_method")
