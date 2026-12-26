"""Run episodes, log them to CSV, and optionally record a video. No training needed.

Without --run, the joint targets come from the controller switch alone
(Phase 1: playback of the patient's recorded gait through the PD servos).
With --run, a trained policy drives the person.

    python experiments/rollout.py --subject 2                          # playback, 3 episodes
    python experiments/rollout.py --subject 2 --model human --exo pid --weak 0.4 --mirror --video exo.mp4
    python experiments/rollout.py --run logs/phase3/runs/s02_patient_seed0 --video walk.mp4
    python experiments/rollout.py --subject 2 --live                    # live viewer, wide tracking view
    python experiments/plot_episode.py logs/<name>/episode_0000.csv

Logs go to logs/phaseN/<name>/: episode_XXXX.csv (one row per 20 ms step) and summary.csv.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from exogait.sim.config import CONTROLLER_MODES, TERRAINS, SimConfig
from exogait.sim.env import ExoGaitEnv
from exogait.sim.episode_log import LoggingWrapper


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, help="trained run folder (uses its config.json)")
    ap.add_argument("--subject", type=int, default=2)
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--model", choices=["stick", "human"], default="stick")
    ap.add_argument("--exo", choices=["none", "off", "pid"], default="none")
    ap.add_argument("--weak", type=float, default=1.0)
    ap.add_argument("--controller", choices=CONTROLLER_MODES, default="cpg")
    ap.add_argument("--terrain", choices=TERRAINS, default="flat")
    ap.add_argument("--rhythm", choices=["reference_playback", "matsuoka", "human"], default="reference_playback",
                    help="with --controller cpg: recorded-gait playback (Phase 1), the Phase 2 CPG on the 2D body (matsuoka) or the human-like CPG walker on the 3D body (human)")
    ap.add_argument("--cpg-params", type=Path, default=Path("results/phase2/cpg_params.json"),
                    help="CPG parameter file for --rhythm matsuoka or human (built-in defaults if missing)")
    ap.add_argument("--noise", type=float, default=0.02, help="random joint-angle noise at the start (rad)")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video", help="save the first episode as an mp4")
    ap.add_argument("--live", action="store_true", help="watch in the MuJoCo viewer, in real time")
    ap.add_argument("--camera", choices=["side", "wide", "front3q"], default="wide",
                    help="wide = far side view following the body (front3q: --model human or the 3D body)")
    ap.add_argument("--seconds", type=float,
                    help="clip length in seconds (default: 3 episodes of 20 s). If the body falls, "
                         "it restarts and the clip keeps going until the time is up")
    ap.add_argument("--hd", action="store_true", help="1920x1080 video instead of 1280x720")
    ap.add_argument("--out", type=Path, help="log folder (default logs/phaseN/<name>)")
    a = ap.parse_args()

    model = venv = None
    if a.run:
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
        cfg_file = a.run / "config.json"
        cfg = json.loads(cfg_file.read_text()) if cfg_file.exists() else \
            dict(subject=int(a.run.name.split("_")[0][1:]), mirror=a.run.name.split("_")[1] == "mirror")
        name = a.run.name
    else:
        cfg = dict(subject=a.subject, mirror=a.mirror, model=a.model,
                   exo=None if a.exo == "none" else a.exo, paretic_strength=a.weak,
                   controller=a.controller, terrain=a.terrain, rhythm=a.rhythm, init_noise=a.noise)
        if a.rhythm == "human":
            cfg["dims"] = 3
        if a.rhythm in ("matsuoka", "human"):
            cfg["rhythm_kwargs"] = {"params": a.cpg_params if a.cpg_params.exists() else None}
        name = (f"s{a.subject:02d}_{'mirror' if a.mirror else 'patient'}_{a.model}_{a.controller}"
                f"{'-' + a.rhythm if a.rhythm != 'reference_playback' else ''}_w{a.weak:g}_exo-{a.exo}")
    phase = "phase3" if a.run else ("phase2" if a.rhythm in ("matsuoka", "human") else "phase1")
    out = a.out or Path("logs") / phase / name
    render_mode = "rgb_array" if a.video else ("human" if a.live else None)
    size = (1080, 1920) if a.hd else (720, 1280)
    sim_cfg = SimConfig(episode_seconds=a.seconds) if a.seconds else SimConfig()
    env = LoggingWrapper(ExoGaitEnv(**cfg, render_mode=render_mode, camera=a.camera, render_size=size,
                                    config=sim_cfg),
                         out, extra={"name": name})
    if a.run:
        venv = VecNormalize.load(str(a.run / "vecnormalize.pkl"), DummyVecEnv([lambda: env]))
        venv.training, venv.norm_reward = False, False
        model = PPO.load(a.run / "model.zip")

    frames = []
    clip_steps = int(round(a.seconds / env.unwrapped.dt)) if a.seconds else None
    steps_done, ep = 0, 0
    while (ep < a.episodes) if clip_steps is None else (steps_done < clip_steps):
        if venv is not None:
            venv.seed(a.seed + ep)
            obs = venv.reset()
        else:
            obs, _ = env.reset(seed=a.seed + ep)
        done = False
        while not done:
            if model is not None:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, dones, _ = venv.step(action)
                done = bool(dones[0])
            else:
                obs, _, term, trunc, _ = env.step(np.zeros(6, dtype=np.float32))
                done = term or trunc
            steps_done += 1
            if clip_steps is not None and steps_done >= clip_steps:
                done = True
            if a.video and (ep == 0 or clip_steps is not None) and not done:
                frames.append(env.unwrapped.render())
            elif a.live:
                time.sleep(env.unwrapped.dt)   # the env syncs the viewer every step
        ep += 1
        s = env.last_summary
        if s is None:   # clip ended mid-episode: nothing summarised yet
            break
        env.last_summary = None
        pct = lambda v: "n/a" if not np.isfinite(v) else f"{v:.1f}%"
        print(f"episode {ep - 1}: fell={s['fell']}  {s['duration_s']:.1f} s  {s['distance_m']:.2f} m at "
              f"{s['speed_mps']:.2f} m/s  step asym {pct(s['step_asym_pct'])}  "
              f"GRF asym {pct(s['grf_asym_pct'])}  CoT {s['cot_total']:.2f}")
    print(f"logs written to {out}")
    if a.video:
        import imageio
        imageio.mimsave(a.video, frames, fps=int(round(1 / env.unwrapped.dt)))
        print(f"saved {a.video}")


if __name__ == "__main__":
    main()
