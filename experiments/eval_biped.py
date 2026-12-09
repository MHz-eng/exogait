"""Watch or record a trained biped, and report how well it imitates the patient.

    python experiments/eval_biped.py logs/phase3/runs/s02_patient_seed0              # viewer
    python experiments/eval_biped.py logs/phase3/runs/s02_patient_seed0 --video walk.mp4
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from exogait.sim.env import ExoGaitEnv as BipedImitationEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--video")
    a = ap.parse_args()

    cfg_file = a.run / "config.json"
    if cfg_file.exists():
        cfg = json.loads(cfg_file.read_text())
    else:  # runs made before config.json existed
        parts = a.run.name.split("_")
        cfg = dict(subject=int(parts[0][1:]), mirror=parts[1] == "mirror")
    mode = "rgb_array" if a.video else "human"
    dummy = DummyVecEnv([lambda: BipedImitationEnv(**cfg, render_mode=mode)])
    env = dummy.envs[0]
    venv = VecNormalize.load(str(a.run / "vecnormalize.pkl"), dummy)
    venv.training, venv.norm_reward = False, False
    model = PPO.load(a.run / "model.zip")

    frames, results = [], []
    for ep in range(a.episodes):
        obs = venv.reset()
        errs, steps, done, x0 = [], 0, False, float(env.data.qpos[0])
        exo_abs, exo_pos_work, steps_len = [], 0.0, {"P": [], "N": []}
        prev = {"P": True, "N": True}
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, dones, infos = venv.step(action)
            info, done = infos[0], bool(dones[0])
            if not done:
                errs.append(info["joint_err_rad"])
                exo_abs.append(np.abs(info["exo_torque"]))
                exo_pos_work += float(np.clip(info["exo_power"], 0, None).sum()) * env.dt
                # Step length at each touchdown: this heel ahead of the other heel.
                for leg, other in (("P", "N"), ("N", "P")):
                    c = info[f"{leg}_contact"]
                    if c and not prev[leg]:
                        hx = env.data.site_xpos[env.model.site(f"{leg}_heel").id][0]
                        ox = env.data.site_xpos[env.model.site(f"{other}_heel").id][0]
                        steps_len[leg].append(hx - ox)
                    prev[leg] = c
            steps += 1
            if a.video and ep == 0:
                frames.append(env.render())
            elif not a.video:
                time.sleep(env.dt)  # play the viewer in real time
        fell = steps < env.max_steps
        e = np.degrees(np.sqrt(np.mean(np.square(errs), axis=0))) if errs else np.full(6, np.nan)
        dist = info["x"] - x0  # info comes from the last step, before the auto-reset
        sp, sn = (float(np.mean(steps_len[k][1:])) if len(steps_len[k]) > 1 else float("nan") for k in "PN")
        step_asym = abs(sp - sn) / ((sp + sn) / 2) * 100
        results.append({"episode": ep, "steps": steps, "fell": fell,
                        "step_P_m": round(sp, 3), "step_N_m": round(sn, 3),
                        "step_asym_pct": round(step_asym, 1),
                        "exo_mean_abs_torque_Nm": np.round(np.mean(exo_abs, axis=0), 1).tolist() if exo_abs else None,
                        "exo_positive_work_J": round(exo_pos_work, 1),
                        "distance_m": float(dist), "speed_mps": float(dist / (steps * env.dt)),
                        "target_speed_mps": env.ref.speed,
                        "rmse_deg": dict(zip(env.ref.keys(), np.round(e, 1).tolist()))})
        print(json.dumps(results[-1]))

    (a.run / "eval.json").write_text(json.dumps(results, indent=2))
    if a.video:
        import imageio
        imageio.mimsave(a.video, frames, fps=int(round(1 / env.dt)))
        print(f"saved {a.video}")


if __name__ == "__main__":
    main()
