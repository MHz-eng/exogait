"""Per-episode logging: one CSV per episode plus a running summary.csv.

Every control step (50 Hz) becomes one row with time, gait phase, joint angles,
targets and velocities, human and exo torques, ground reaction forces per foot,
foot contacts, root state, reward and work. When an episode ends, one summary
row is appended to summary.csv:

  fell, duration, distance, speed      did it stay up, and how far and fast
  rmse_<joint>_deg                     tracking error against the reference
  step_P_m, step_N_m, step_asym_pct    measured step lengths at heel strike
  grf_peak_P_bw, grf_peak_N_bw         peak vertical GRF per foot, in body weights
  grf_asym_pct                         asymmetry of the peak vertical GRF
  work_human_J, work_exo_J             positive mechanical work in the episode
  cot_total, cot_human                 cost of transport = work / (m g d), dimensionless
  exo_mean_abs_<joint>_Nm              how hard the exo pushed

The logic sits in EpisodeRecorder, which works on plain info dicts, so it can
be tested without MuJoCo. LoggingWrapper attaches it to any env.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

G = 9.81
JOINT_KEYS = ("P_hip", "P_knee", "P_ankle", "N_hip", "N_knee", "N_ankle")
LAT_KEYS = ("P_hip_abd", "P_hip_rot", "P_ankle_inv", "N_hip_abd", "N_hip_rot", "N_ankle_inv")   # 3D only
EXO_KEYS = ("hip", "knee", "ankle")


MIN_STEPS = 2   # valid steps per leg before step/GRF asymmetry is reported


def symmetry_pct(a: float, b: float) -> float:
    if not (np.isfinite(a) and np.isfinite(b)):
        return float("nan")
    m = (a + b) / 2
    return float(abs(a - b) / m * 100) if m > 0 else float("nan")


class EpisodeRecorder:
    def __init__(self):
        self.rows: list[dict] = []

    def clear(self) -> None:
        self.rows = []

    def add(self, info: dict, reward: float = 0.0, action=None) -> None:
        row = {"t": info["t"], "phase": info["phase"], "reward": reward,
               "x": info["x"], "torso_height": info["torso_height"]}
        root, root_vel = info["root"], info["root_vel"]
        row.update(pitch=root[2], vx=root_vel[0], vz=root_vel[1])
        for i, k in enumerate(JOINT_KEYS):
            row[f"q_{k}_deg"] = np.degrees(info["q"][i])
            row[f"qref_{k}_deg"] = np.degrees(info["q_ref"][i])
            row[f"qtarget_{k}_deg"] = np.degrees(info["q_target"][i])
            row[f"dq_{k}_rads"] = info["dq"][i]
            row[f"tau_{k}_Nm"] = info["human_torque"][i]
        for i, k in enumerate(EXO_KEYS):
            row[f"exo_{k}_Nm"] = info["exo_torque"][i]
        for leg in ("P", "N"):
            gx, gy, gz = info[f"grf_{leg}"]
            row.update({f"grf_{leg}_x_N": gx, f"grf_{leg}_z_N": gz,
                        f"contact_{leg}": int(info[f"{leg}_contact"]),
                        f"heel_x_{leg}": info[f"heel_x_{leg}"]})
        row.update(work_human_J=info["work_human_J"], work_exo_J=info["work_exo_J"],
                   fell=int(info["fell"]), mass_kg=info["mass_kg"])
        if "q_lat" in info:     # 3D body: sideways and turning motion
            row.update({k: info[k] for k in ("y", "roll", "yaw", "vy", "foot_y_P", "foot_y_N")},
                       grf_P_y_N=info["grf_P"][1], grf_N_y_N=info["grf_N"][1])
            for i, k in enumerate(LAT_KEYS):
                row[f"q_{k}_deg"] = np.degrees(info["q_lat"][i])
                row[f"qtarget_{k}_deg"] = np.degrees(info["q_lat_target"][i])
                row[f"tau_{k}_Nm"] = info["lat_torque"][i]
        if "cpg_net" in info:   # Phase 2 CPG outputs
            for i, leg in enumerate(("P", "N")):
                row[f"cpg_net_{leg}"] = float(info["cpg_net"][i])
                row[f"swing_{leg}"] = int(info["swing"][i])
            row["cpg_resets"] = int(info["cpg_resets"])
        if action is not None:
            for k, a in zip(JOINT_KEYS + LAT_KEYS, np.asarray(action).ravel()):
                row[f"action_{k}"] = float(a)
        self.rows.append(row)

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)

    def summary(self, max_steps: int | None = None) -> dict:
        df = self.frame()
        if df.empty:
            return {}
        mass = float(df.mass_kg.iloc[0])
        dist = float(df.x.iloc[-1] - df.x.iloc[0])
        dt = float(df.t.diff().median()) if len(df) > 1 else float("nan")
        duration = len(df) * dt
        out = {"steps": len(df), "duration_s": duration,
               "fell": bool(df.fell.iloc[-1]) or (max_steps is not None and len(df) < max_steps),
               "distance_m": dist, "speed_mps": dist / duration if duration > 0 else float("nan"),
               "mean_reward": float(df.reward.mean())}
        for k in JOINT_KEYS:
            err = df[f"q_{k}_deg"] - df[f"qref_{k}_deg"]
            out[f"rmse_{k}_deg"] = float(np.sqrt(np.mean(err ** 2)))
        # Step lengths at heel strike (contact 0 -> 1). The first strike is skipped
        # (it comes from the initial pose), and a step counts only if the striking
        # heel lands ahead of the other one. Gait metrics need at least
        # MIN_STEPS valid steps per leg; otherwise they are NaN (not enough walking).
        steps, n_valid = {}, {}
        for leg, other in (("P", "N"), ("N", "P")):
            c = df[f"contact_{leg}"].to_numpy()
            strikes = np.where((c[1:] == 1) & (c[:-1] == 0))[0] + 1
            lengths = (df[f"heel_x_{leg}"].to_numpy() - df[f"heel_x_{other}"].to_numpy())[strikes][1:]
            lengths = lengths[lengths > 0.02]
            n_valid[leg] = len(lengths)
            steps[leg] = float(np.mean(lengths)) if len(lengths) >= MIN_STEPS else float("nan")
            out[f"n_steps_{leg}"] = int(len(lengths))
        out.update(step_P_m=steps["P"], step_N_m=steps["N"],
                   step_asym_pct=symmetry_pct(steps["P"], steps["N"]))
        enough = min(n_valid.values()) >= MIN_STEPS
        bw = mass * G
        peak = {leg: float(df[f"grf_{leg}_z_N"].max()) for leg in ("P", "N")}
        out.update(grf_peak_P_bw=peak["P"] / bw, grf_peak_N_bw=peak["N"] / bw,
                   grf_asym_pct=symmetry_pct(peak["P"], peak["N"]) if enough else float("nan"))
        wh, we = float(df.work_human_J.sum()), float(df.work_exo_J.sum())
        out.update(work_human_J=wh, work_exo_J=we)
        denom = mass * G * dist
        out["cot_total"] = (wh + we) / denom if dist > 0.05 else float("nan")
        out["cot_human"] = wh / denom if dist > 0.05 else float("nan")
        for k in EXO_KEYS:
            out[f"exo_mean_abs_{k}_Nm"] = float(df[f"exo_{k}_Nm"].abs().mean())
        return out

    def save(self, out_dir: str | Path, episode: int, extra: dict | None = None,
             max_steps: int | None = None) -> dict:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.frame().to_csv(out_dir / f"episode_{episode:04d}.csv", index=False)
        summ = {"episode": episode, **(extra or {}), **self.summary(max_steps)}
        path = out_dir / "summary.csv"
        pd.DataFrame([summ]).to_csv(path, mode="a", header=not path.exists(), index=False)
        return summ


try:  # the recorder itself works without gymnasium (used in tests)
    import gymnasium as gym
    _WrapperBase = gym.Wrapper
except ImportError:  # pragma: no cover
    _WrapperBase = object


class LoggingWrapper(_WrapperBase):
    """Writes episode_XXXX.csv and summary.csv to out_dir for every finished episode."""

    def __init__(self, env: gym.Env, out_dir: str | Path, extra: dict | None = None):
        super().__init__(env)
        self.out_dir = Path(out_dir)
        self.extra = extra or {}
        self.recorder = EpisodeRecorder()
        self.episode = 0
        self.last_summary: dict | None = None

    def reset(self, **kwargs):
        self.recorder.clear()
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.recorder.add(info, reward, action)
        if terminated or truncated:
            self.last_summary = self.recorder.save(
                self.out_dir, self.episode, self.extra, max_steps=self.env.unwrapped.max_steps)
            info = {**info, "episode_summary": self.last_summary}
            self.episode += 1
            self.recorder.clear()
        return obs, reward, terminated, truncated, info
