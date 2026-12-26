"""Tests walking controllers on the 3D body: human-likeness on level ground, terrain, pushes.

    python experiments/walk3d_eval.py --controllers "RL terrain=results/phase3/policy3d" --only gait terrain

Every controller gets the same body, the same starting states and the same courses (exogait/terrain/suite.py),
always at the 1 ms physics step. A controller is given as  label=folder  (a trained run folder) or
label=module:function  (a function that returns an object with act(obs) and make_env(seconds, terrain); the
3D CPG walker is  cpg3d_policy:cpg3d).

Parts
  gait     level ground, --seeds episodes, sampled at 1 kHz and scored against the human bands
  terrain  the fixed suite: every family at medium (0.5) and hard (1.0), --courses courses each
  sweep    success against difficulty from 0.25 to 1.5 (training stops at 1.0), --sweep-courses courses each
  push     largest push survived: forward, backward, left, right (0.1 s on the torso)

Success on a course = no fall in 20 s AND at least half the distance asked for (standing still or being
stuck at an obstacle is not a success). Intervals are 95 % Wilson score intervals.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SECONDS = 20.0
START_SEED = 1000                 # starting states no policy trained on
SWEEP_LEVELS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5)
COLOURS = ("#2a78d6", "#1baf7a", "#eda100", "#4a3aa7")
FAMILY = {"flat": "Level", "slope": "Slopes", "side": "Side slopes", "rough": "Uneven", "obstacles": "Obstacles",
          "waves": "Waves*", "steps": "Steps*", "mixed": "Mixed*"}


class Policy3D:
    """A trained 3D run folder (model.zip, vecnormalize.pkl, config.json)."""

    def __init__(self, run):
        import pickle

        import torch
        from stable_baselines3 import PPO
        torch.set_num_threads(1)
        run = Path(run)
        self.cfg = json.loads((run / "config.json").read_text())
        self.model = PPO.load(run / "model.zip", device="cpu")
        with open(run / "vecnormalize.pkl", "rb") as f:
            self.norm = pickle.load(f)

    def act(self, obs):
        o = self.norm.normalize_obs(np.asarray(obs, dtype=np.float32)[None])
        return self.model.predict(o, deterministic=True)[0][0]

    def make_env(self, seconds=SECONDS, terrain="flat", **kw):
        from exogait.sim.config import SimConfig
        from exogait.sim.env import ExoGaitEnv
        return ExoGaitEnv(**{**self.cfg, "terrain": terrain}, config=SimConfig(episode_seconds=seconds), **kw)


_cache: dict = {}
_FUNCTION = re.compile(r"[A-Za-z_]\w+:[A-Za-z_]\w*")      # module:function, never a Windows path


def _controller(spec):
    """Controllers are loaded once per worker process. spec: run folder, "module:function", or a function."""
    if spec not in _cache:
        if callable(spec):
            _cache[spec] = spec()
        elif _FUNCTION.fullmatch(str(spec)):
            module, name = spec.split(":")
            _cache[spec] = getattr(importlib.import_module(module), name)()
        else:
            _cache[spec] = Policy3D(spec)
    return _cache[spec]


def _env(spec, seconds, terrain):
    key = (spec, seconds, terrain)
    if key not in _cache:
        _cache[key] = _controller(spec).make_env(seconds=seconds, terrain=terrain)
    return _cache[key]


# --- one episode ------------------------------------------------------------------------------
def walk_course(spec, kind="flat", difficulty=0.0, course_seed=0, seed=START_SEED, push=None, seconds=SECONDS) -> dict:
    """One episode on one course. push = (forward N, sideways N) at t = 5 s for 0.1 s."""
    from exogait.terrain import make_course
    ctl, env = _controller(spec), _env(spec, seconds, "flat" if kind == "flat" else "mixed")
    course = make_course(kind, difficulty, course_seed)
    obs, _ = env.reset(seed=seed, options={"course": course})
    work, y_max, pushed = 0.0, 0.0, False
    while True:
        if push and not pushed and env.data.time >= 5.0:
            env.push(push[0], 0.1, lateral=push[1])
            pushed = True
        obs, _, term, trunc, info = env.step(ctl.act(obs))
        work += info["work_human_J"]
        y_max = max(y_max, abs(info["y"]))
        if term or trunc:
            break
    x, t = info["x"], info["t"]
    goal = getattr(env, "target_speed", 1.0) * seconds
    return {"kind": kind, "difficulty": difficulty, "course": course_seed, "fell": bool(term), "time_s": t,
            "distance_m": x, "speed_mps": x / t, "success": bool(not term and x >= 0.5 * goal),
            "cot": work / (env.mass * 9.81 * x) if x > 0.5 else np.nan, "drift_m": y_max,
            "bars_passed": sum(b.x + b.length / 2 < x for b in course.bars)}


def gait_trace(spec, seed=START_SEED, seconds=SECONDS) -> tuple[dict, bool]:
    """Level walking sampled at 1 kHz, in the format of exogait.biomech.assess_trace, plus 3D signals."""
    ctl, env = _controller(spec), _env(spec, seconds, "flat")
    keys = ("t", "load_P", "load_N", "hip_P", "hip_N", "knee_P", "knee_N", "ankle_P", "ankle_N", "abd_P", "abd_N",
            "heel_z_P", "heel_z_N", "heel_y_P", "heel_y_N", "torso_height", "pitch", "roll", "yaw", "x", "y")
    rows, ix, mg = [], env.ix, env.mass * 9.81

    def hook(e):
        q, s = e.data.qpos, e.data.site_xpos
        hp, hn = s[e._heel["P"]], s[e._heel["N"]]
        j = q[e.qj]
        rows.append((e.data.time, e.foot_grf("P")[2] / mg, e.foot_grf("N")[2] / mg, j[0], j[3], j[1], j[4], j[2], j[5],
                     j[6], j[9], hp[2], hn[2], hp[1], hn[1], e.torso_height, q[ix["pitch"]], q[ix["roll"]],
                     q[ix["yaw"]], q[ix["x"]], q[ix["y"]]))

    env.substep_hook = hook
    try:
        obs, _ = env.reset(seed=seed)
        while True:
            obs, _, term, trunc, _ = env.step(ctl.act(obs))
            if term or trunc:
                break
    finally:
        env.substep_hook = None
    tr = dict(zip(keys, np.array(rows).T))
    for leg in "PN":
        tr[f"thigh_{leg}"] = tr[f"hip_{leg}"] - tr["pitch"]
        tr[f"heel_vz_{leg}"] = np.gradient(tr[f"heel_z_{leg}"], tr["t"])
    return tr, bool(term)


def gait_metrics(spec, seed) -> dict:
    """The human-band measures plus sideways ones."""
    from exogait.biomech import assess_trace
    tr, fell = gait_trace(spec, seed)
    m = {k: v for k, v in assess_trace(tr).items() if np.isscalar(v)}
    late = tr["t"] > 2.0
    both = late & (tr["load_P"] > 0.02) & (tr["load_N"] > 0.02)
    width = np.abs(tr["heel_y_P"] - tr["heel_y_N"])
    m.update(fell=fell, seed=seed, speed_mps=float(tr["x"][-1] / tr["t"][-1]),
             step_width_cm=float(np.median(width[both]) * 100) if both.any() else np.nan,
             sway_cm=float(np.ptp(tr["y"][late] - _smooth(tr["y"][late], 1200)) * 100) if late.sum() > 2400 else np.nan,
             trunk_lean_deg=float(np.degrees(tr["pitch"][late].mean())) if late.any() else np.nan,
             roll_range_deg=float(np.degrees(np.ptp(tr["roll"][late]))) if late.any() else np.nan)
    return m


def _smooth(v, n):
    """Moving average with the edges held (removes slow drift from the sway)."""
    k = np.ones(n) / n
    return np.convolve(np.pad(v, (n // 2, n - 1 - n // 2), mode="edge"), k, mode="valid")


# --- parts ----------------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def run_jobs(pool, fn, jobs) -> list:
    return [f.result() for f in [pool.submit(fn, *j) for j in jobs]]


def part_gait(pool, specs, seeds) -> pd.DataFrame:
    jobs = [(s, START_SEED + i) for s in specs.values() for i in range(seeds)]
    df = pd.DataFrame(run_jobs(pool, gait_metrics, jobs))
    df.insert(0, "controller", np.repeat(list(specs), seeds))
    return df


def part_terrain(pool, specs, n) -> pd.DataFrame:
    from exogait.terrain.suite import test_courses
    cs = test_courses(n)
    jobs = [(s, c.kind, c.difficulty, c.seed, START_SEED + c.seed % 1000) for s in specs.values() for c in cs]
    df = pd.DataFrame(run_jobs(pool, walk_course, jobs))
    df.insert(0, "controller", np.repeat(list(specs), len(cs)))
    return df


def part_sweep(pool, specs, n) -> pd.DataFrame:
    from exogait.terrain.suite import test_courses
    cs = test_courses(n, kinds=[k for k in FAMILY if k != "flat"], levels=SWEEP_LEVELS)
    jobs = [(s, c.kind, c.difficulty, c.seed, START_SEED + c.seed % 1000) for s in specs.values() for c in cs]
    df = pd.DataFrame(run_jobs(pool, walk_course, jobs))
    df.insert(0, "controller", np.repeat(list(specs), len(cs)))
    return df


def _max_push(spec, direction, starts=3, step=25, top=400) -> float:
    best = 0.0
    for f in range(step, top + 1, step):
        push = (f * direction[0], f * direction[1])
        if any(walk_course(spec, seed=START_SEED + i, push=push, seconds=10.0)["fell"] for i in range(starts)):
            break
        best = float(f)
    return best


def part_push(pool, specs) -> pd.DataFrame:
    dirs = {"forward": (1, 0), "backward": (-1, 0), "left": (0, 1), "right": (0, -1)}
    vals = run_jobs(pool, _max_push, [(s, d) for s in specs.values() for d in dirs.values()])
    return pd.DataFrame(np.array(vals).reshape(len(specs), -1), index=pd.Index(specs, name="controller"),
                        columns=[f"push_{d}_N" for d in dirs]).reset_index()


# --- tables and figures -----------------------------------------------------------------------
def gait_table(df: pd.DataFrame) -> str:
    from exogait.biomech import HUMAN_WALKING, band_table
    names = list(dict.fromkeys(df.controller))
    mean = {c: df[df.controller == c].mean(numeric_only=True).to_dict() for c in names}
    lines = [band_table(mean, [k for k in HUMAN_WALKING if k in df])]
    for key, unit, human in (("trunk_lean_deg", "deg", "-4.3 to 6.9"),
                             ("step_width_cm", "cm", "11 to 23"), ("sway_cm", "cm", "-"),
                             ("roll_range_deg", "deg", "0 to 10"), ("speed_mps", "m/s", "1 to 1.4")):
        lines.append(f"| {key} ({unit}) | {human} | " + " | ".join(f"{mean[c][key]:.2f}" for c in names) + " |")
    falls = [f"{int(df[df.controller == c].fell.sum())}/{int((df.controller == c).sum())}" for c in names]
    return "\n".join(lines + ["| falls | 0 | " + " | ".join(falls) + " |"])


def terrain_table(df: pd.DataFrame) -> str:
    names = list(dict.fromkeys(df.controller))
    out = ["| Terrain | Level | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    for kind in FAMILY:
        for d in sorted(df[df.kind == kind].difficulty.unique()):
            cells = []
            for c in names:
                g = df[(df.controller == c) & (df.kind == kind) & (df.difficulty == d)]
                lo, hi = wilson(int(g.success.sum()), len(g))
                cells.append(f"{g.success.mean():.0%} ({lo:.0%}-{hi:.0%}), {g.distance_m.mean():.1f} m")
            out.append(f"| {FAMILY[kind]} | {'-' if kind == 'flat' else 'hard' if d >= 1 else 'medium'} | "
                       + " | ".join(cells) + " |")
    return "\n".join(out + ["", "Success rate (95 % interval), mean distance in 20 s. * = never seen in training."])


def _axes(ax):
    ax.grid(axis="y", color="#e1e0d9", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)


def plot_sweep(df: pd.DataFrame, out: Path) -> None:
    names, kinds = list(dict.fromkeys(df.controller)), [k for k in FAMILY if k != "flat"]
    fig, axes = plt.subplots(2, 4, figsize=(13, 6), sharey=True)
    for ax, kind in zip(axes.flat, kinds):
        ax.axvspan(1.0, 1.5, color="#f0efec", zorder=0)
        for c, col in zip(names, COLOURS):
            g = df[(df.controller == c) & (df.kind == kind)].groupby("difficulty").success.agg(["sum", "count"])
            ci = np.array([wilson(int(k), int(n)) for k, n in g.to_numpy()])
            ax.fill_between(g.index, ci[:, 0] * 100, ci[:, 1] * 100, color=col, alpha=0.12, lw=0)
            ax.plot(g.index, g["sum"] / g["count"] * 100, "-o", color=col, lw=2, ms=5, label=c)
        ax.set_title(FAMILY[kind], fontsize=11, loc="left")
        ax.set_ylim(-3, 103)
        ax.set_xlabel("difficulty")
        _axes(ax)
    axes[0, 0].set_ylabel("courses completed (%)")
    axes[1, 0].set_ylabel("courses completed (%)")
    last = axes.flat[-1]
    last.axis("off")
    last.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper left", frameon=False)
    last.text(0.02, 0.35, "Grey: harder than anything in training\n* family never seen in training\n"
              "Bands: 95 % interval", transform=last.transAxes, fontsize=9, color="#52514e", va="top")
    fig.suptitle("Courses completed against difficulty", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--controllers", nargs="+", required=True, metavar="LABEL=FOLDER_OR_FUNCTION")
    ap.add_argument("--only", nargs="*", choices=["gait", "terrain", "sweep", "push"])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--courses", type=int, default=20)
    ap.add_argument("--sweep-courses", type=int, default=10)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--out", type=Path, default=Path("logs/phase3/eval3d"))
    a = ap.parse_args()
    specs = dict(c.split("=", 1) for c in a.controllers)
    a.out.mkdir(parents=True, exist_ok=True)
    parts = a.only or ["gait", "terrain", "sweep", "push"]
    with ProcessPoolExecutor(a.workers) as pool:
        if "gait" in parts:
            df = part_gait(pool, specs, a.seeds)
            df.to_csv(a.out / "gait.csv", index=False)
            (a.out / "gait_table.md").write_text(gait_table(df) + "\n")
            print(gait_table(df), "\n", flush=True)
        if "terrain" in parts:
            df = part_terrain(pool, specs, a.courses)
            df.to_csv(a.out / "terrain.csv", index=False)
            (a.out / "terrain_table.md").write_text(terrain_table(df) + "\n")
            print(terrain_table(df), "\n", flush=True)
        if "push" in parts:
            df = part_push(pool, specs)
            df.to_csv(a.out / "push.csv", index=False)
            print(df.to_string(index=False), "\n", flush=True)
        if "sweep" in parts:
            df = part_sweep(pool, specs, a.sweep_courses)
            df.to_csv(a.out / "sweep.csv", index=False)
            plot_sweep(df, a.out / "sweep.png")
            print(f"saved {a.out / 'sweep.png'}")


if __name__ == "__main__":
    main()
