"""Phase 4 test: CPG alone, RL alone and the CPG + RL hybrid, on the same body, ground, pushes and measures.

    python experiments/hybrid_eval.py                      # everything (raw output in logs/phase4/eval)
    python experiments/hybrid_eval.py --only bands push

Parts
  bands       level walking at 1 kHz against every human band (as in Phase 2), and the cost of transport
  terrain     the fixed Phase 3 suite: 8 kinds of ground, medium and hard, --courses each
  sweep       success against difficulty from 0.25 to 1.5 (training stops at 1.0)
  push        recovery: the same random pushes for everyone (100-300 N for 0.1 s on the trunk, any direction,
              any moment of the stride) on level ground, and 150 N on ground none of them trained on. Falls and time to recover
  kick        the CPG's rhythm thrown a quarter cycle off at a random moment (the RL walker has no rhythm)
  adaptation  constant grades from -10 to +10 deg: how each walker changes its gait, and which CPG settings
              the hybrid's policy uses to do it

Every part skips nothing silently: a fall is counted as a fall and its walk stays in the table.
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import walk3d_eval as W  # noqa: E402
from cpg3d_policy import cpg3d, cpg3d_sturdy  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONTROLLERS = {"CPG (most human)": cpg3d, "CPG (sturdy)": cpg3d_sturdy,
               "RL only": str(ROOT / "results/phase3/policy3d_terrain"),
               "CPG + RL": str(ROOT / "results/phase4/policy_hybrid")}
PUSHES = (100, 150, 200, 250, 300)
GRADES = (-10, -7.5, -5, -2.5, 0, 2.5, 5, 7.5, 10)
MARKERS = ("o", "s", "^", "D")


# --- one walk ---------------------------------------------------------------------------------
def bands_walk(spec, seed) -> dict:
    from exogait.biomech import TraceRecorder, assess_trace
    ctl, env = W._controller(spec), W._env(spec, 20.0, "flat")
    rec, work = TraceRecorder(env), 0.0
    obs, _ = env.reset(seed=seed)
    while True:
        obs, _, term, trunc, info = env.step(ctl.act(obs))
        work += info["work_human_J"]
        if term or trunc:
            break
    m = {k: v for k, v in assess_trace(rec.trace()).items() if np.isscalar(v)} if info["t"] > 5 else {}
    rec.detach()
    return {**m, "seed": seed, "fell": bool(term), "cot": work / (env.mass * 9.81 * max(info["x"], 0.5))}


def push_walk(spec, seed, t0, fx, fy, kind="flat", difficulty=0.0, course_seed=0, kick=False, seconds=13.0) -> dict:
    """One push (or rhythm kick) at t0. Recovered = from then on, for a full second, the trunk stays within
    2 deg of the range it had before the push and the 1 s mean speed within 0.1 m/s of what it was."""
    from exogait.terrain import make_course
    ctl, env = W._controller(spec), W._env(spec, seconds, "flat" if kind == "flat" else "mixed")
    obs, _ = env.reset(seed=seed, options={"course": make_course(kind, difficulty, course_seed)})
    rows, done = [], False
    while True:
        if not done and env.data.time >= t0:
            env.rhythm.kick(1, 0.25) if kick else env.push(fx, 0.1, lateral=fy)
            done = True
        obs, _, term, trunc, info = env.step(ctl.act(obs))
        rows.append((info["t"], info["dx"] / env.dt, info["root"][2], info["roll"]))
        if term or trunc:
            break
    out = {"seed": seed, "t0": t0, "fx": fx, "fy": fy, "fell": bool(term), "fell_before": bool(term and info["t"] < t0),
           "recovery_s": np.nan}
    if not term and kind == "flat":
        t, v, pitch, roll = np.array(rows).T
        n = int(round(1.0 / env.dt))
        v = np.convolve(v, np.ones(n) / n, mode="full")[:len(v)]           # mean of the last second
        pre, ok = (t > 2.5) & (t <= t0), np.ones(len(t), bool)
        for sig in (pitch, roll):
            ok &= (sig > sig[pre].min() - np.radians(2)) & (sig < sig[pre].max() + np.radians(2))
        settled = np.array([ok[i:i + n].all() and abs(v[min(i + n, len(v)) - 1] - v[pre].mean()) < 0.1
                            for i in range(len(t))])
        first = np.flatnonzero(settled & (t > t0 + 0.1) & (t < t[-1] - 1.0))
        out["recovery_s"] = float(t[first[0]] - t0) if len(first) else float(seconds - t0)
    return out


def grade_course(deg: float):
    from exogait.terrain.courses import LEAD_IN, NX, NY, XS, Course
    z = np.clip(np.tan(np.radians(deg)) * np.maximum(XS - LEAD_IN, 0), -3.9, 3.9)
    return Course("slope", abs(deg) / 10, 0, np.broadcast_to(z, (NY, NX)).copy())


def grade_walk(spec, deg, seed) -> dict:
    """Averages from 3 m onwards (the grade starts at 1.5 m)."""
    ctl, env = W._controller(spec), W._env(spec, 20.0, "mixed")
    obs, _ = env.reset(seed=seed, options={"course": grade_course(deg)})
    acts, rows, steps, down = [], [], [], np.array([True, True])
    while True:
        a = ctl.act(obs)
        obs, _, term, trunc, info = env.step(a)
        now = np.array([info["P_contact"], info["N_contact"]])
        if info["x"] > 3.0:
            rows.append((info["t"], info["x"], info["root"][2], info["work_human_J"]))
            acts.append(a)
            hx = (info["heel_x_P"], info["heel_x_N"])
            for i in np.flatnonzero(now & ~down):
                if hx[i] - hx[1 - i] > 0.05:
                    steps.append((info["t"], hx[i] - hx[1 - i]))
        down = now
        if term or trunc:
            break
    out = {"grade_deg": deg, "seed": seed, "fell": bool(term), "distance_m": info["x"]}
    if len(rows) > 150:
        t, x, pitch, work = np.array(rows).T
        out.update(speed_mps=(x[-1] - x[0]) / (t[-1] - t[0]), trunk_lean_deg=np.degrees(pitch.mean()),
                   cot=work.sum() / (env.mass * 9.81 * (x[-1] - x[0])))
        if len(steps) > 4:
            ts, ls = np.array(steps).T
            out.update(step_length_m=ls.mean(), cadence=60 / np.median(np.diff(ts)))
        if getattr(env, "modulated", False):
            from exogait.sim.hybrid3d import _SLOTS
            mean = env.task.scale * np.mean(acts, axis=0)
            for (name, _), v in zip(_SLOTS, mean):
                out[f"mod_{name}"] = out.get(f"mod_{name}", 0.0) + v / sum(n == name for n, _ in _SLOTS)
    return out


# --- parts ------------------------------------------------------------------------------------
def _run(pool, fn, specs, jobs) -> pd.DataFrame:
    df = pd.DataFrame(W.run_jobs(pool, fn, [(s, *j) for s in specs.values() for j in jobs]))
    df.insert(0, "controller", np.repeat(list(specs), len(jobs)))
    return df


def part_bands(pool, specs, a) -> str:
    from exogait.biomech import all_bands, band_table
    df = _run(pool, bands_walk, specs, [(W.START_SEED + i,) for i in range(a.seeds)])
    df.to_csv(a.out / "bands.csv", index=False)
    mean = {c: df[df.controller == c].mean(numeric_only=True).to_dict() for c in specs}
    bands = {k: b for k, b in all_bands().items() if k in df}
    lines = [band_table(mean, list(bands))]
    met = [sum(b.check(mean[c].get(k, np.nan)) == "ok" for k, b in bands.items()) for c in specs]
    lines.append(f"| **bands met, of {len(bands)}** | | " + " | ".join(f"**{n}**" for n in met) + " |")
    lines.append("| cost of transport | 0.2 to 0.3 | " + " | ".join(f"{mean[c]['cot']:.2f}" for c in specs) + " |")
    lines.append("| falls | 0 | " + " | ".join(f"{int(df[df.controller == c].fell.sum())}/{a.seeds}" for c in specs) + " |")
    return "\n".join(lines)


def part_terrain(pool, specs, a) -> str:
    df = W.part_terrain(pool, specs, a.courses)
    df.to_csv(a.out / "terrain.csv", index=False)
    return W.terrain_table(df)


def part_sweep(pool, specs, a) -> str:
    df = W.part_sweep(pool, specs, a.sweep_courses)
    df.to_csv(a.out / "sweep.csv", index=False)
    W.plot_sweep(df, a.out / "sweep.png")
    g = df.groupby(["difficulty", "controller"], sort=False).success.agg(["sum", "count"]).reset_index()
    out = ["| Difficulty | " + " | ".join(specs) + " |", "|---|" + "---|" * len(specs)]
    for d in W.SWEEP_LEVELS:
        row = [g[(g.difficulty == d) & (g.controller == c)].iloc[0] for c in specs]
        out.append(f"| {d} | " + " | ".join(f"{int(r['sum'])}/{int(r['count'])}" for r in row) + " |")
    return "\n".join(out + ["", "Courses completed, all seven kinds of ground together."])


def push_jobs(n: int) -> list:
    """n pushes per force: directions spread evenly round the circle, moments random over a stride."""
    rng, jobs = np.random.default_rng(44), []
    for f in PUSHES:
        for i in range(n):
            ang = 2 * np.pi * (i + rng.random()) / n
            jobs.append((9000 + len(jobs), 5 + rng.uniform(0, 1.2), f * np.cos(ang), f * np.sin(ang)))
    return jobs


def part_push(pool, specs, a) -> str:
    level = _run(pool, push_walk, specs, push_jobs(a.pushes))
    level["force"] = np.hypot(level.fx, level.fy).round().astype(int)
    rng, rough = np.random.default_rng(45), []
    for i in range(2 * a.pushes):
        ang = 2 * np.pi * (i + rng.random()) / (2 * a.pushes)
        rough.append((9500 + i, 5 + rng.uniform(0, 1.2), 150 * np.cos(ang), 150 * np.sin(ang), "mixed", 0.5, 3_000_000 + i))
    ground = _run(pool, push_walk, specs, rough)
    level.to_csv(a.out / "push_level.csv", index=False)
    ground.to_csv(a.out / "push_mixed_ground.csv", index=False)
    plot_push(level, a.out / "push.png")
    out = ["| Falls after a push of | " + " | ".join(specs) + " |", "|---|" + "---|" * len(specs)]
    cells = lambda df: " | ".join(f"{int(df[df.controller == c].fell.sum())}/{(df.controller == c).sum()}" for c in specs)
    out += [f"| {f} N | {cells(level[level.force == f])} |" for f in PUSHES]
    out.append(f"| all, level ground | {cells(level)} |")
    out.append(f"| 150 N on medium mixed ground | {cells(ground)} |")
    # Fair recovery times: only the pushes that every controller survived.
    fell = level.pivot(index="seed", columns="controller", values="fell")
    common = fell.index[~fell.any(axis=1)]
    med = [level[(level.controller == c) & level.seed.isin(common)].recovery_s.median() for c in specs]
    out.append(f"| median recovery time, the {len(common)} pushes all survived (s) | " + " | ".join(f"{v:.1f}" for v in med) + " |")
    return "\n".join(out)


def part_kick(pool, specs, a) -> str:
    own = {c: s for c, s in specs.items() if hasattr(W._env(s, 13.0, "flat").rhythm, "kick") and W._env(s, 13.0, "flat").uses_rhythm}
    rng = np.random.default_rng(46)
    df = _run(pool, push_walk, own, [(9700 + i, 5 + rng.uniform(0, 1.2), 0.0, 0.0, "flat", 0.0, 0, True) for i in range(2 * a.pushes)])
    df.to_csv(a.out / "kick.csv", index=False)
    out = ["| Rhythm thrown a quarter cycle off | " + " | ".join(own) + " |", "|---|" + "---|" * len(own)]
    return "\n".join(out + ["| falls | " + " | ".join(f"{int(df[df.controller == c].fell.sum())}/{(df.controller == c).sum()}" for c in own) + " |"])


def part_adaptation(pool, specs, a) -> str:
    df = _run(pool, grade_walk, specs, [(g, W.START_SEED + i) for g in GRADES for i in range(4)])
    df.to_csv(a.out / "adaptation.csv", index=False)
    plot_adaptation(df, a.out / "adaptation.png")
    out = ["| Grade (deg) | " + " | ".join(f"{c}: falls, distance" for c in specs) + " |", "|---|" + "---|" * len(specs)]
    for g in GRADES:
        d = df[df.grade_deg == g]
        out.append(f"| {g:+g} | " + " | ".join(f"{int(d[d.controller == c].fell.sum())}/4, {d[d.controller == c].distance_m.mean():.1f} m" for c in specs) + " |")
    mod = [c for c in df if c.startswith("mod_")]
    if mod:
        m = df[df[mod[0]].notna()].groupby("grade_deg")[mod].mean()
        out += ["", "What the hybrid's policy sets (mean offset on the CPG's own value; rad, tempo relative, width m):", "",
                "| Grade (deg) | " + " | ".join(c[4:] for c in mod) + " |", "|---|" + "---|" * len(mod)]
        out += [f"| {g:+g} | " + " | ".join(f"{v:+.3f}" for v in r) + " |" for g, r in zip(m.index, m.to_numpy())]
    return "\n".join(out)


# --- figures ----------------------------------------------------------------------------------
def plot_push(df, path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    for c, col, mk in zip(dict.fromkeys(df.controller), W.COLOURS, MARKERS):
        g = df[df.controller == c].groupby("force").fell.agg(["sum", "count"])
        ax.plot(g.index, 100 * g["sum"] / g["count"], marker=mk, color=col, lw=2, ms=7, mec="white", label=c)
    ax.set(xlabel="push on the trunk for 0.1 s (N), any direction and moment", ylim=(-3, 103), xticks=PUSHES)
    ax.set_title("Falls after a random push on level ground (%)", loc="left", fontsize=11)
    ax.legend(frameon=False)
    W._axes(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_adaptation(df, path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.6), sharex=True)
    gait = (("speed_mps", "Speed (m/s)"), ("step_length_m", "Step length (m)"), ("cadence", "Cadence (steps/min)"),
            ("trunk_lean_deg", "Trunk lean (deg, + forward)"))
    for ax, (k, title) in zip(axes[0], gait):
        for c, col, mk in zip(dict.fromkeys(df.controller), W.COLOURS, MARKERS):
            d = df[(df.controller == c) & ~df.fell]
            if k in d:
                g = d.groupby("grade_deg")[k].mean()
                ax.plot(g.index, g, marker=mk, color=col, lw=2, ms=6, mec="white", label=c)
        ax.set_title(title, loc="left", fontsize=11)
    axes[0, 0].legend(frameon=False, fontsize=8)
    d = df[(df.controller == list(dict.fromkeys(df.controller))[-1]) & ~df.fell]
    for ax, (keys, title) in zip(axes[1], ((("tempo",), "Policy: tempo offset (%)"), (("lean", "thigh"), "Policy: lean, step length (deg)"),
                                           (("knee_swing", "knee_stance"), "Policy: knee offsets (deg)"),
                                           (("ankle_swing", "ankle_stance", "push"), "Policy: ankle offsets (deg)"))):
        for k, mk, col in zip(keys, MARKERS, ("#4a3aa7", "#2a78d6", "#1baf7a")):
            if f"mod_{k}" in d:
                g = d.groupby("grade_deg")[f"mod_{k}"].mean() * (100 if k == "tempo" else 180 / np.pi)
                ax.plot(g.index, g, marker=mk, color=col, lw=2, ms=6, mec="white", label=k.replace("_", " "))
        ax.axhline(0, color="#a3a29b", lw=0.8)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel("grade (deg, + uphill)")
        if len(keys) > 1:
            ax.legend(frameon=False, fontsize=8)
    for ax in axes.flat:
        W._axes(ax)
    fig.suptitle("Walking up and down constant grades (walks without a fall)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


PARTS = {"bands": part_bands, "terrain": part_terrain, "push": part_push, "kick": part_kick,
         "adaptation": part_adaptation, "sweep": part_sweep}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--controllers", nargs="*", metavar="LABEL=FOLDER",
                    help="instead of the four standard ones; the folders cpg and cpg_sturdy mean the CPG walkers")
    ap.add_argument("--only", nargs="*", choices=list(PARTS))
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--courses", type=int, default=20)
    ap.add_argument("--sweep-courses", type=int, default=10)
    ap.add_argument("--pushes", type=int, default=24, help="per force")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--out", type=Path, default=Path("logs/phase4/eval"))
    a = ap.parse_args(argv)
    specs = CONTROLLERS
    if a.controllers:
        named = {"cpg": cpg3d, "cpg_sturdy": cpg3d_sturdy}
        specs = {k: named.get(v, v) for k, v in (c.split("=", 1) for c in a.controllers)}
    a.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as pool:
        for name in a.only or PARTS:
            table = PARTS[name](pool, specs, a)
            (a.out / f"{name}.md").write_text(table + "\n")
            print(f"\n--- {name} ---\n{table}", flush=True)


if __name__ == "__main__":
    main()
