"""Measures the human-like 3D CPG walker against healthy walking and the Phase 2 walker.

    python experiments/cpg_human_eval.py                     # everything, raw output in logs/phase2/human
    python experiments/cpg_human_eval.py --only bands push

Parts (--only picks some):
  bands       --seeds walks of 20 s per walker, measured at 1 kHz, each number against its human
              band -> table.md, metrics.csv, curves.png (joint angles over the stride on top of
              118 able-bodied adults), footprints.png (sideways balance seen from above)
  robustness  the same three tests as the coupling study, 6 walks each: plain, neural noise on
              the CPG drive (sd 0.05), and a quarter-cycle rhythm kick at 10 s
  push        largest push survived (0.1 s on the trunk, 3 starts x 2 moments in the stride):
              forward, backward, and to each side
  ablation    what each part is for: the 3D walker with one part switched off, not re-tuned
  disturb     falls after 96 random pushes (100-250 N, any direction, any moment) and 48 quarter-cycle
              rhythm kicks at random moments. Needs many walks: the same kick can be harmless or fatal
              depending on where in the stride it lands
  bodies      the same parameters on the body sizes of all 50 patients, one walk each -> bodies.csv
Everything also goes to results.json.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cpg_tune_human import NORM_CURVES, walk  # noqa: E402
from exogait.biomech import TraceRecorder, all_bands, assess_trace, band_table, stride_curves  # noqa: E402
from exogait.control.cpg import CPGWalkParams  # noqa: E402
from exogait.control.cpg3d import HumanCPGParams  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NEW, OLD = ROOT / "results/phase2/cpg3d_params.json", ROOT / "results/phase2/cpg_params.json"
COL = {"Phase 2 (2D)": "#7f7f7f", "Human-like (3D)": "#c0392b"}

ABLATIONS = {
    "full walker": {},
    "no foot placement (XcoM)": dict(_no_placement=True),
    "no speed in foot placement": dict(k_lat=0.0),
    "no abductor weight support": dict(abd_ff=0.0),
    "no ankle roll": dict(k_cop=0.0),
    "no heading control": dict(k_yaw=0.0, d_yaw=0.0),
    "no pre-swing": dict(preswing=0.0, hip_pull=0.0),
    "no ankle push-off": dict(ank_push=0.0, ank_pre=0.0, k_push=0.0),
    "no knee yield": dict(yield_gain=0.0),
    "no touchdown reset": dict(phase_reset=False),
}


def old_walk(seed, seconds, noise=0.0, push=None, kick_at=None, keep_trace=False) -> dict:
    """The Phase 2 walker on the 2D body, measured the same way."""
    from exogait.sim.config import SimConfig
    from exogait.sim.env import ExoGaitEnv
    p = CPGWalkParams.load(OLD).replace(drive_noise=noise)
    env = ExoGaitEnv(subject=2, controller="cpg", rhythm="matsuoka", rhythm_kwargs={"params": p},
                     init_noise=0.02, config=SimConfig(episode_seconds=seconds))
    rec = TraceRecorder(env)
    env.reset(seed=seed)
    work = 0.0
    while True:
        if push is not None and env.data.time >= push[0]:
            env.push(push[1], 0.1)
            push = None
        if kick_at is not None and env.data.time >= kick_at:
            env.rhythm.kick(1, 0.25)
            kick_at = None
        _, _, term, trunc, info = env.step(np.zeros(6))
        work += info["work_human_J"]
        if term or trunc:
            break
    out = {"fell": bool(term), "time_s": info["t"], "metrics": {}}
    if info["t"] > 5.0:
        tr = rec.trace()
        out["metrics"] = {**assess_trace(tr), "cot": work / (env.mass * 9.81 * info["x"])}
        if keep_trace:
            out["trace"], out["curves"] = tr, stride_curves(tr)
    rec.detach()
    return out


def _run(job: dict) -> dict:
    kw = dict(seed=job["seed"], seconds=job.get("seconds", 20.0), push=job.get("push"),
              kick_at=job.get("kick_at"), keep_trace=job.get("trace", False))
    if job.get("subject"):
        kw["subject"] = job["subject"]
    if job["walker"] == "old":
        r = old_walk(noise=job.get("noise", 0.0), **kw)
    else:
        ch = dict(job.get("change", {}))
        no_place = ch.pop("_no_placement", False)
        p = HumanCPGParams.load(job["params"]).replace(drive_noise=job.get("noise", 0.0), **ch)
        if no_place:      # the swing leg just hangs under the hip instead of being aimed
            from exogait.control import cpg3d
            orig = cpg3d.HumanCPGWalker._lateral_targets
            def hang(self, env, i):  # noqa: E306
                _, rot, inv = orig(self, env, i)
                return 0.0, rot, inv
            cpg3d.HumanCPGWalker._lateral_targets = hang
            try:
                r = walk(p, 3, **kw)
            finally:
                cpg3d.HumanCPGWalker._lateral_targets = orig
        else:
            r = walk(p, 3, **kw)
    r["job"] = {k: v for k, v in job.items() if k != "trace"}
    return r


def mean_metrics(rs: list[dict]) -> dict:
    ms = [r["metrics"] for r in rs if r["metrics"]]
    keys = sorted({k for m in ms for k in m})
    return {k: float(np.nanmean([m.get(k, np.nan) for m in ms])) for k in keys}


def part_bands(pool, a, out: Path) -> dict:
    names = {"old": "Phase 2 (2D)", "new": "Human-like (3D)"}
    jobs = [dict(walker=w, params=str(a.params), seed=2000 + s, trace=True) for w in names for s in range(a.seeds)]
    rs = pool.map(_run, jobs, chunksize=1)
    res, rows = {}, []
    for w, name in names.items():
        mine = [r for r in rs if r["job"]["walker"] == w]
        res[name] = {**mean_metrics(mine), "falls": sum(r["fell"] for r in mine), "walks": len(mine)}
        rows += [{"walker": name, "seed": r["job"]["seed"], "fell": r["fell"], **r["metrics"]} for r in mine]
    pd.DataFrame(rows).round(4).to_csv(out / "metrics.csv", index=False)
    keys = list(all_bands())
    table = band_table(res, keys)
    table += "\n| cost of transport | (0.2-0.3 mechanical) | " + " | ".join(f"{r['cot']:.2f}" for r in res.values()) + " |"
    table += "\n| falls | 0 | " + " | ".join(f"{r['falls']}/{r['walks']}" for r in res.values()) + " |"
    for name, r in res.items():
        vals = [(k, all_bands()[k].check(r.get(k, np.nan))) for k in keys]
        r["bands_met"] = sum(v == "ok" for _, v in vals)
        r["bands_measured"] = sum(v != "n/a" for _, v in vals)
    table += "\n| bands met | | " + " | ".join(f"{r['bands_met']} of {r['bands_measured']}" for r in res.values()) + " |"
    (out / "table.md").write_text(table + "\n")
    print(table)
    plot_curves({names[r["job"]["walker"]]: r for r in reversed(rs)}, out / "curves.png")
    plot_footprints(next(r for r in rs if r["job"]["walker"] == "new"), out / "footprints.png")
    return res


def plot_curves(rs: dict, path: Path) -> None:
    norm = json.loads(NORM_CURVES.read_text())
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.9))
    x = np.arange(101)
    for a, k, title in zip(ax, ("thigh", "knee", "ankle"), ("Thigh from vertical", "Knee flexion", "Ankle dorsiflexion")):
        mu, sd = np.array(norm[k]["mean"]), np.array(norm[k]["sd"])
        a.fill_between(x, mu - 2 * sd, mu + 2 * sd, color="#2e8b57", alpha=0.2, lw=0,
                       label=f"{norm['n_subjects']} healthy adults (mean ± 2 SD)")
        a.plot(x, mu, color="#2e8b57", lw=1)
        for name in COL:
            if name in rs:
                a.plot(x, rs[name]["curves"][k], color=COL[name], lw=1.8, label=name)
        a.set_title(f"{title} (deg)")
    mu, sd = np.array(norm["grf_z"]["mean"]), np.array(norm["grf_z"]["sd"])
    ax[3].fill_between(x, mu - 2 * sd, mu + 2 * sd, color="#2e8b57", alpha=0.2, lw=0)
    for name in COL:
        if name in rs:
            c = load_curve(rs[name]["trace"])
            ax[3].plot(x, c, color=COL[name], lw=1.8)
    ax[3].set_title("Foot load (body weights)")
    for a in ax:
        a.set_xlabel("% of stride from heel strike")
        a.grid(alpha=0.25)
        a.spines[["top", "right"]].set_visible(False)
    ax[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def load_curve(tr: dict) -> np.ndarray:
    return np.radians(stride_curves(tr, keys=("load",))["load"])


def plot_footprints(r: dict, path: Path, window=(8.0, 14.0)) -> None:
    """From above: centre of mass, extrapolated centre of mass and where the feet stood."""
    tr = r["trace"]
    m = (tr["t"] >= window[0]) & (tr["t"] <= window[1])
    fig, ax = plt.subplots(figsize=(12, 3.2))
    for leg, c in (("P", "#c0392b"), ("N", "#2c6fbb")):
        down = m & (tr[f"load_{leg}"] > 0.3)
        starts = np.where(np.diff(down.astype(int)) == 1)[0] + 1
        for j, s in enumerate(starts):
            ax.add_patch(plt.Rectangle((tr["foot_x_" + leg][s], tr[f"foot_y_{leg}"][s] * 100 - 4.4), 0.24, 8.8,
                                       color=c, alpha=0.3, lw=0, label=f"{'paretic' if leg == 'P' else 'non-paretic'}-side foot" if j == 0 else None))
    ax.plot(tr["com_x"][m], tr["com_y"][m] * 100, color="k", lw=1.6, label="centre of mass")
    ax.plot(tr["com_x"][m], tr["xcom_y"][m] * 100, color="#e67e22", lw=1.2, label="extrapolated centre of mass")
    ax.set_xlabel("forward (m)")
    ax.set_ylabel("sideways (cm)")
    ax.legend(fontsize=8, ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.2))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def part_robustness(pool, a, out: Path) -> dict:
    tests = {"plain": {}, "noise": dict(noise=0.05), "kick": dict(kick_at=10.0)}
    jobs = [dict(walker=w, params=str(a.params), test=t, seed=3000 + s, **kw)
            for w in ("old", "new") for t, kw in tests.items() for s in range(6)]
    rs = pool.map(_run, jobs, chunksize=1)
    res = {w: {t: sum(r["fell"] for r in rs if r["job"]["walker"] == w and r["job"]["test"] == t)
               for t in tests} for w in ("old", "new")}
    for w, r in res.items():
        print(f"{w}: falls out of 6: " + ", ".join(f"{t} {n}" for t, n in r.items()))
    return res


DIRS = {"forward": (1, 0), "backward": (-1, 0), "left": (0, 1), "right": (0, -1)}


def part_push(pool, a, out: Path, step=25, top=400) -> dict:
    """All pushes at once (no early stop), then the largest force below the first fall."""
    forces = range(step, top + 1, step)
    jobs = []
    for w in ("old", "new"):
        for d, (fx, fy) in DIRS.items():
            if w == "old" and fy:
                continue
            for f in forces:
                for s in range(3):
                    for t0 in (5.0, 5.5):
                        jobs.append(dict(walker=w, params=str(a.params), seed=4000 + s, seconds=9.0, dir=d, force=f,
                                         push=(t0, fx * f, fy * f)))
    rs = pool.map(_run, jobs, chunksize=4)
    res = {}
    for w in ("old", "new"):
        res[w] = {}
        for d in DIRS:
            fell = {f: sum(r["fell"] for r in rs if r["job"]["walker"] == w and r["job"]["dir"] == d
                           and r["job"]["force"] == f) for f in forces}
            if not any(r["job"]["walker"] == w and r["job"]["dir"] == d for r in rs):
                continue
            best = 0
            for f in forces:
                if fell[f]:
                    break
                best = f
            res[w][d] = {"survives_N": best, "falls_of_6": fell}
        print(f"{w}: survives " + ", ".join(f"{d} {r['survives_N']} N" for d, r in res[w].items()))
    return res


def part_ablation(pool, a, out: Path) -> dict:
    jobs = [dict(walker="new", params=str(a.params), name=n, change=c, seed=5000 + s, noise=0.05 if s % 2 else 0.0)
            for n, c in ABLATIONS.items() for s in range(4)]
    rs = pool.map(_run, jobs, chunksize=1)
    res, lines = {}, ["| Switched off | Falls (of 4) | Mean time up (s) | Speed (m/s) | Step width (cm) | Ankle push-off (deg) | Knee yield peak (deg) | Peak load (BW) |",
                      "|---|---|---|---|---|---|---|---|"]
    for n in ABLATIONS:
        mine = [r for r in rs if r["job"]["name"] == n]
        m = mean_metrics(mine)
        res[n] = {"falls": sum(r["fell"] for r in mine), "time_s": float(np.mean([r["time_s"] for r in mine])), **m}
        g = lambda k: f"{m[k]:.2f}" if np.isfinite(m.get(k, np.nan)) else "n/a"
        lines.append(f"| {n} | {res[n]['falls']} | {res[n]['time_s']:.1f} | {g('speed_ms')} | {g('step_width_cm')} "
                     f"| {g('ankle_pf_peak_deg')} | {g('knee_lr_peak_deg')} | {g('grf_peak_bw')} |")
    (out / "ablation.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return res


def part_disturb(pool, a, out: Path) -> dict:
    rng, sizes = np.random.default_rng(8), (100, 150, 200, 250)
    jobs = []
    for i in range(96):
        angle, f = 2 * np.pi * (i + rng.random()) / 96, sizes[i % 4]
        jobs.append(dict(walker="new", test=f"push {f} N", seed=8000 + i, seconds=9.0,
                         push=(4 + rng.uniform(0, 1.2), f * np.cos(angle), f * np.sin(angle))))
    for i in range(48):
        for w in ("new", "old"):
            jobs.append(dict(walker=w, test="rhythm kick", seed=8200 + i, seconds=12.0,
                             kick_at=4 + rng.uniform(0, 1.2)))
    rs = pool.map(_run, [dict(j, params=str(a.params)) for j in jobs], chunksize=2)
    res = {}
    for r in rs:
        c = res.setdefault(r["job"]["walker"], {}).setdefault(r["job"]["test"], {"falls": 0, "walks": 0})
        c["falls"] += int(r["fell"])
        c["walks"] += 1
    for w, tests in res.items():
        print(f"{w}: falls " + ", ".join(f"{t} {c['falls']}/{c['walks']}" for t, c in tests.items()))
    return res


def part_bodies(pool, a, out: Path) -> dict:
    """Same controller, other patients: only the body's height, leg length and mass change."""
    from exogait.sim.env import ExoGaitEnv
    jobs = [dict(walker="new", params=str(a.params), seed=6000 + s, subject=s) for s in range(1, 51)]
    rs, rows = pool.map(_run, jobs, chunksize=1), []
    for r in rs:
        env = ExoGaitEnv(subject=r["job"]["subject"], controller="cpg", rhythm="human", dims=3)
        rows.append({"subject": r["job"]["subject"], "mass_kg": env.mass, "hip_height_m": env.h0,
                     "fell": r["fell"], "time_s": r["time_s"], "speed_ms": r["distance_m"] / r["time_s"],
                     "bands_met": sum(b.check(r["metrics"].get(k, np.nan)) == "ok" for k, b in all_bands().items())})
    df = pd.DataFrame(rows).round(3)
    df.to_csv(out / "bodies.csv", index=False)
    fell = df[df.fell]
    print(f"falls: {len(fell)} of {len(df)} bodies ({df.mass_kg.min():.0f}-{df.mass_kg.max():.0f} kg)")
    if len(fell):
        print(fell.to_string(index=False))
    return {"falls": len(fell), "bodies": len(df), "bands_met_median": float(df[~df.fell].bands_met.median())}


def main(argv=None):
    ap = argparse.ArgumentParser()
    parts = {"bands": part_bands, "robustness": part_robustness, "push": part_push, "ablation": part_ablation,
             "disturb": part_disturb, "bodies": part_bodies}
    ap.add_argument("--params", type=Path, default=NEW)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--only", nargs="*", choices=list(parts))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", type=Path, default=Path("logs/phase2/human"))
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    f = a.out / "results.json"
    results = json.loads(f.read_text()) if f.exists() else {}
    with mp.Pool(a.workers) as pool:
        for name in a.only or parts:
            print(f"\n--- {name} ---", flush=True)
            results[name] = parts[name](pool, a, a.out)
            f.write_text(json.dumps(results, indent=1))
    print(f"\nsaved {a.out}")
    return results


if __name__ == "__main__":
    main()
