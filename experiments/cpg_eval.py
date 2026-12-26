"""Phase 2 tests of the CPG-only controller: oscillator, walking, stability, speed and energy.

    python experiments/cpg_eval.py                       # everything, raw output in logs/phase2
    python experiments/cpg_eval.py --only oscillator walk
    python experiments/cpg_eval.py --params results/phase2/cpg_params.json --seeds 10

Parts (--only picks some):
  oscillator  the dissertation's Matsuoka pair on its own (period, waveform), the coupled
              two-leg network (anti-phase from any start), and the calibrated period.
              -> oscillator.png
  walk        --seeds episodes of --seconds on flat ground from random starts, logged to
              walk/episode_XXXX.csv + summary.csv, plotted, plus the CPG timing plot.
  stability   survival over seeds, torso pitch RMS, hip height range, stride-time
              variability, and a push test: pushes of growing size (forward and backward,
              0.1 s on the torso at t = 5 s; also to each side in 3D); the largest one it survives is reported.
  speed       speed / energy sweep: the stride period is varied around the tuned value
              and each gait is walked for --seconds. -> speed_energy.png
The parameter file decides the walker: cpg3d_params.json is the human-like walker on the 3D body,
cpg_params.json the original Phase 2 walker on the 2D body.
Energy = cost of transport: positive mechanical joint work / (body weight x distance).
All numbers also go to phase2_results.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from exogait.control.cpg import (CPGWalkParams, MatsuokaOscillator, MatsuokaParams,  # noqa: E402
                                 make_network, measure_period, swing_targets)
from exogait.control.cpg3d import HumanCPGParams, load_walk_params  # noqa: E402

COL = {"P": "#c0392b", "N": "#2c6fbb"}


def load_params(path: Path | None) -> CPGWalkParams:
    """The walker's parameters. None = built-in defaults; a missing file is an error, not a silent default."""
    return load_walk_params(path) if path else CPGWalkParams()


def make_env(params, subject=2, seconds=20.0, noise=0.02, **kw):
    from exogait.sim.config import SimConfig
    from exogait.sim.env import ExoGaitEnv
    if isinstance(params, HumanCPGParams):         # the human-like walker on the 3D body
        kw = {"dims": 3, **kw}
    return ExoGaitEnv(subject=subject, controller="cpg",
                      rhythm="human" if isinstance(params, HumanCPGParams) else "matsuoka",
                      rhythm_kwargs={"params": params}, init_noise=noise,
                      config=SimConfig(episode_seconds=seconds), **kw)


def walk_once(env, seed, push_at=None, push_force=0.0, push_dur=0.1, lateral=0.0):
    """One episode; returns (fell, time, distance, positive work)."""
    env.reset(seed=seed)
    work, x0 = 0.0, float(env.data.qpos[0])
    pushed = False
    while True:
        if push_at is not None and not pushed and env.data.time >= push_at:
            env.push(push_force, push_dur, lateral=lateral)
            pushed = True
        _, _, term, trunc, info = env.step(np.zeros(6))
        work += info["work_human_J"]
        if term or trunc:
            return bool(term), float(info["t"]), float(info["x"] - x0), work


# ---------------------------------------------------------------------------
def part_oscillator(params: CPGWalkParams, out: Path) -> dict:
    res = {}
    osc = MatsuokaOscillator(MatsuokaParams())       # dissertation constants, unscaled
    dt, T = 0.001, 12.0
    sig = np.array([osc.step(dt) for _ in range(int(T / dt))])
    res["dissertation_period_s"] = measure_period(sig[len(sig) // 2:], dt)
    res["dissertation_amplitude"] = float(sig[len(sig) // 2:].max())

    # Coupled network from three different starts: always ends in anti-phase.
    corr = []
    for u0 in ([[0.5, -0.5], [-0.5, 0.5]], [[0.5, -0.5], [0.45, -0.5]], [[0.1, 0.0], [0.2, 0.1]]):
        net = make_network(params)
        net.u, net.v = np.array(u0, float), np.zeros((2, 2))
        rec = []
        for _ in range(int(20 / dt)):
            net._euler(0.0)
            rec.append(net.net.copy())
        rec = np.array(rec[len(rec) // 2:])
        corr.append(float(np.corrcoef(rec.T)[0, 1]))
    res["left_right_correlation"] = corr       # -1 = perfect anti-phase
    net = make_network(params)
    res["target_period_s"] = params.period
    res["calibrated_period_s"] = net.period
    res["time_constant_scale"] = net.scale

    # Plot: dissertation pair, coupled network over two strides, and the joint mapping.
    cyc = net.cycle
    t = np.arange(2 * len(cyc)) * dt
    U = np.array([c[0] for c in cyc] * 2)
    V = np.array([c[1] for c in cyc] * 2)
    Y = np.maximum(U, 0)
    p = params
    fig, ax = plt.subplots(3, 1, figsize=(10, 9))
    tt = np.arange(len(sig)) * dt
    ax[0].plot(tt, sig, "k", lw=1.2)
    ax[0].set_title(f"Dissertation Matsuoka pair (tau1 = 0.18 s, tau2 = 0.72 s, w_fe = beta = 2.5): "
                    f"period {res['dissertation_period_s']:.2f} s")
    ax[0].set_xlabel("time (s)")
    ax[0].set_ylabel("y_flexor - y_extensor")
    for i, leg in enumerate("PN"):
        ax[1].plot(t, Y[:, i, 0] - Y[:, i, 1], color=COL[leg], lw=1.4, label=f"net output {leg}")
        ax[1].plot(t, (V[:, i, 0] - V[:, i, 1]) / net.dv_max, color=COL[leg], lw=1, ls="--",
                   label=f"adaptation diff {leg} (scaled)")
    ax[1].axhline(0, color="grey", lw=0.6)
    ax[1].set_title(f"Coupled two-leg network, calibrated to a {net.period:.2f} s stride "
                    f"(L/R correlation {np.mean(corr):.2f})")
    ax[1].legend(fontsize=7, ncol=2)
    n = len(cyc)
    for i, leg in enumerate("PN"):
        swing = (Y[:, i, 0] - Y[:, i, 1]) > 0
        prog = ((np.arange(2 * n) - net.swing_start[i]) % n) / net.swing_len[i]
        pat = np.array([swing_targets(p, x)[1:] for x in prog])
        ax[2].plot(t, np.degrees(np.where(swing, pat[:, 0], np.nan)), color=COL[leg], lw=1.6,
                   label=f"swing thigh target {leg}")
        ax[2].plot(t, np.degrees(np.where(swing, pat[:, 1], p.knee_st)), color=COL[leg], lw=1, ls=":",
                   label=f"knee target {leg}")
    ax[2].set_title("Pattern formation: CPG swing phase -> joint targets (before the foot-placement reflex)")
    ax[2].set_xlabel("time (s)")
    ax[2].set_ylabel("deg")
    ax[2].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "oscillator.png", dpi=110)
    plt.close(fig)
    print(f"dissertation oscillator period: {res['dissertation_period_s']:.2f} s "
          f"(the MATLAB comment assumed ~1.33 s)")
    print(f"coupled network L/R correlation from 3 starts: {', '.join(f'{c:.2f}' for c in corr)} "
          f"(-1 = anti-phase)")
    print(f"calibrated period {net.period:.3f} s for a target of {params.period:.3f} s "
          f"(time constants x {net.scale:.3f})")
    print(f"saved {out / 'oscillator.png'}")
    return res


def plot_cpg_timing(csv: Path, out: Path) -> None:
    df = pd.read_csv(csv)
    t = df.t - df.t.iloc[0]
    sel = t < min(6.0, t.iloc[-1])
    fig, ax = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    for leg in "PN":
        ax[0].plot(t[sel], df[f"cpg_net_{leg}"][sel], color=COL[leg], label=f"CPG output {leg}")
        ax[1].fill_between(t[sel], 0, df[f"swing_{leg}"][sel] * (1 if leg == "P" else -1),
                           color=COL[leg], alpha=0.35, step="post", label=f"CPG swing {leg}")
        ax[1].plot(t[sel], df[f"contact_{leg}"][sel] * (0.5 if leg == "P" else -0.5), color=COL[leg],
                   lw=1.5, drawstyle="steps-post", label=f"foot contact {leg}")
        ax[2].plot(t[sel], df[f"q_{leg}_hip_deg"][sel], color=COL[leg], label=f"hip {leg}")
        ax[2].plot(t[sel], df[f"q_{leg}_knee_deg"][sel], color=COL[leg], ls=":", label=f"knee {leg}")
    ax[0].set_title("Matsuoka CPG output per leg")
    ax[1].set_title("CPG swing phase (shaded) vs actual foot contact (lines)")
    ax[2].set_title("Joint angles (deg)")
    ax[2].set_xlabel("time (s)")
    for a in ax:
        a.legend(fontsize=7, ncol=2, loc="upper right")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def plot_stick_strip(params, subject, out: Path, t0=4.0, t1=6.3, every=0.15) -> None:
    """Stick-figure snapshots of the body every `every` s (no OpenGL needed)."""
    env = make_env(params, subject, seconds=t1 + 0.1)
    env.reset(seed=0)
    m, d = env.model, env.data
    tg = m.geom("torso").id
    frames = []
    next_t = t0
    while d.time < t1:
        _, _, term, _, _ = env.step(np.zeros(6))
        if term:
            break
        if d.time >= next_t:
            next_t += every
            c, ax = d.geom_xpos[tg], d.geom_xmat[tg].reshape(3, 3)[:, 2]
            fr = {"torso": [c - ax * m.geom_size[tg][1], c + ax * m.geom_size[tg][1]]}
            for leg in "PN":
                fr[leg] = [d.xpos[m.body(f"{leg}_thigh").id].copy(), d.xpos[m.body(f"{leg}_shank").id].copy(),
                           d.xpos[m.body(f"{leg}_foot").id].copy(), d.site_xpos[m.site(f"{leg}_heel").id].copy(),
                           d.site_xpos[m.site(f"{leg}_toe").id].copy(), d.xpos[m.body(f"{leg}_foot").id].copy()]
            frames.append(fr)
    fig, ax = plt.subplots(figsize=(14, 3.2))
    for k, fr in enumerate(frames):
        a = 0.25 + 0.75 * k / max(1, len(frames) - 1)
        t = np.array(fr["torso"])
        ax.plot(t[:, 0], t[:, 2], color="#555", lw=2.5, alpha=a)
        for leg in "PN":
            p = np.array(fr[leg])
            ax.plot(p[:, 0], p[:, 2], color=COL[leg], lw=1.6, alpha=a)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_title(f"CPG walking, snapshots every {every:g} s from t = {t0:g} to {t1:g} s "
                 f"(red = paretic side, blue = non-paretic)")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def gait_stats(csv: Path) -> dict:
    df = pd.read_csv(csv)
    # Strides from the CPG's paretic swing onsets (foot contact flickers at heel and toe).
    c = df.swing_P.to_numpy()
    strikes = df.t.to_numpy()[np.where((c[1:] == 1) & (c[:-1] == 0))[0] + 1]
    strides = np.diff(strikes)[1:] if len(strikes) > 2 else np.array([])
    return {"pitch_rms_deg": float(np.degrees(np.sqrt(np.mean(df.pitch ** 2)))),
            "hip_height_range_cm": float((df.torso_height.max() - df.torso_height.min()) * 100),
            "stride_time_s": float(np.mean(strides)) if len(strides) else float("nan"),
            "stride_time_cv_pct": float(np.std(strides) / np.mean(strides) * 100) if len(strides) > 1 else float("nan"),
            "cadence_steps_min": float(120 / np.mean(strides)) if len(strides) else float("nan")}


def part_walk(params, out: Path, subject, seeds, seconds) -> dict:
    from exogait.sim.episode_log import LoggingWrapper
    from plot_episode import plot_episode
    folder = out / "walk"
    folder.mkdir(parents=True, exist_ok=True)
    for f in folder.glob("*"):
        if f.is_file():
            f.unlink()
    env = LoggingWrapper(make_env(params, subject, seconds), folder, extra={"name": "cpg_walk"})
    for seed in range(seeds):
        env.reset(seed=seed)
        while True:
            _, _, term, trunc, _ = env.step(np.zeros(6))
            if term or trunc:
                break
        s = env.last_summary
        print(f"episode {seed}: fell={s['fell']}  {s['duration_s']:.1f} s  {s['distance_m']:.2f} m  "
              f"{s['speed_mps']:.2f} m/s  CoT {s['cot_total']:.2f}  step asym {s['step_asym_pct']:.1f}%")
    df = pd.read_csv(folder / "summary.csv")
    plot_episode(folder / "episode_0000.csv")
    plot_cpg_timing(folder / "episode_0000.csv", folder / "cpg_timing.png")
    plot_stick_strip(params, subject, folder / "stick_figures.png")
    stats = [gait_stats(f) for f in sorted(folder.glob("episode_*.csv"))]
    st = pd.DataFrame(stats).mean(numeric_only=True).to_dict()
    res = {"episodes": int(len(df)), "falls": int(df.fell.sum()),
           "survival_rate": float(1 - df.fell.mean()), "speed_mps": float(df.speed_mps.mean()),
           "speed_sd": float(df.speed_mps.std(ddof=0)), "distance_m": float(df.distance_m.mean()),
           "cot": float(df.cot_total.mean()), "step_asym_pct": float(df.step_asym_pct.mean()),
           "grf_asym_pct": float(df.grf_asym_pct.mean()), **st}
    print(f"walk: {res['episodes'] - res['falls']}/{res['episodes']} episodes without a fall, "
          f"{res['speed_mps']:.2f} m/s, CoT {res['cot']:.2f}, stride {res['stride_time_s']:.2f} s "
          f"(CV {res['stride_time_cv_pct']:.1f}%), torso pitch RMS {res['pitch_rms_deg']:.1f} deg")
    print(f"saved {folder}")
    return res


def part_stability(params, out: Path, subject, seconds) -> dict:
    res = {}
    dirs = {"forward": (1, 0), "backward": (-1, 0)}
    if isinstance(params, HumanCPGParams):
        dirs.update(left=(0, 1), right=(0, -1))
    for direction, (fx, fy) in dirs.items():
        best = 0.0
        for f in range(25, 401, 25):
            ok = all(not walk_once(make_env(params, subject, 10.0), seed, push_at=5.0,
                                   push_force=fx * f, lateral=fy * f)[0] for seed in (0, 1))
            if not ok:
                break
            best = float(f)
        res[f"max_push_{direction}_N"] = best
        res[f"max_push_{direction}_Ns"] = best * 0.1
        print(f"push test {direction}: survives up to {best:.0f} N for 0.1 s "
              f"({best * 0.1:.1f} N s impulse, {best / (make_env(params, subject).mass * 9.81) * 100:.0f}% "
              f"of body weight)")
    return res


def part_speed(params, out: Path, subject, seconds) -> dict:
    rows = []
    for k in (0.8, 0.9, 1.0, 1.1, 1.2):
        p = params.replace(period=params.period * k)
        fell, t, dist, work = walk_once(make_env(p, subject, seconds), 0)
        mass = make_env(p, subject).mass
        rows.append({"period_s": p.period, "fell": fell, "time_s": t, "speed_mps": dist / t,
                     "cot": work / (mass * 9.81 * dist) if dist > 0.5 else float("nan")})
        print(f"period {p.period:.2f} s: fell={fell}  {dist / t:.2f} m/s  CoT {rows[-1]['cot']:.2f}")
    df = pd.DataFrame(rows)
    df.to_csv(out / "speed_energy.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ok = ~df.fell
    ax[0].plot(df.period_s[ok], df.speed_mps[ok], "o-k")
    ax[0].plot(df.period_s[~ok], df.speed_mps[~ok], "xr", ms=9, label="fell")
    ax[0].set_xlabel("CPG stride period (s)")
    ax[0].set_ylabel("speed (m/s)")
    ax[1].plot(df.speed_mps[ok], df.cot[ok], "o-k")
    ax[1].set_xlabel("speed (m/s)")
    ax[1].set_ylabel("cost of transport (mechanical)")
    if (~ok).any():
        ax[0].legend()
    fig.suptitle("CPG stride period vs speed and energy")
    fig.tight_layout()
    fig.savefig(out / "speed_energy.png", dpi=110)
    plt.close(fig)
    print(f"saved {out / 'speed_energy.png'}")
    return {"speed_sweep": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", type=Path, default=Path("results/phase2/cpg_params.json"))
    ap.add_argument("--subject", type=int, default=2)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--only", nargs="*", choices=["oscillator", "walk", "stability", "speed"])
    ap.add_argument("--out", type=Path, default=Path("logs/phase2"))
    a = ap.parse_args()
    parts = a.only or ["oscillator", "walk", "stability", "speed"]
    a.out.mkdir(parents=True, exist_ok=True)
    params = load_params(a.params)
    print(f"parameters: {a.params}")
    results_file = a.out / "phase2_results.json"
    results = json.loads(results_file.read_text()) if results_file.exists() else {}
    for part in parts:
        print(f"\n--- {part} ---")
        if part == "oscillator":
            results["oscillator"] = part_oscillator(params, a.out)
        elif part == "walk":
            results["walk"] = part_walk(params, a.out, a.subject, a.seeds, a.seconds)
        elif part == "stability":
            results["stability"] = part_stability(params, a.out, a.subject, a.seconds)
        elif part == "speed":
            results["speed"] = part_speed(params, a.out, a.subject, a.seconds)
    results_file.write_text(json.dumps(results, indent=2))
    print(f"\nsaved {results_file}")


if __name__ == "__main__":
    main()
