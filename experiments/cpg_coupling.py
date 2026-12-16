"""Phase 2 extension: left/right coupling of the CPG. Which coupling, and how strong?

    python experiments/cpg_coupling.py                    # everything, raw output in logs/phase2/coupling
    python experiments/cpg_coupling.py --only network     # just the oscillator analysis (1-2 min)

Three controllers are compared (same body, same pattern formation, reflexes and PID):

  baseline      the Phase 2 walker as delivered: same-type inhibition w_lr = 0.5 and a phase
                reset that puts BOTH legs' oscillators back on the cycle at every touchdown.
                (That reset re-imposes anti-phase every step, so in this design w_lr has no
                effect on the gait between 0 and 0.7.)
  matsuoka      same oscillator, but each leg resets only its own oscillator, so the coupling
                has to keep the legs in anti-phase; w_lr is tuned (optimal w_lr).
  commissural   biologically based coupling (Danner et al. 2016/2017, Rybak et al. 2024):
                V0D and V0V crossed inhibition of the other leg's flexor (alternation), V3
                crossed excitation (synchronisation), V3E (extensor + hip feedback holds the
                other leg's flexor off), plus hip-extension and load feedback for the
                stance-to-swing switch. Weights tuned with the same search budget as matsuoka.

Parts (--only picks some):
  network   the coupled oscillators on their own, no body:
            - Matsuoka w_lr sweep: relock time after a quarter-cycle kick, time to reach
              anti-phase from an in-phase start, phase error under neural noise, and where
              the oscillation dies;
            - commissural "knockouts" (like Danner's genetic ablations): each pathway removed
              in turn -> left/right correlation and relock time.  -> coupling_network.png
  sweep     walking with the Matsuoka coupling (per-leg reset) for each w_lr in --wlr:
            falls, speed, CoT, stride CV, step asymmetry, relock time after a kick.
  compare   baseline vs matsuoka vs commissural (+ commissural ablations, not retuned):
            --seeds walks of --seconds, the same with neural noise on the CPG drive, the
            same with a rhythm kick at t = 10 s, and a push test.  -> coupling_comparison.png, coupling_results.csv
  asym      commissural walker with a weaker paretic side: crossed input onto the paretic
            leg (gain_p) and its sensory feedback (fb_p) scaled down. -> coupling_asymmetry.png

Objective for "optimal" (used for the w_lr sweep and printed for every controller):
  1. no falls (plain, noisy and kick walks) is required;
  2. among those, the lowest  J = relock_cycles / 2  +  CoT  +  stride_CV% / 5,
     i.e. fast re-synchronisation, low energy and a regular rhythm, each roughly 0-2.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from exogait.control.cpg import (CommissuralNetwork, CommissuralWeights, CPGWalkParams,  # noqa: E402
                                 MatsuokaNetwork, MatsuokaParams)

COLOURS = {"baseline": "#7f7f7f", "matsuoka": "#2c6fbb", "commissural": "#c0392b"}
RELOCK_TOL = 0.05     # |phase error| below this (cycles) counts as locked


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def desync_now(net) -> float:
    """Phase error between the legs (cycles, 0 = anti-phase) read from each leg's own state,
    without touching the network's bookkeeping."""
    n = len(net.cycle)
    i0, i1 = net.leg_index(0), net.leg_index(1)
    return float(((i1 - i0 + n / 2) % n - n / 2) / n)


def relock_cycles(t: np.ndarray, err: np.ndarray, t0: float, period: float) -> float:
    """Cycles after t0 until the legs are back in anti-phase: the first moment from which the
    mean |phase error| over the next cycle is below RELOCK_TOL (inf if that never happens).
    Averaging over a cycle keeps noise-driven wobble from counting as lost lock."""
    after = t >= t0
    t, e = t[after], np.abs(err[after])
    if len(t) < 3:
        return float("nan")
    w = max(1, int(round(period / (t[1] - t[0]))))
    if len(e) <= w:
        return float("inf")
    mean_next = np.convolve(e, np.ones(w) / w, mode="valid")     # mean over [k, k + w)
    ok = np.where(mean_next < RELOCK_TOL)[0]
    return float((t[ok[0]] - t0) / period) if len(ok) else float("inf")


def network_relock(net, kick=0.25, cycles=30, start=None, noise=0.0, seed=0):
    """Free-running network (no body). Returns (relock cycles, rms phase error, trace)."""
    rng = np.random.default_rng(seed)
    n = len(net.cycle)
    net.reset_to_index(0)
    if start == "inphase":
        net.u[1], net.v[1], net.x[1] = net.u[0] + 0.01, net.v[0].copy(), net.x[0].copy()
    elif kick:
        net.reset_leg_to_index(1, int(kick * n))
    steps = int(cycles * net.period / 0.02)
    err = np.empty(steps)
    net_out = np.empty((steps, 2))
    for k in range(steps):
        s = 0.0
        if noise > 0:
            s = np.repeat(rng.normal(0, noise, 2)[:, None], 2, axis=1)
        net.step(0.02, s)
        err[k] = desync_now(net)
        net_out[k] = net.net
    t = np.arange(1, steps + 1) * 0.02
    network_relock.last_corr = float(np.corrcoef(net_out[2 * steps // 3:].T)[0, 1])
    return relock_cycles(t, err, 0.0, net.period), float(np.sqrt(np.mean(err ** 2))), (t / net.period, err)


def make_env(params: CPGWalkParams, subject: int, seconds: float):
    from exogait.sim.config import SimConfig
    from exogait.sim.env import ExoGaitEnv
    return ExoGaitEnv(subject=subject, controller="cpg", rhythm="matsuoka",
                      rhythm_kwargs={"params": params}, init_noise=0.02,
                      config=SimConfig(episode_seconds=seconds))


def episode(job: dict) -> dict:
    """One walk. job: params (dict), seed, seconds, subject, kick_at, push_at, push_force."""
    p = CPGWalkParams(**job["params"])
    try:
        env = make_env(p, job["subject"], job["seconds"])
    except RuntimeError:
        return {**{k: v for k, v in job.items() if k != "params"}, "fell": True, "time_s": 0.0,
                "oscillates": False}
    env.reset(seed=job["seed"])
    net = env.rhythm.net
    x0, work = float(env.data.qpos[0]), 0.0
    kick_at, push_at = job.get("kick_at"), job.get("push_at")
    ts, err, nets, onsets, steps = [], [], [], [], {"P": [], "N": []}
    was_sw = [True, False]
    while True:
        if kick_at is not None and env.data.time >= kick_at:
            env.rhythm.kick(1, 0.25)
            kick_at = None
        if push_at is not None and env.data.time >= push_at:
            env.push(job["push_force"], 0.1)
            push_at = None
        _, _, term, trunc, info = env.step(np.zeros(6))
        work += info["work_human_J"]
        t = info["t"]
        ts.append(t)
        err.append(desync_now(net))
        nets.append(net.net.copy())
        sw = [bool(x) for x in info["swing"]]
        if sw[0] and not was_sw[0]:
            onsets.append(t)
        for i, (leg, other) in enumerate((("P", "N"), ("N", "P"))):
            if was_sw[i] and not sw[i] and t > 2.0:      # end of this leg's swing = its step
                steps[leg].append(info[f"heel_x_{leg}"] - info[f"heel_x_{other}"])
        was_sw = sw
        if term or trunc:
            break
    ts, err, nets = np.array(ts), np.array(err), np.array(nets)
    dist = float(info["x"] - x0)
    strides = np.diff(onsets)[1:] if len(onsets) > 2 else np.array([])
    sp, sn = np.mean(steps["P"]) if steps["P"] else np.nan, np.mean(steps["N"]) if steps["N"] else np.nan
    late = ts > 2.0
    res = {k: v for k, v in job.items() if k != "params"}
    res.update(
        oscillates=True, fell=bool(term), time_s=float(t), distance_m=dist,
        speed_mps=dist / t if t > 0 else 0.0,
        cot=work / (env.mass * 9.81 * dist) if dist > 0.5 else float("nan"),
        stride_s=float(np.mean(strides)) if len(strides) else float("nan"),
        stride_cv_pct=float(np.std(strides) / np.mean(strides) * 100) if len(strides) > 1 else float("nan"),
        step_asym_pct=float(abs(sp - sn) / ((sp + sn) / 2) * 100) if np.isfinite(sp + sn) and sp + sn > 0 else float("nan"),
        lr_corr=float(np.corrcoef(nets[late].T)[0, 1]) if late.sum() > 10 else float("nan"),
        phase_err_rms=float(np.sqrt(np.mean(err[late] ** 2))) if late.any() else float("nan"),
        relock_cycles=(relock_cycles(ts, err, job["kick_at"], net.period)
                       if job.get("kick_at") is not None and not term else float("nan")),
        period_s=float(net.period))
    return res


def run_jobs(jobs: list[dict], workers: int) -> pd.DataFrame:
    if workers <= 1:
        return pd.DataFrame([episode(j) for j in jobs])
    with mp.Pool(workers) as pool:
        return pd.DataFrame(pool.map(episode, jobs, chunksize=1))


def summarise(df: pd.DataFrame) -> dict:
    walk, kick, noisy = df[df.test == "walk"], df[df.test == "kick"], df[df.test == "noisy"]
    out = {"walk_falls": int(walk.fell.sum()), "walk_n": int(len(walk)),
           "noisy_falls": int(noisy.fell.sum()), "noisy_n": int(len(noisy)),
           "kick_falls": int(kick.fell.sum()), "kick_n": int(len(kick)),
           "noisy_phase_err": float(noisy.phase_err_rms.mean()) if len(noisy) else float("nan"),
           "speed_mps": float(walk.speed_mps.mean()), "cot": float(walk.cot.mean()),
           "stride_s": float(walk.stride_s.mean()), "stride_cv_pct": float(walk.stride_cv_pct.mean()),
           "step_asym_pct": float(walk.step_asym_pct.mean()), "lr_corr": float(walk.lr_corr.mean()),
           "phase_err_rms": float(walk.phase_err_rms.mean()),
           "relock_cycles": float(kick.relock_cycles.replace(np.inf, np.nan).mean())
           if (kick.relock_cycles < np.inf).any() else float("inf")}
    if "push_fwd_N" in df:
        out["push_fwd_N"] = float(df.push_fwd_N.dropna().iloc[0]) if df.push_fwd_N.notna().any() else float("nan")
        out["push_back_N"] = float(df.push_back_N.dropna().iloc[0]) if df.push_back_N.notna().any() else float("nan")
    ok = out["walk_falls"] == 0 and out["kick_falls"] == 0 and out["noisy_falls"] == 0
    relock = out["relock_cycles"] if np.isfinite(out["relock_cycles"]) else 10.0
    cv = out["stride_cv_pct"] if np.isfinite(out["stride_cv_pct"]) else 10.0
    cot = out["cot"] if np.isfinite(out["cot"]) else 3.0
    out["feasible"] = bool(ok)
    out["J_raw"] = float(relock / 2 + cot + cv / 5)
    out["J"] = out["J_raw"] if ok else float("inf")
    return out


def walk_jobs(name, params: CPGWalkParams, a, kick=True, noisy=True) -> list[dict]:
    """walk: plain walks; noisy: the same with neural noise on the CPG drive (--noise);
    kick: plain walks with a quarter-cycle rhythm kick at t = 10 s. Seeds differ per test."""
    clean, noise = asdict(params.replace(drive_noise=0.0)), asdict(params.replace(drive_noise=a.noise))
    jobs = [dict(name=name, test="walk", params=clean, seed=s, seconds=a.seconds, subject=a.subject)
            for s in range(a.seeds)]
    if noisy and a.noise > 0:
        jobs += [dict(name=name, test="noisy", params=noise, seed=200 + s, seconds=a.seconds,
                      subject=a.subject) for s in range(a.seeds)]
    if kick:
        jobs += [dict(name=name, test="kick", params=clean, seed=100 + s, seconds=a.seconds,
                      subject=a.subject, kick_at=10.0) for s in range(a.seeds)]
    return jobs


def push_ladder(job: dict) -> dict:
    """Largest push (N, 0.1 s on the torso at t = 5 s) survived by 2 seeds, going up in 50 N steps."""
    best = 0.0
    for f in range(50, 451, 50):
        ok = all(not episode(dict(job, seed=s, seconds=10.0, push_at=5.0,
                                  push_force=job["sign"] * f))["fell"] for s in (0, 1))
        if not ok:
            break
        best = float(f)
    return {"name": job["name"], "dir": job["dir"], "max_N": best}


# ---------------------------------------------------------------------------
# parts
# ---------------------------------------------------------------------------
def part_network(params: dict[str, CPGWalkParams], out: Path, wlr_grid) -> dict:
    base = params["baseline"]
    mp_ = MatsuokaParams(base.tau1, base.tau2, base.w_fe, base.beta, base.s)
    rows = []
    for w in wlr_grid:
        try:
            net = MatsuokaNetwork(mp_, w_lr=w, period=base.period)
        except RuntimeError:
            rows.append({"w_lr": w, "oscillates": False})
            continue
        r_kick, _, _ = network_relock(net)
        r_in, _, _ = network_relock(net, start="inphase")
        _, rms, _ = network_relock(net, kick=0, noise=0.05)
        rows.append({"w_lr": w, "oscillates": True, "free_period_s": net.free_period,
                     "relock_kick_cycles": r_kick, "relock_inphase_cycles": r_in, "noise_phase_err": rms})
        print(f"w_lr {w:.2f}: relock after kick {r_kick:.2f} cycles, from in-phase {r_in:.2f}, "
              f"phase error with noise {rms:.3f} cycles", flush=True)
    sweep = pd.DataFrame(rows)
    sweep.to_csv(out / "network_wlr_sweep.csv", index=False)

    c = params["commissural"]
    cw = CommissuralWeights(**{k: getattr(c, k) for k in CommissuralWeights.__dataclass_fields__})
    knock = {"all pathways": {}, "V0D off": {"v0d": 0}, "V0V off": {"v0v": 0},
             "V0D + V0V off": {"v0d": 0, "v0v": 0}, "V3 off": {"v3": 0}, "V3E off": {"v3e": 0},
             "V3 only (0.3)": {"v0d": 0, "v0v": 0, "v3e": 0, "v3": 0.3}}
    krows, traces = [], {}
    for label, kw in knock.items():
        w = CommissuralWeights(**{**asdict(cw), **kw})
        try:
            net = CommissuralNetwork(mp_, w, period=c.period)
        except RuntimeError:
            krows.append({"pathways": label, "oscillates": False})
            continue
        r_kick, _, tr = network_relock(net, cycles=15)
        network_relock(net, start="inphase", cycles=30)      # where does it settle from in-phase?
        krows.append({"pathways": label, "oscillates": True, "lr_corr": network_relock.last_corr,
                      "relock_kick_cycles": r_kick, "swing_fraction": net.swing_len[0] / len(net.cycle)})
        traces[label] = tr
        print(f"commissural, {label}: L/R correlation after an in-phase start {krows[-1]['lr_corr']:+.2f}, "
              f"relock after kick {r_kick:.2f} cycles", flush=True)
    kd = pd.DataFrame(krows)
    kd.to_csv(out / "network_commissural_knockouts.csv", index=False)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    ok = sweep[sweep.oscillates]
    for col, lab, st in (("relock_kick_cycles", "relock after a 1/4-cycle kick", "o-"),
                         ("relock_inphase_cycles", "reach anti-phase from in-phase", "s--")):
        y = ok[col].replace(np.inf, np.nan)
        ax[0].plot(ok.w_lr, y, st, label=lab)
    dead = sweep[~sweep.oscillates]
    if len(dead):
        ax[0].axvspan(dead.w_lr.min() - 0.025, sweep.w_lr.max() + 0.025, color="k", alpha=0.12,
                      label="no oscillation")
    ax[0].axvline(0.5, color="grey", ls=":", lw=1)
    ax[0].set_yscale("log")
    ax[0].set_xlabel("left/right coupling w_lr")
    ax[0].set_ylabel("cycles (log)")
    ax[0].set_title("Matsuoka coupling alone (no body)")
    ax[0].legend(fontsize=8)
    ax2 = ax[0].twinx()
    ax2.plot(ok.w_lr, ok.noise_phase_err, "^:", color="#8e44ad", ms=4)
    ax2.set_ylabel("phase error with neural noise (cycles)", color="#8e44ad", fontsize=8)
    okk = kd[kd.oscillates]
    cols = ["#c0392b" if v < 0 else "#2c6fbb" for v in okk.lr_corr]
    ax[1].barh(okk.pathways, okk.lr_corr, color=cols)
    ax[1].axvline(0, color="k", lw=0.8)
    ax[1].set_xlim(-1.05, 1.05)
    ax[1].set_xlabel("left/right correlation  (-1 alternate, +1 in step)")
    ax[1].set_title("Commissural network: knockouts, settled state\nfrom an in-phase start (30 cycles)")
    ax[1].invert_yaxis()
    for label in ("all pathways", "V0D + V0V off", "V3 off"):
        if label in traces:
            t, e = traces[label]
            ax[2].plot(t, e, label=label)
    ax[2].axhspan(-RELOCK_TOL, RELOCK_TOL, color="g", alpha=0.1)
    ax[2].set_xlabel("cycles after a 1/4-cycle kick")
    ax[2].set_ylabel("phase error (cycles, 0 = anti-phase)")
    ax[2].set_title("Commissural network: re-locking")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "coupling_network.png", dpi=130)
    plt.close(fig)
    print(f"saved {out / 'coupling_network.png'}")
    return {"wlr_sweep": rows, "knockouts": krows}


def part_sweep(params, out: Path, a) -> dict:
    base = params["matsuoka"]
    jobs = []
    for w in a.wlr:
        jobs += walk_jobs(f"w_lr={w:.2f}", base.replace(w_lr=float(w)), a)
    for j in jobs:
        j["w_lr"] = float(j["params"]["w_lr"])
    t0 = time.time()
    df = run_jobs(jobs, a.workers)
    df.to_csv(out / "wlr_sweep_episodes.csv", index=False)
    rows = []
    for w, g in df.groupby("w_lr"):
        s = summarise(g)
        rows.append({"w_lr": w, **s})
        print(f"w_lr {w:.2f}: falls {s['walk_falls']}/{s['walk_n']} walk, {s['noisy_falls']}/{s['noisy_n']} noisy, "
              f"{s['kick_falls']}/{s['kick_n']} kick, "
              f"relock {s['relock_cycles']:.2f} cyc, {s['speed_mps']:.2f} m/s, CoT {s['cot']:.2f}, "
              f"stride CV {s['stride_cv_pct']:.1f}%, J {s['J']:.2f}", flush=True)
    sw = pd.DataFrame(rows)
    sw.to_csv(out / "wlr_sweep.csv", index=False)
    feas = sw[sw.feasible]
    best = float(feas.loc[feas.J.idxmin(), "w_lr"]) if len(feas) else float("nan")
    print(f"optimal w_lr (walking, per-leg reset): {best}   [{time.time() - t0:.0f} s]")

    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    tot = sw.walk_falls + sw.noisy_falls + sw.kick_falls
    ax[0].bar(sw.w_lr, tot, width=0.07, color="#c0392b")
    ax[0].set_ylabel(f"falls (of {int(sw.walk_n.iloc[0] + sw.noisy_n.iloc[0] + sw.kick_n.iloc[0])} walks)")
    ax[1].plot(sw.w_lr, sw.relock_cycles.replace(np.inf, np.nan), "o-k")
    ax[1].set_ylabel("relock after kick (cycles)")
    ax[2].plot(sw.w_lr, sw.J_raw, "-", color="#2c6fbb", lw=1)
    ax[2].plot(sw.w_lr[sw.feasible], sw.J_raw[sw.feasible], "o", color="#2c6fbb", label="no falls")
    ax[2].plot(sw.w_lr[~sw.feasible], sw.J_raw[~sw.feasible], "o", mfc="none", color="#2c6fbb",
               label="fell at least once")
    ax[2].set_ylabel("objective J (lower is better)")
    ax[2].legend(fontsize=8)
    for x in ax:
        x.set_xlabel("w_lr")
        if np.isfinite(best):
            x.axvline(best, color="g", ls="--", lw=1)
    fig.suptitle("Walking with Matsuoka coupling (each leg resets only its own oscillator)")
    fig.tight_layout()
    fig.savefig(out / "wlr_sweep.png", dpi=130)
    plt.close(fig)
    return {"rows": rows, "optimal_w_lr": best}


def ablations(c: CPGWalkParams) -> dict[str, CPGWalkParams]:
    return {"commissural: V0 off": c.replace(v0d=0.0, v0v=0.0),
            "commissural: V3 + V3E off": c.replace(v3=0.0, v3e=0.0),
            "commissural: no feedback": c.replace(g_hip=0.0, g_load=0.0)}


def part_compare(params, out: Path, a) -> dict:
    ctrl = {"baseline": params["baseline"], "matsuoka": params["matsuoka"],
            "commissural": params["commissural"], **ablations(params["commissural"])}
    t0 = time.time()
    jobs = [j for n, p in ctrl.items() for j in walk_jobs(n, p, a)]
    df = run_jobs(jobs, a.workers)
    pushes = []
    if a.push:
        pj = [dict(name=n, params=asdict(p), subject=a.subject, dir=d, sign=s, test="push")
              for n, p in ctrl.items() if ":" not in n for d, s in (("fwd", 1), ("back", -1))]
        if a.workers > 1:
            with mp.Pool(a.workers) as pool:
                pushes = pool.map(push_ladder, pj, chunksize=1)
        else:
            pushes = [push_ladder(j) for j in pj]
    df.to_csv(out / "coupling_episodes.csv", index=False)
    rows = []
    for n in ctrl:
        s = summarise(df[df.name == n])
        for pr in pushes:
            if pr["name"] == n:
                s[f"push_{pr['dir']}_N"] = pr["max_N"]
        rows.append({"controller": n, **s})
    res = pd.DataFrame(rows)
    res.to_csv(out / "coupling_results.csv", index=False)
    show = ["controller", "walk_falls", "noisy_falls", "kick_falls", "relock_cycles", "speed_mps", "cot", "stride_cv_pct",
            "step_asym_pct", "lr_corr", "push_fwd_N", "push_back_N", "J"]
    print(res[[c for c in show if c in res]].to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"[{time.time() - t0:.0f} s]")

    main = res[res.controller.isin(["baseline", "matsuoka", "commissural"])]
    names = list(main.controller)
    col = [COLOURS[n] for n in names]
    metrics = [("walk_falls", "falls, plain walks"), ("noisy_falls", "falls with neural noise"),
               ("kick_falls", "falls after a rhythm kick"),
               ("relock_cycles", "relock after kick (cycles)"), ("cot", "cost of transport"),
               ("stride_cv_pct", "stride time CV (%)"), ("step_asym_pct", "step length asymmetry (%)")]
    if "push_fwd_N" in main:
        metrics += [("push_fwd_N", "largest forward push (N)"), ("push_back_N", "largest backward push (N)")]
    nc = 4
    nr = int(np.ceil((len(metrics) + 1) / nc))
    fig, ax = plt.subplots(nr, nc, figsize=(15, 3.4 * nr))
    ax = ax.ravel()
    for k, (m, lab) in enumerate(metrics):
        v = main[m].replace(np.inf, np.nan).to_numpy(float)
        ax[k].bar(names, v, color=col)
        ax[k].set_title(lab, fontsize=10)
        if "falls" in m:
            ax[k].set_ylim(0, max(1, a.seeds) + 0.5)
        ax[k].tick_params(axis="x", labelsize=8)
        for i, x in enumerate(v):
            ax[k].text(i, 0 if not np.isfinite(x) else x, "inf" if not np.isfinite(x) else f"{x:.2f}".rstrip("0").rstrip("."),
                       ha="center", va="bottom", fontsize=8)
    ab = res[res.controller.str.startswith("commissural")]
    k = len(metrics)
    ax[k].barh(ab.controller.str.replace("commissural: ", "").str.replace("commissural", "all pathways"),
               ab.walk_falls + ab.noisy_falls + ab.kick_falls, color="#c0392b")
    ax[k].set_title(f"commissural ablations: falls (of {a.seeds * 3})", fontsize=10)
    ax[k].invert_yaxis()
    for x in ax[k + 1:]:
        x.axis("off")
    fig.suptitle(f"Left/right coupling compared, subject {a.subject}: per controller {a.seeds} walks of "
                 f"{a.seconds:g} s, {a.seeds} with neural noise (sd {a.noise:g}), {a.seeds} with a "
                 f"1/4-cycle rhythm kick at 10 s")
    fig.tight_layout()
    fig.savefig(out / "coupling_comparison.png", dpi=130)
    plt.close(fig)
    print(f"saved {out / 'coupling_comparison.png'}")
    return {"rows": rows}


def part_asym(params, out: Path, a) -> dict:
    c = params["commissural"]
    cases = {f"gain_p={g:.2f}, fb_p={g:.2f}": c.replace(gain_p=g, fb_p=g) for g in (1.0, 0.75, 0.5, 0.25)}
    jobs = [j for n, p in cases.items() for j in walk_jobs(n, p, a, kick=False, noisy=False)]
    df = run_jobs(jobs, a.workers)
    rows = []
    for n in cases:
        s = summarise(df[df.name == n])
        rows.append({"case": n, **s})
        print(f"{n}: falls {s['walk_falls']}/{s['walk_n']}, step asymmetry {s['step_asym_pct']:.1f}%, "
              f"{s['speed_mps']:.2f} m/s, L/R correlation {s['lr_corr']:.2f}", flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(out / "coupling_asymmetry.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    g = [1.0, 0.75, 0.5, 0.25]
    ax[0].plot(g, r.step_asym_pct, "o-k")
    ax[0].set_ylabel("step length asymmetry (%)")
    ax[1].plot(g, r.walk_falls, "o-", color="#c0392b")
    ax[1].set_ylabel(f"falls (of {a.seeds})")
    for x in ax:
        x.set_xlabel("paretic-side gain (crossed input and feedback)")
        x.invert_xaxis()
    fig.suptitle("Commissural CPG with a weaker paretic side (not retuned)")
    fig.tight_layout()
    fig.savefig(out / "coupling_asymmetry.png", dpi=130)
    plt.close(fig)
    return {"rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", type=Path, default=Path("results/phase2/cpg_params.json"))
    ap.add_argument("--matsuoka", type=Path, default=Path("results/phase2/cpg_params_matsuoka_leg.json"))
    ap.add_argument("--commissural", type=Path, default=Path("results/phase2/cpg_params_commissural.json"))
    ap.add_argument("--subject", type=int, default=2)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--noise", type=float, default=0.05, help="neural noise on the CPG drive")
    ap.add_argument("--wlr", type=float, nargs="*", default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--only", nargs="*", choices=["network", "sweep", "compare", "asym"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", type=Path, default=Path("logs/phase2/coupling"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    params = {}
    for n in ("baseline", "matsuoka", "commissural"):
        path = getattr(a, n)
        p = CPGWalkParams.load(path) if path.exists() else None
        if p is None:
            raise SystemExit(f"missing {path}")
        params[n] = p.replace(drive_noise=0.0)
    print("controllers: " + ", ".join(f"{n} = {getattr(a, n)}" for n in params))
    print(f"commissural weights: V0D {params['commissural'].v0d:.2f}, V0V {params['commissural'].v0v:.2f}, "
          f"V3 {params['commissural'].v3:.2f}, V3E {params['commissural'].v3e:.2f}, "
          f"hip feedback {params['commissural'].g_hip:.2f} (from {params['commissural'].hip_thr:.2f} rad), "
          f"load feedback {params['commissural'].g_load:.2f}")
    print(f"matsuoka w_lr {params['matsuoka'].w_lr:.2f}; {a.workers} worker processes", flush=True)
    parts = a.only or ["network", "sweep", "compare", "asym"]
    f = a.out / "coupling_results.json"
    results = json.loads(f.read_text()) if f.exists() else {}
    for part in parts:
        print(f"\n--- {part} ---", flush=True)
        if part == "network":
            results["network"] = part_network(params, a.out, np.round(np.arange(0, 1.01, 0.05), 2))
        elif part == "sweep":
            results["sweep"] = part_sweep(params, a.out, a)
        elif part == "compare":
            results["compare"] = part_compare(params, a.out, a)
        elif part == "asym":
            results["asym"] = part_asym(params, a.out, a)
    f.write_text(json.dumps(results, indent=1, default=float))
    print(f"\nsaved {f}")


if __name__ == "__main__":
    main()
