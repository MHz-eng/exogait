"""Tunes the human-like CPG walker (control/cpg3d.py) with human gait as the objective.

    python experiments/cpg_tune_human.py --coupling matsuoka --out results/phase2/cpg3d_params.json
    python experiments/cpg_tune_human.py --start results/phase2/cpg3d_params.json --random 0 --generations 60

What is minimised (lower = better, 0 = a healthy walker that never falls):

    100 * (1 - survival)                      staying up comes first
    + sum over the human bands of  w * log(1 + distance outside the band / half its width)
                                              biomech/norms.py: 19 textbook bands, plus speed, ankle
                                              and sideways bands from the 118 able-bodied adults
    + 1.5 * mean |curve - human curve| / SD   thigh, knee and ankle over the whole stride, so the
                                              shape counts and not only the peaks
    + 0.5 * cost of transport, + rhythm and heading terms

The logarithm keeps one hopeless band from drowning the rest. Inside a band there is nothing to
gain, so the search is not pulled towards one "ideal" number.

Every candidate walks several times per evaluation: plainly, with neural noise on the CPG drive, and
(from --push-from on) with a push, each from a fresh random start. A last round with --robust adds
pushes from any side, a quarter-cycle kick to the rhythm, and a walk on another patient's body. All candidates of a generation
get the same starts; the next generation gets new ones, so a gait cannot win by suiting one start.

Method: CMA-ES (Hansen 2016), after a random search that only looks for something that walks. The
walk has no usable gradient (contacts, falls), the parameters interact strongly (changing one posture
angle by hand made the Phase 2 walker fall), and CMA-ES learns those interactions as a covariance
matrix. It is about 60 lines here, so nothing new has to be installed.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from exogait.biomech import TraceRecorder, all_bands, assess_trace, stride_curves
from exogait.control.cpg3d import HumanCPGParams

ROOT = Path(__file__).resolve().parents[1]
NORM_CURVES = ROOT / "data" / "norms" / "able_bodied_curves.json"

# Search ranges (rad, s, Nm at 70 kg, m).
RANGES = dict(
    period=(0.95, 1.25), switch=(0.15, 0.8), blend=(0.05, 0.35), hip_early=(0.1, 0.8), hip_late=(-0.2, 0.5),
    knee_early=(0.6, 1.6), knee_late=(-0.1, 0.25), ank_early=(-0.1, 0.5), ank_late=(-0.15, 0.25),
    knee_st=(0.0, 0.25), ank_st=(-0.15, 0.2), ank_push=(0.0, 0.9), push_start=(0.4, 0.95),
    cv=(0.0, 0.5), cd=(0.0, 2.0), min_swing=(0.4, 0.95), k_torso=(150.0, 700.0), d_torso=(10.0, 70.0),
    lean=(-0.15, 0.12), preswing=(0.0, 0.4), ank_pre=(0.0, 0.8), k_push=(0.0, 2.0), v_ref=(0.9, 1.4), knee_pre=(0.1, 0.9), hip_pull=(0.0, 60.0),
    kp_ank_st=(80.0, 450.0), kd_ank_st=(2.0, 30.0), kd_knee_sw=(6.0, 30.0), kd_ank_sw=(1.0, 10.0), kd_ank_pre=(0.5, 8.0),
    yield_gain=(0.1, 0.4), yield_decay=(0.05, 0.3), wait_touchdown=(0.0, 0.2), v0=(0.3, 1.2))
LATERAL_RANGES = dict(
    b_lat=(0.0, 0.08), k_lat=(0.5, 1.5), k_roll=(150.0, 800.0), d_roll=(10.0, 80.0), abd_ff=(0.4, 1.1),
    k_cop=(0.0, 1.5), k_yaw=(20.0, 200.0), d_yaw=(2.0, 20.0))
COUPLING_RANGES = {
    "matsuoka": dict(w_lr=(0.2, 0.9)),
    "commissural": dict(v0d=(0.0, 0.8), v0v=(0.0, 0.8), v3=(0.0, 0.4), v3e=(0.0, 0.6),
                        g_hip=(0.0, 1.0), hip_thr=(0.0, 0.4), g_load=(0.0, 0.5))}

# Weights of the bands; landing, push-off and speed count most. Bands not listed weigh 1.
WEIGHTS = {"knee_at_contact_deg": 2.0, "ankle_pf_peak_deg": 4.0, "ankle_moment_peak": 1.5,
           "knee_lr_peak_deg": 1.5, "double_support_pct": 1.5, "speed_ms": 4.0, "flight_pct": 1.5,
           "stride_cv_pct": 1.5, "grf_peak_bw": 1.5, "trunk_lean_deg": 4.0, "knee_lr_peak_time_pct": 0.5, "stance_pct": 0.5,
           "contra_toe_off_pct": 0.5, "lead_load_at_toe_off_bw": 0.5}
MIN_SCALE = {"flight_pct": 1.0, "rebounds_per_stride": 0.2, "lead_load_at_toe_off_bw": 0.25}
CURVE_WEIGHT = 4.0          # the whole stride counts, so that one good peak cannot stand in for a movement


def make_env(params: HumanCPGParams, dims: int, seconds: float, subject: int = 2, noise: float = 0.02, **kw):
    from exogait.sim.config import SimConfig
    from exogait.sim.env import ExoGaitEnv
    return ExoGaitEnv(subject=subject, controller="cpg", rhythm="human", dims=dims, init_noise=noise,
                      rhythm_kwargs={"params": params}, config=SimConfig(episode_seconds=seconds), **kw)


_CURVES = None


def norm_curves() -> dict:
    global _CURVES
    if _CURVES is None:
        c = json.loads(NORM_CURVES.read_text())
        _CURVES = {k: (np.array(c[k]["mean"]), np.array(c[k]["sd"])) for k in ("thigh", "knee", "ankle")}
    return _CURVES


def walk(params: HumanCPGParams, dims: int, seed: int, seconds: float, push=None, subject: int = 2,
         kick_at: float | None = None, keep_trace: bool = False) -> dict:
    """One measured walk. push = (time, forward N, sideways N), 0.1 s long."""
    env = make_env(params, dims, seconds, subject)
    rec = TraceRecorder(env)
    env.reset(seed=seed)
    work, act = 0.0, np.zeros(env.n_act)
    while True:
        if push is not None and env.data.time >= push[0]:
            env.push(push[1], 0.1, lateral=push[2])
            push = None
        if kick_at is not None and env.data.time >= kick_at:
            env.rhythm.kick(1, 0.25)
            kick_at = None
        _, _, term, trunc, info = env.step(act)
        work += info["work_human_J"]
        if term or trunc:
            break
    t, x = info["t"], info["x"]
    out = {"fell": bool(term), "survival": t / seconds if term else 1.0, "distance_m": x, "time_s": t,
           "period": env.rhythm.net.period, "metrics": {}, "curve_err": 5.0, "cot": 5.0}
    if t > 5.0 and x > 1.0:
        tr = rec.trace()
        with np.errstate(all="ignore"):
            m = assess_trace(tr)
            cur = stride_curves(tr)
        m["cot"] = out["cot"] = work / (env.mass * 9.81 * x)
        out["metrics"] = m
        err = [np.mean(np.abs(cur[k] - mu) / sd) for k, (mu, sd) in norm_curves().items()]
        out["curve_err"] = float(np.mean(err)) if np.all(np.isfinite(err)) else 5.0
        if keep_trace:
            out["trace"], out["curves"] = tr, cur
    rec.detach()
    return out


def cost(r: dict, dims: int) -> float:
    c = 100.0 * (1.0 - r["survival"])
    m, total = r["metrics"], 0.0
    for k, b in all_bands(dims == 3).items():
        v = m.get(k, np.nan)
        if v is None or not np.isfinite(v):
            dist = 6.0
        else:
            half = max((b.hi - b.lo) / 2, MIN_SCALE.get(k, 0.0))
            dist = max(0.0, b.lo - v, v - b.hi) / half
        total += WEIGHTS.get(k, 1.0) * math.log1p(dist)
    c += total + CURVE_WEIGHT * r["curve_err"] + 0.5 * min(r["cot"], 5.0)
    T = m.get("stride_time_s", np.nan)
    c += 10.0 * min(1.0, abs(T / r["period"] - 1.0)) if np.isfinite(T) else 10.0   # step at the CPG's rhythm
    if dims == 3:
        c += 0.2 * min(20.0, abs(m.get("heading_deg", 20.0))) + 0.2 * min(20.0, abs(m.get("roll_mean_deg", 20.0)))
    if not m:                                    # did not walk: prefer going further forwards
        c += 10.0 - 5.0 * float(np.clip(r["distance_m"], -1.0, 1.0))
    return float(c)


def scenarios(rng, seconds: float, push: bool, robust: bool = False) -> list[dict]:
    if robust:       # last round: two ordinary walks, two pushes from any side, one rhythm kick, one other body
        s = [dict(seed=int(rng.integers(1e6)), noise=0.0), dict(seed=int(rng.integers(1e6)), noise=0.05)]
        for _ in range(2):
            angle, size = rng.uniform(0, 2 * math.pi), rng.uniform(80.0, 200.0)
            s.append(dict(seed=int(rng.integers(1e6)), noise=0.0, push=(
                0.35 * seconds + rng.uniform(0, 1.2), size * math.cos(angle), 0.7 * size * math.sin(angle))))
        s.append(dict(seed=int(rng.integers(1e6)), noise=0.0, kick_at=0.35 * seconds + rng.uniform(0, 1.2)))
        s.append(dict(seed=int(rng.integers(1e6)), noise=0.0, subject=int(rng.integers(1, 51))))
        return s
    s = [dict(seed=int(rng.integers(1e6)), noise=0.0), dict(seed=int(rng.integers(1e6)), noise=0.05)]
    if push:
        f = 100.0 * rng.choice([-1.0, 1.0])
        s.append(dict(seed=int(rng.integers(1e6)), noise=0.05,
                      push=(0.4 * seconds + rng.uniform(0, 1.2), f, 60.0 * rng.choice([-1.0, 1.0]))))
    return s


def _disturbed(sc: dict) -> bool:
    return any(k in sc for k in ("push", "kick_at", "subject"))


def _job(a):
    d, sc, dims, seconds, subject = a
    try:
        p = HumanCPGParams(**d).replace(drive_noise=sc["noise"])
        r = walk(p, dims, sc["seed"], seconds, sc.get("push"), sc.get("subject", subject), sc.get("kick_at"))
    except RuntimeError:                          # the oscillator does not oscillate
        return 200.0, 0.0
    if _disturbed(sc):                            # these walks only have to stay up
        return 100.0 * (1.0 - r["survival"]), r["survival"]
    return cost(r, dims), r["survival"]


class CMA:
    """CMA-ES (Hansen, The CMA Evolution Strategy: A Tutorial, 2016) on the unit cube."""

    def __init__(self, x0, sigma, popsize, rng):
        n = self.n = len(x0)
        self.mean, self.sigma, self.rng, self.lam = np.array(x0, float), sigma, rng, popsize
        mu = popsize // 2
        w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
        self.w = w / w.sum()
        self.mueff = 1 / np.sum(self.w ** 2)
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1, 2 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff))
        self.damps = 1 + 2 * max(0, math.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs
        self.pc, self.ps, self.C = np.zeros(n), np.zeros(n), np.eye(n)
        self.chi = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.gen = 0

    def ask(self):
        self.D2, self.B = np.linalg.eigh(self.C)
        self.D = np.sqrt(np.maximum(self.D2, 1e-14))
        z = self.rng.normal(size=(self.lam, self.n))
        x = self.mean + self.sigma * (z * self.D) @ self.B.T
        return np.clip(x, 0.0, 1.0)               # parameters stop at the edge of their range

    def tell(self, x, f):
        order = np.argsort(f)[: len(self.w)]
        old, self.mean = self.mean, self.w @ x[order]
        step = (self.mean - old) / self.sigma
        self.ps = (1 - self.cs) * self.ps + math.sqrt(self.cs * (2 - self.cs) * self.mueff) * \
            (self.B @ ((self.B.T @ step) / self.D))
        self.gen += 1
        norm = np.linalg.norm(self.ps)
        h = norm / math.sqrt(1 - (1 - self.cs) ** (2 * self.gen)) < (1.4 + 2 / (self.n + 1)) * self.chi
        self.pc = (1 - self.cc) * self.pc + h * math.sqrt(self.cc * (2 - self.cc) * self.mueff) * step
        y = (x[order] - old) / self.sigma
        self.C = ((1 - self.c1 - self.cmu) * self.C + self.c1 * np.outer(self.pc, self.pc)
                  + self.cmu * (y.T * self.w) @ y)
        self.C = (self.C + self.C.T) / 2
        self.sigma = min(0.5, self.sigma * math.exp((self.cs / self.damps) * (norm / self.chi - 1)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", type=int, default=2)
    ap.add_argument("--dims", type=int, default=3)
    ap.add_argument("--coupling", choices=["matsuoka", "commissural"], default="matsuoka")
    ap.add_argument("--start", type=Path, help="parameter JSON to start from")
    ap.add_argument("--random", type=int, default=1500, help="random candidates before CMA-ES")
    ap.add_argument("--generations", type=int, default=200)
    ap.add_argument("--population", type=int, default=24)
    ap.add_argument("--sigma", type=float, default=0.15, help="first step size (share of each range)")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--push-from", type=int, default=100, help="generation from which pushes are added")
    ap.add_argument("--robust", action="store_true",
                    help="final round: every candidate also gets pushes, a rhythm kick and another body")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("results/phase2/cpg3d_params.json"))
    ap.add_argument("--copy-to", type=Path, help="folder that also gets the parameters and log (backup)")
    a = ap.parse_args(argv)

    ranges = {**RANGES, **(LATERAL_RANGES if a.dims == 3 else {}), **COUPLING_RANGES[a.coupling]}
    base = HumanCPGParams.load(a.start) if a.start else HumanCPGParams()
    base = base.replace(coupling=a.coupling, drive_noise=0.0,
                        tuned_height=make_env(base, a.dims, 1.0, a.subject).h0)
    names, lo, hi = list(ranges), np.array([r[0] for r in ranges.values()]), np.array([r[1] for r in ranges.values()])
    to_params = lambda x: {**asdict(base), **dict(zip(names, (lo + np.asarray(x) * (hi - lo)).tolist()))}
    x_base = np.clip((np.array([getattr(base, k) for k in names]) - lo) / (hi - lo), 0, 1)
    rng = np.random.default_rng(a.seed)
    pool = mp.Pool(a.workers)
    t0 = time.time()

    def evaluate(X, scen, seconds):
        jobs = [(to_params(x), s, a.dims, seconds, a.subject) for x in X for s in scen]
        r = np.array(pool.map(_job, jobs, chunksize=1)).reshape(len(X), len(scen), 2)
        # Gait is judged on the undisturbed walks and staying up on the disturbed ones. Judging the gait
        # during a push or kick too makes looking human and staying up compete.
        hit = np.array([_disturbed(s) for s in scen])
        f = r[:, ~hit, 0].mean(1) + (r[:, hit, 0].mean(1) if hit.any() else 0.0)
        return f, r[:, :, 1].mean(1)

    x0 = x_base
    if a.random:
        X = rng.random((a.random, len(names)))
        X[: a.random // 2] = np.clip(x_base + rng.normal(0, 0.2, (a.random // 2, len(names))), 0, 1)
        X[0] = x_base
        f, _ = evaluate(X, scenarios(rng, 6.0, False)[:1], 6.0)
        top = X[np.argsort(f)[:24]]
        f, s = evaluate(top, scenarios(rng, a.seconds, False), a.seconds)
        x0 = top[np.argmin(f)]
        print(f"random search ({a.random}): best cost {f.min():.1f}, survival {s[np.argmin(f)]:.2f} "
              f"[{time.time() - t0:.0f} s]", flush=True)
    es = CMA(x0, a.sigma, a.population, rng)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    log = []

    def save():
        HumanCPGParams(**to_params(np.clip(es.mean, 0, 1))).save(a.out)
        lf = a.out.with_name(a.out.stem + "_search.json")
        lf.write_text(json.dumps(log))
        if a.copy_to:
            a.copy_to.mkdir(parents=True, exist_ok=True)
            for f in (a.out, lf):
                shutil.copyfile(f, a.copy_to / f.name)

    for g in range(a.generations):
        X = es.ask()
        f, s = evaluate(X, scenarios(rng, a.seconds, g >= a.push_from, a.robust), a.seconds)
        es.tell(X, f)
        log.append({"gen": g + 1, "best": float(f.min()), "median": float(np.median(f)),
                    "survival": float(np.mean(s)), "sigma": es.sigma, "s": round(time.time() - t0)})
        if (g + 1) % 5 == 0 or g + 1 == a.generations:
            save()
            print(f"generation {g + 1}/{a.generations}: best {f.min():.1f}  median {np.median(f):.1f}  "
                  f"survival {np.mean(s):.2f}  step {es.sigma:.3f}  [{time.time() - t0:.0f} s]", flush=True)
    pool.close()
    save()
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
