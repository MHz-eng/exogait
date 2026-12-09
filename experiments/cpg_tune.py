"""Tune the CPG walker's parameters by search (Phase 2, "Tune CPG parameters").

Each candidate is simulated on flat ground for --seconds, from --seeds different random
starts (joint-angle noise), and scored:

    score = 10 * survival  +  10 * min(speed, target) / target  -  cot_weight * CoT
            - 10 * |stride time / CPG period - 1|  -  2 * max(0, peak vertical GRF - 1.5 BW)

survival = fraction of the episode before a fall (1 = never fell), averaged over seeds.
The stride term makes the body actually step at the oscillator's rhythm: without it the
search finds fast shuffling gaits where foot contact resets the CPG long before its own
swing would end, so the period no longer matters. The GRF term avoids stamping.
Stage 1 samples --random candidates uniformly in the ranges below. Stage 2 refines the
best few by random perturbation for --generations rounds (a simple evolution strategy).
The best parameters are written to --out (default results/phase2/cpg_params.json), which
run_phase2.py and the walking scripts load.

    python experiments/cpg_tune.py --random 120 --generations 10
    python experiments/cpg_tune.py --start results/phase2/cpg_params.json --random 0 --generations 10
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from exogait.control.cpg import CPGWalkParams

# Search ranges (rad, s, rad/m, rad per m/s).
RANGES = dict(period=(0.8, 1.3), switch=(0.5, 0.95), hip_early=(0.2, 0.8), hip_late=(-0.3, 0.3),
              knee_early=(0.4, 1.3), knee_late=(0.0, 0.3), ank_early=(0.0, 0.6), ank_late=(0.0, 0.4),
              knee_st=(0.0, 0.25), ank_push=(0.0, 0.5), push_start=(0.4, 0.95), cv=(0.0, 0.6),
              cd=(0.0, 2.5), min_swing=(0.5, 0.98))


def evaluate(params: CPGWalkParams, subject: int = 2, seconds: float = 20.0, seeds=(0, 1, 2),
             noise: float = 0.02, target_speed: float = 0.8, cot_weight: float = 1.0) -> dict:
    from exogait.sim.config import SimConfig
    from exogait.sim.env import ExoGaitEnv

    surv, speed, cot, stride, grf, falls = [], [], [], [], [], 0
    for seed in seeds:
        try:
            env = ExoGaitEnv(subject=subject, controller="cpg", rhythm="matsuoka",
                             rhythm_kwargs={"params": params}, init_noise=noise,
                             config=SimConfig(episode_seconds=seconds))
        except RuntimeError:          # oscillator does not oscillate
            return {"score": -1.0}
        env.reset(seed=seed)
        work, x0 = 0.0, float(env.data.qpos[0])
        onsets, was, peak = [], True, 0.0
        while True:
            _, _, term, trunc, info = env.step(np.zeros(6))
            work += info["work_human_J"]
            if info["swing"][0] and not was:
                onsets.append(info["t"])
            was = bool(info["swing"][0])
            if info["t"] > 2.0:
                peak = max(peak, info["grf_P"][2], info["grf_N"][2])
            if term or trunc:
                break
        t, dist = info["t"], info["x"] - x0
        falls += int(term)
        surv.append(t / seconds if term else 1.0)
        speed.append(dist / t)
        cot.append(work / (env.mass * 9.81 * dist) if dist > 0.5 else 5.0)
        stride.append(float(np.mean(np.diff(onsets))) if len(onsets) > 2 else 0.0)
        grf.append(peak / (env.mass * 9.81))
    s, v, c = float(np.mean(surv)), float(np.mean(speed)), float(np.mean(cot))
    st, g = float(np.mean(stride)), float(np.mean(grf))
    score = (10 * s + 10 * min(max(v, 0.0), target_speed) / target_speed - cot_weight * min(c, 5.0)
             - 10 * min(abs(st / params.period - 1), 1.0) - 2 * max(0.0, g - 1.5))
    return {"score": score, "survival": s, "speed": v, "cot": c, "stride": st, "grf_bw": g, "falls": falls}


def _job(args):
    d, kw = args
    return d, evaluate(CPGWalkParams(**d), **kw)


def _sample(rng, base: CPGWalkParams) -> dict:
    d = asdict(base)
    for k, (a, b) in RANGES.items():
        d[k] = float(rng.uniform(a, b))
    d["phase_reset"] = bool(rng.integers(2))
    return d


def _perturb(rng, d: dict, sigma: float) -> dict:
    d = dict(d)
    for k, (a, b) in RANGES.items():
        d[k] = float(np.clip(d[k] + rng.normal(0, sigma * (b - a)), a, b))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", type=int, default=2)
    ap.add_argument("--start", type=Path, help="parameter JSON to start the refinement from")
    ap.add_argument("--random", type=int, default=120, help="stage 1: random candidates")
    ap.add_argument("--generations", type=int, default=10, help="stage 2: refinement rounds")
    ap.add_argument("--population", type=int, default=24, help="candidates per refinement round")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--target-speed", type=float, default=0.8)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", type=Path, default=Path("results/phase2/cpg_params.json"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    kw = dict(subject=a.subject, seconds=a.seconds, seeds=tuple(range(a.seeds)),
              target_speed=a.target_speed)
    base = CPGWalkParams.load(a.start) if a.start else CPGWalkParams()
    pool = mp.Pool(a.workers)
    t0 = time.time()
    scored: list[tuple[dict, dict]] = []

    def run(cands):
        res = pool.map(_job, [(c, kw) for c in cands])
        scored.extend(res)
        scored.sort(key=lambda r: -r[1]["score"])
        return res

    print(f"tuning on subject {a.subject}: {a.seeds} seeds x {a.seconds:g} s per candidate, "
          f"{a.workers} worker processes", flush=True)
    run([asdict(base)])
    if a.random:
        run([_sample(rng, base) for _ in range(a.random)])
        b = scored[0][1]
        print(f"stage 1 ({a.random} random): best score {b['score']:.2f}  survival {b['survival']:.2f}  "
              f"speed {b['speed']:.2f} m/s  CoT {b['cot']:.2f}  stride {b['stride']:.2f} s  "
              f"[{time.time() - t0:.0f} s]", flush=True)
    for g in range(a.generations):
        parents = [d for d, _ in scored[:6]]
        sigma = 0.08 * (1 - 0.5 * g / max(1, a.generations))
        run([_perturb(rng, parents[i % len(parents)], sigma) for i in range(a.population)])
        b = scored[0][1]
        print(f"round {g + 1}/{a.generations}: best score {b['score']:.2f}  survival {b['survival']:.2f}  "
              f"speed {b['speed']:.2f} m/s  CoT {b['cot']:.2f}  stride {b['stride']:.2f} s  "
              f"GRF {b['grf_bw']:.1f} BW  falls {b['falls']}  "
              f"[{time.time() - t0:.0f} s]", flush=True)
    pool.close()

    best_d, best = scored[0]
    params = CPGWalkParams(**best_d)
    params.save(a.out)
    log = a.out.with_name(a.out.stem + "_search.json")
    log.write_text(json.dumps([{**r, **{k: d[k] for k in RANGES}, "phase_reset": d["phase_reset"]}
                               for d, r in scored[:50]], indent=1))
    print(f"\nbest: score {best['score']:.2f}, survival {best['survival']:.2f}, "
          f"speed {best['speed']:.2f} m/s, CoT {best['cot']:.2f}, stride {best['stride']:.2f} s "
          f"(CPG period {best_d['period']:.2f} s), peak GRF {best['grf_bw']:.1f} BW")
    print("  " + ", ".join(f"{k}={best_d[k]:.3f}" for k in RANGES) + f", phase_reset={best_d['phase_reset']}")
    print(f"saved {a.out} (top 50 candidates in {log.name})")


if __name__ == "__main__":
    main()
