"""Phase 3 evaluation of a trained RL-only policy, with the same measures as Phase 2's CPG.

    python experiments/rl_eval.py logs/phase3/runs/s02_rlonly_v1                  # everything
    python experiments/rl_eval.py logs/phase3/runs/s02_rlonly_v1 --only walk --seeds 10

Parts (--only picks some):
  training   learning curve from the run's monitor files -> training_curve.png
  walk       --seeds episodes of --seconds on flat ground from random starts, logged to
             walk/episode_XXXX.csv + summary.csv, plotted (episode plot, stick figures).
  stability  pushes of growing size (forward and backward, 0.1 s on the torso at t = 5 s);
             the largest one it survives in both test starts is reported. Also for the CPG
             if the cpg part ran.
  cpg        walks the Phase 2 CPG (results/phase2/cpg_params.json) with exactly the same code,
             starts and measures, for a like-for-like table -> cpg_walk/
  compare    table of RL-only next to the CPG (from the cpg part if it ran, else
             results/phase2/phase2_results.json, logs/phase2/, or the 9 Dec 2026 numbers).
All numbers go to phase3_results.json in --out.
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

COL = {"P": "#c0392b", "N": "#2c6fbb"}

# Phase 2 CPG results on the same body (subject 2, flat, 10 x 20 s), used if no results file is found.
PHASE2_FALLBACK = {"walk": {"episodes": 10, "falls": 0, "speed_mps": 1.02, "stride_time_s": 1.10,
                            "stride_time_cv_pct": 1.7, "cadence_steps_min": 109, "pitch_rms_deg": 2.5,
                            "cot": 1.01, "step_asym_pct": float("nan")},
                   "stability": {"max_push_forward_N": 50, "max_push_backward_N": 400}}


class Policy:
    """A trained run folder: model.zip + vecnormalize.pkl (observation scaling) + config.json."""

    def __init__(self, run: Path):
        import pickle
        from stable_baselines3 import PPO
        self.run = Path(run)
        self.cfg = json.loads((self.run / "config.json").read_text())
        self.model = PPO.load(self.run / "model.zip", device="cpu")
        with open(self.run / "vecnormalize.pkl", "rb") as f:
            self.norm = pickle.load(f)

    def act(self, obs):
        o = self.norm.normalize_obs(np.asarray(obs, dtype=np.float32)[None])
        a, _ = self.model.predict(o, deterministic=True)
        return a[0]

    def make_env(self, seconds=20.0, **kw):
        from exogait.sim.config import SimConfig
        from exogait.sim.env import ExoGaitEnv
        return ExoGaitEnv(**self.cfg, config=SimConfig(episode_seconds=seconds), **kw)


load_policy = Policy


class CPGController:
    """The Phase 2 CPG behind the same interface, so both controllers are measured by the same code."""

    def __init__(self, params="results/phase2/cpg_params.json", subject=2):
        from cpg_eval import load_params
        self.params, self.subject = load_params(Path(params)), subject

    def act(self, obs):
        return np.zeros(6)

    def make_env(self, seconds=20.0, **kw):
        from cpg_eval import make_env
        return make_env(self.params, self.subject, seconds, **kw)


def run_episode(policy: Policy, env, seed, push_at=None, push_force=0.0):
    """One episode; returns (fell, time, distance, positive work)."""
    obs, _ = env.reset(seed=seed)
    x0, work, pushed = float(env.unwrapped.data.qpos[0]), 0.0, False
    while True:
        if push_at is not None and not pushed and env.unwrapped.data.time >= push_at:
            env.unwrapped.push(push_force, 0.1)
            pushed = True
        obs, _, term, trunc, info = env.step(policy.act(obs))
        work += info["work_human_J"]
        if term or trunc:
            return bool(term), float(info["t"]), float(info["x"] - x0), work


def gait_stats(csv: Path) -> dict:
    """Stride timing from paretic heel strikes (foot contact 0 -> 1 after >= 0.1 s in the air)."""
    df = pd.read_csv(csv)
    t = df.t.to_numpy()
    c = df.contact_P.to_numpy()
    strikes, air = [], 0
    for i in range(1, len(c)):
        air = air + 1 if c[i] == 0 else air
        if c[i] == 1 and c[i - 1] == 0:
            if air >= 5:            # 5 control steps = 0.1 s of swing
                strikes.append(t[i])
            air = 0
    strides = np.diff(strikes)[1:] if len(strikes) > 2 else np.array([])
    return {"pitch_rms_deg": float(np.degrees(np.sqrt(np.mean(df.pitch ** 2)))),
            "hip_height_range_cm": float((df.torso_height.max() - df.torso_height.min()) * 100),
            "stride_time_s": float(np.mean(strides)) if len(strides) else float("nan"),
            "stride_time_cv_pct": float(np.std(strides) / np.mean(strides) * 100) if len(strides) > 1 else float("nan"),
            "cadence_steps_min": float(120 / np.mean(strides)) if len(strides) else float("nan"),
            "double_support_pct": float(np.mean((df.contact_P == 1) & (df.contact_N == 1)) * 100),
            "flight_pct": float(np.mean((df.contact_P == 0) & (df.contact_N == 0)) * 100)}


# ---------------------------------------------------------------------------
def part_training(policy: Policy, out: Path) -> dict:
    files = sorted(policy.run.glob("monitor/*.monitor.csv"))
    if not files:
        print("no monitor files in the run folder (older run): skipping the learning curve")
        return {}
    df = pd.concat([pd.read_csv(f, skiprows=1) for f in files]).sort_values("t")
    df["steps"] = df.l.cumsum()
    win = max(1, len(df) // 50)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(df.steps / 1e6, df.r.rolling(win).mean(), "k")
    ax[0].set_xlabel("training steps (millions)")
    ax[0].set_ylabel("episode reward")
    ax[1].plot(df.steps / 1e6, df.l.rolling(win).mean() * 0.02, "k")
    ax[1].axhline(20, color="grey", ls=":", lw=1)
    ax[1].set_xlabel("training steps (millions)")
    ax[1].set_ylabel("episode length (s), 20 = no fall")
    fig.suptitle("PPO training (rolling mean)")
    fig.tight_layout()
    fig.savefig(out / "training_curve.png", dpi=110)
    plt.close(fig)
    tail = df.tail(max(20, len(df) // 20))
    res = {"train_steps": int(df.steps.iloc[-1]), "train_minutes": float(df.t.iloc[-1] / 60),
           "final_ep_reward": float(tail.r.mean()), "final_ep_seconds": float(tail.l.mean() * 0.02)}
    print(f"training: {res['train_steps']:,} steps in {res['train_minutes']:.0f} min; last episodes last "
          f"{res['final_ep_seconds']:.1f} s on average")
    print(f"saved {out / 'training_curve.png'}")
    return res


def plot_stick_strip(policy: Policy, out: Path, t0=4.0, t1=6.3, every=0.15, label="RL-only") -> None:
    env = policy.make_env(seconds=t1 + 0.1)
    obs, _ = env.reset(seed=0)
    m, d = env.model, env.data
    tg = m.geom("torso").id
    frames, next_t = [], t0
    while d.time < t1:
        obs, _, term, _, _ = env.step(policy.act(obs))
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
    ax.set_title(f"{label} walking, snapshots every {every:g} s from t = {t0:g} to {t1:g} s "
                 f"(red = paretic side, blue = non-paretic)")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def part_walk(policy: Policy, out: Path, seeds, seconds, folder_name="walk", label="RL-only") -> dict:
    from exogait.sim.episode_log import LoggingWrapper
    from plot_episode import plot_episode
    folder = out / folder_name
    folder.mkdir(parents=True, exist_ok=True)
    for f in folder.glob("*"):
        if f.is_file():
            f.unlink()
    env = LoggingWrapper(policy.make_env(seconds), folder, extra={"name": folder_name})
    for seed in range(seeds):
        obs, _ = env.reset(seed=1000 + seed)       # starts the policy never trained on
        while True:
            obs, _, term, trunc, _ = env.step(policy.act(obs))
            if term or trunc:
                break
        s = env.last_summary
        print(f"episode {seed}: fell={s['fell']}  {s['duration_s']:.1f} s  {s['distance_m']:.2f} m  "
              f"{s['speed_mps']:.2f} m/s  CoT {s['cot_total']:.2f}  step asym {s['step_asym_pct']:.1f}%")
    df = pd.read_csv(folder / "summary.csv")
    plot_episode(folder / "episode_0000.csv")
    plot_stick_strip(policy, folder / "stick_figures.png", label=label)
    st = pd.DataFrame([gait_stats(f) for f in sorted(folder.glob("episode_*.csv"))]).mean(numeric_only=True)
    res = {"episodes": int(len(df)), "falls": int(df.fell.sum()),
           "survival_rate": float(1 - df.fell.mean()), "speed_mps": float(df.speed_mps.mean()),
           "speed_sd": float(df.speed_mps.std(ddof=0)), "distance_m": float(df.distance_m.mean()),
           "cot": float(df.cot_total.mean()), "step_asym_pct": float(df.step_asym_pct.mean()),
           "grf_peak_bw": float(df[["grf_peak_P_bw", "grf_peak_N_bw"]].max(axis=1).mean()),
           "grf_asym_pct": float(df.grf_asym_pct.mean()), **st.to_dict()}
    print(f"walk: {res['episodes'] - res['falls']}/{res['episodes']} episodes without a fall, "
          f"{res['speed_mps']:.2f} m/s, CoT {res['cot']:.2f}, stride {res['stride_time_s']:.2f} s "
          f"(CV {res['stride_time_cv_pct']:.1f}%), torso pitch RMS {res['pitch_rms_deg']:.1f} deg")
    print(f"saved {folder}")
    return res


def part_stability(policy: Policy, label="RL-only") -> dict:
    res = {}
    for direction, sign in (("forward", 1), ("backward", -1)):
        best = 0.0
        for f in range(25, 401, 25):
            ok = all(not run_episode(policy, policy.make_env(10.0), 1000 + s, push_at=5.0,
                                     push_force=sign * f)[0] for s in (0, 1))
            if not ok:
                break
            best = float(f)
        res[f"max_push_{direction}_N"] = best
        res[f"max_push_{direction}_Ns"] = best * 0.1
        print(f"{label} push test {direction}: survives up to {best:.0f} N for 0.1 s ({best * 0.1:.1f} N s)")
    return res


def phase2_results() -> tuple[dict, str]:
    for p in (Path("results/phase2/phase2_results.json"), Path("logs/phase2/phase2_results.json")):
        if p.exists():
            return json.loads(p.read_text()), str(p)
    return PHASE2_FALLBACK, "Phase 2 numbers measured on 9 Dec 2026"


def part_compare(res: dict, out: Path) -> dict:
    if "cpg_walk" in res:     # CPG measured by this script, with the same code and starts
        cpg = {"walk": res["cpg_walk"], "stability": res.get("cpg_stability") or phase2_results()[0].get("stability", {})}
        source = "measured in this run with the same code and the same starts"
    else:
        cpg, source = phase2_results()
    w2, s2 = cpg.get("walk", {}), cpg.get("stability", {})
    w3, s3 = res.get("walk", {}), res.get("stability", {})
    f = lambda d, k, fmt: (fmt.format(d[k]) if k in d and d[k] is not None and np.isfinite(d[k]) else "n/a")
    rows = [("Episodes without a fall",
             f"{w2.get('episodes', 0) - w2.get('falls', 0)} / {w2.get('episodes', 0)}",
             f"{w3.get('episodes', 0) - w3.get('falls', 0)} / {w3.get('episodes', 0)}"),
            ("Walking speed (m/s)", f(w2, "speed_mps", "{:.2f}"), f(w3, "speed_mps", "{:.2f}")),
            ("Stride time (s)", f(w2, "stride_time_s", "{:.2f}"), f(w3, "stride_time_s", "{:.2f}")),
            ("Stride time variability (CV %)", f(w2, "stride_time_cv_pct", "{:.1f}"), f(w3, "stride_time_cv_pct", "{:.1f}")),
            ("Cadence (steps/min)", f(w2, "cadence_steps_min", "{:.0f}"), f(w3, "cadence_steps_min", "{:.0f}")),
            ("Torso pitch RMS (deg)", f(w2, "pitch_rms_deg", "{:.1f}"), f(w3, "pitch_rms_deg", "{:.1f}")),
            ("Step length asymmetry (%)", f(w2, "step_asym_pct", "{:.1f}"), f(w3, "step_asym_pct", "{:.1f}")),
            ("Time with both feet in the air (%)", f(w2, "flight_pct", "{:.1f}"), f(w3, "flight_pct", "{:.1f}")),
            ("Peak vertical GRF (body weights)", f(w2, "grf_peak_bw", "{:.2f}"), f(w3, "grf_peak_bw", "{:.2f}")),
            ("Cost of transport (mechanical)", f(w2, "cot", "{:.2f}"), f(w3, "cot", "{:.2f}")),
            ("Largest forward push (N, 0.1 s)", f(s2, "max_push_forward_N", "{:.0f}"), f(s3, "max_push_forward_N", "{:.0f}")),
            ("Largest backward push (N, 0.1 s)", f(s2, "max_push_backward_N", "{:.0f}"), f(s3, "max_push_backward_N", "{:.0f}"))]
    w = max(len(r[0]) for r in rows)
    lines = [f"  {'Measure':<{w}}  {'CPG only (Phase 2)':>18}  {'RL only (Phase 3)':>18}",
             "  " + "-" * (w + 40)] + [f"  {a:<{w}}  {b:>18}  {c:>18}" for a, b, c in rows]
    lines.append(f"\n  CPG column from: {source}. Same body (subject 2), flat ground, 20 s episodes.")
    t = res.get("training", {})
    if t:
        lines.append(f"  RL policy: {t['train_steps']:,} PPO steps, {t['train_minutes']:.0f} min of training.")
    text = "\n".join(lines)
    print(text)
    (out / "phase3_results.txt").write_text(text + "\n")
    return {"cpg_source": source}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path, help="trained run folder")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--only", nargs="*", choices=["training", "walk", "cpg", "stability", "compare"])
    ap.add_argument("--cpg-params", default="results/phase2/cpg_params.json")
    ap.add_argument("--out", type=Path, default=Path("logs/phase3"))
    a = ap.parse_args()
    parts = a.only or ["training", "walk", "cpg", "stability", "compare"]
    a.out.mkdir(parents=True, exist_ok=True)
    policy = load_policy(a.run)
    results_file = a.out / "phase3_results.json"
    results = json.loads(results_file.read_text()) if results_file.exists() else {}
    results["run"] = str(a.run)
    for part in parts:
        print(f"\n--- {part} ---")
        if part == "training":
            results["training"] = part_training(policy, a.out)
        elif part == "walk":
            results["walk"] = part_walk(policy, a.out, a.seeds, a.seconds)
        elif part == "cpg":
            results["cpg_walk"] = part_walk(CPGController(a.cpg_params, policy.cfg.get("subject", 2)),
                                            a.out, a.seeds, a.seconds, folder_name="cpg_walk", label="CPG-only")
        elif part == "stability":
            results["stability"] = part_stability(policy)
            if "cpg_walk" in results:
                results["cpg_stability"] = part_stability(CPGController(a.cpg_params, policy.cfg.get("subject", 2)),
                                                          label="CPG-only")
        elif part == "compare":
            results["compare"] = part_compare(results, a.out)
    results_file.write_text(json.dumps(results, indent=2))
    print(f"\nsaved {results_file}")


if __name__ == "__main__":
    main()
