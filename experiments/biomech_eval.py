"""Measure the CPG walker against human gait biomechanics (1 kHz) and test the
biomechanics decision rules.

Variants (all subject 2, flat ground, same seeds):
  phase2      the Phase 2 walker with knee yield off
  knee_yield  the current default (load-triggered knee yield above 1 BW)
  biomech     prototype of the rules in exogait.biomech.rules:
              - toe-off load gate: the trailing leg may only start swing once the leading
                foot carries >= 80 % of the load for 30 ms (6-25 % of a stride after strike)
              - spring-like knee yield from the first newton of load, only in the first
                20 % of the stride, capped at 20 deg

Outputs: results/biomech/ (table.md, metrics.csv, stroke_dataset.csv, figures).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from exogait.biomech import HUMAN_WALKING, assess_trace, band_table, stroke_dataset_summary
from exogait.biomech.rules import DEFAULT_RULES, BiomechRules, ToeOffGate, knee_yield_step
from exogait.control.cpg import CPGWalker, CPGWalkParams

ROOT = Path(__file__).resolve().parents[1]
PARAMS = ROOT / "results" / "phase2" / "cpg_params.json"


class BiomechCPGWalker(CPGWalker):
    """CPGWalker with the toe-off load gate and the spring-like knee yield (prototype)."""

    def __init__(self, reference=None, params=None, rules: BiomechRules = DEFAULT_RULES):
        super().__init__(reference, params)
        self.rules = rules
        self.gate = ToeOffGate(rules)
        self.hold_leg = None              # trailing leg kept in stance by the gate
        self.n_holds = 0

    def reset(self, phase0: float = 0.0) -> None:
        super().reset(phase0)
        self.gate = ToeOffGate(self.rules)
        self.hold_leg = None
        self.n_holds = 0
        self._air = np.zeros(2)
        self._since = np.full(2, np.inf)
        self._lead = None

    def _loads(self, env):
        mg = env.mass * 9.81
        return np.array([env.foot_grf("P")[2], env.foot_grf("N")[2]]) / mg

    def command(self, env):
        before = self.swing.copy()
        T = self.net.period
        if self.hold_leg is not None:
            if self.gate.allowed(T):
                self.hold_leg = None                      # release: the frozen swing goes on
            else:
                self._freeze_and_hold(env)
                return self._last_out
        out = super().command(env)
        # A stance leg that the CPG just switched to swing (by its rhythm or by the
        # touchdown reset): is the other leg carrying the body yet?
        for i in (0, 1):
            if self.swing[i] and not before[i] and self._lead == 1 - i and not self.gate.allowed(T):
                self.hold_leg = i
                self.n_holds += 1
                self._apply_hold(env)
        self._last_out = out
        return out

    def _freeze_and_hold(self, env):
        step, p = self.net.step, self.p
        self.net.step = lambda *a, **k: None              # the rhythm waits (like touchdown wait)
        self.p = p.replace(phase_reset=False)             # and no reset while both feet are down
        try:
            self._last_out = super().command(env)
        finally:
            self.net.step, self.p = step, p
        self._apply_hold(env)

    def _apply_hold(self, env):
        i = self.hold_leg
        a = 3 * i
        self.swing[i] = False
        self.blend_w[i] = 0.0
        self.target[a] = np.nan
        self.target[a + 1] = self.p.knee_st
        self.target[a + 2] = self.p.ank_st - self.p.ank_push      # keep pushing off

    def _update_knee_yield(self, env) -> None:
        h = env.model.opt.timestep
        load = self._loads(env)
        T = self.net.period
        for i in (0, 1):
            down = load[i] > self.rules.contact_bw
            if not down:
                self._air[i] += h
                self._since[i] = np.inf if self._air[i] >= 0.1 else self._since[i] + h
            else:
                if self._air[i] >= 0.1:                    # a real heel strike
                    self._since[i] = 0.0
                    self._lead = i
                    self.gate.touchdown()
                else:
                    self._since[i] += h
                self._air[i] = 0.0
            if self.swing[i]:
                self.knee_yield[i] = 0.0
            else:
                self.knee_yield[i] = knee_yield_step(self.knee_yield[i], load[i], self._since[i], h, T, self.rules)
        if self._lead is not None:
            self.gate.update(load[self._lead], load[1 - self._lead], h)


def make_env(variant: str, seconds: float, subject: int = 2):
    from exogait.sim.config import SimConfig
    from exogait.sim.env import ExoGaitEnv
    p = CPGWalkParams.load(PARAMS)
    if variant == "phase2":
        p = p.replace(yield_gain=0.0)
    env = ExoGaitEnv(subject=subject, controller="cpg", rhythm="matsuoka",
                     rhythm_kwargs={"params": p}, init_noise=0.02,
                     config=SimConfig(episode_seconds=seconds))
    if variant == "biomech":
        r = DEFAULT_RULES
        env.rhythm = BiomechCPGWalker(env.ref, p.replace(yield_gain=r.yield_gain))
    return env


def record(env, seed: int) -> tuple[dict, bool]:
    """Run one episode and sample the state at every physics step (1 kHz)."""
    import mujoco  # noqa: F401
    rec = {k: [] for k in ("t", "load_P", "load_N", "knee_P", "knee_N", "thigh_P", "thigh_N",
                           "ankle_P", "ankle_N", "heel_z_P", "heel_z_N", "torso_height", "pitch")}
    walker = env.rhythm
    inner = walker.torques
    mg = env.mass * 9.81

    def torques(e):
        d = e.data
        rec["t"].append(d.time)
        for leg, a in (("P", 3), ("N", 6)):
            rec[f"load_{leg}"].append(e.foot_grf(leg)[2] / mg)
            rec[f"thigh_{leg}"].append(d.qpos[a] - d.qpos[2])
            rec[f"knee_{leg}"].append(d.qpos[a + 1])
            rec[f"ankle_{leg}"].append(d.qpos[a + 2])
            rec[f"heel_z_{leg}"].append(d.site_xpos[e._heel[leg]][2])
        rec["torso_height"].append(e.torso_height)
        rec["pitch"].append(d.qpos[2])
        return inner(e)

    walker.torques = torques
    env.reset(seed=seed)
    fell = False
    while True:
        _, _, term, trunc, _ = env.step(np.zeros(6))
        if term or trunc:
            fell = bool(term)
            break
    tr = {k: np.asarray(v) for k, v in rec.items()}
    dt = np.gradient(tr["t"])
    dt[dt <= 0] = 1e-3
    for leg in "PN":
        tr[f"heel_vz_{leg}"] = np.gradient(tr[f"heel_z_{leg}"]) / dt
    return tr, fell


def plot_trace(traces: dict, out: Path, window=(12.0, 14.5)):
    fig, ax = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    for row, (name, tr) in enumerate(traces.items()):
        m = (tr["t"] >= window[0]) & (tr["t"] <= window[1])
        t = tr["t"][m]
        ax[row].plot(t, tr["load_P"][m], color="#c0392b", lw=1.2, label="paretic foot load")
        ax[row].plot(t, tr["load_N"][m], color="#2471a3", lw=1.2, label="non-paretic foot load")
        both_off = (tr["load_P"][m] <= 0.02) & (tr["load_N"][m] <= 0.02)
        ax[row].fill_between(t, 0, 3.2, where=both_off, color="k", alpha=0.25, label="both feet off")
        ax[row].axhspan(1.0, 1.3, color="green", alpha=0.12, label="human peak band")
        k2 = ax[row].twinx()
        k2.plot(t, np.degrees(tr["knee_P"][m]), color="#c0392b", lw=0.8, ls="--")
        k2.plot(t, np.degrees(tr["knee_N"][m]), color="#2471a3", lw=0.8, ls="--")
        k2.set_ylabel("knee flexion (deg), dashed")
        ax[row].set_ylabel("vertical GRF (BW)")
        ax[row].set_ylim(0, 3.3)
        ax[row].set_title(name)
    ax[0].legend(fontsize=7, loc="upper right", ncol=4)
    ax[-1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_stroke(summary: dict, out: Path):
    df = pd.DataFrame(summary["rows"])
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    ax[0].scatter(df.speed, df.knee_at_contact_deg, c="#c0392b", s=18)
    ax[0].axhspan(0, 10, color="green", alpha=0.15, label="healthy 0-10")
    ax[0].set_xlabel("walking speed (m/s)")
    ax[0].set_ylabel("paretic knee at heel strike (deg)")
    ax[1].scatter(df.speed, df.knee_yield_deg, c="#c0392b", s=18)
    ax[1].axhspan(10, 20, color="green", alpha=0.15, label="healthy ~10-15")
    ax[1].set_xlabel("walking speed (m/s)")
    ax[1].set_ylabel("paretic loading-response knee yield (deg)")
    ax[2].scatter(df.speed, df.knee_swing_peak_deg, c="#c0392b", s=18)
    ax[2].axhspan(55, 70, color="green", alpha=0.15, label="healthy 55-70")
    ax[2].set_xlabel("walking speed (m/s)")
    ax[2].set_ylabel("paretic peak swing knee flexion (deg)")
    for a in ax:
        a.legend(fontsize=7)
    fig.suptitle(f"50 stroke survivors (dataset): paretic knee against healthy bands")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--variants", default="phase2,knee_yield,biomech")
    ap.add_argument("--out", default=str(ROOT / "results" / "biomech"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    summary = stroke_dataset_summary(ROOT / "data" / "references")
    pd.DataFrame(summary["rows"]).round(3).to_csv(out / "stroke_dataset.csv", index=False)
    plot_stroke(summary, out / "stroke_paretic_knee.png")
    print(f"stroke dataset (n={summary['n']}): " +
          ", ".join(f"{k} {v:.2f}" for k, v in summary["mean"].items()))

    results, rows, first = {}, [], {}
    for v in a.variants.split(","):
        ms, falls = [], 0
        for seed in range(a.seeds):
            env = make_env(v, a.seconds)
            tr, fell = record(env, seed)
            falls += fell
            m = assess_trace(tr)
            m["speed_ms"] = float(env.data.qpos[0] / env.data.time)
            m["fell"] = fell
            if v == "biomech":
                m["gate_holds"] = env.rhythm.n_holds
            ms.append(m)
            rows.append({"variant": v, "seed": seed, **m})
            if seed == 0:
                first[v] = tr
        agg = {k: float(np.nanmean([m[k] for m in ms])) for k in ms[0] if k != "fell"}
        agg["falls"] = falls
        results[v] = agg
        print(f"{v}: falls {falls}/{a.seeds}, speed {agg['speed_ms']:.2f}, flight {agg['flight_pct']:.2f} %, "
              f"rebounds/stride {agg['rebounds_per_stride']:.2f}, GRF peak {agg['grf_peak_bw']:.2f}, "
              f"contra toe-off {agg['contra_toe_off_pct']:.1f} %, lead load {agg['lead_load_at_toe_off_bw']:.2f}")
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
    extra = ["| falls | 0 | " + " | ".join(str(results[v]["falls"]) for v in results) + " |",
             "| speed (m/s) | 1.0-1.4 | " + " | ".join(f"{results[v]['speed_ms']:.2f}" for v in results) + " |"]
    table = band_table(results) + "\n" + "\n".join(extra)
    (out / "table.md").write_text(table + "\n")
    (out / "summary.json").write_text(json.dumps({"variants": results, "stroke": {
        k: v for k, v in summary.items() if k != "rows"}}, indent=1))
    print(table)
    if len(first) >= 1:
        plot_trace(first, out / "grf_knee_traces.png")
    return results


if __name__ == "__main__":
    main()
