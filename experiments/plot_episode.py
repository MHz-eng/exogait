"""Plot one logged episode: joint angles vs reference, torques, GRF, and work.

    python experiments/plot_episode.py logs/<name>/episode_0000.csv
    python experiments/plot_episode.py logs/<name>/episode_0000.csv --out fig.png

Saves a PNG next to the CSV (or to --out) and prints the episode summary.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

JOINTS = ("hip", "knee", "ankle")
COL = {"P": "#c0392b", "N": "#2c6fbb"}


def plot_episode(csv: str | Path, out: str | Path | None = None) -> Path:
    csv = Path(csv)
    df = pd.read_csv(csv)
    out = Path(out) if out else csv.with_suffix(".png")
    t = df.t - df.t.iloc[0]
    fig, ax = plt.subplots(4, 3, figsize=(13, 11), sharex=True)

    for c, j in enumerate(JOINTS):
        a = ax[0, c]
        for leg in ("P", "N"):
            k = f"{leg}_{j}"
            a.plot(t, df[f"q_{k}_deg"], color=COL[leg], lw=1.4, label=f"{'paretic' if leg == 'P' else 'non-paretic'}")
            a.plot(t, df[f"qref_{k}_deg"], color=COL[leg], lw=0.9, ls="--", alpha=0.7, label=f"{leg} reference")
        a.set_title(f"{j.capitalize()} angle (deg)")
        b = ax[1, c]
        for leg in ("P", "N"):
            b.plot(t, df[f"tau_{leg}_{j}_Nm"], color=COL[leg], lw=1.2, label=f"human {leg}")
        if df[f"exo_{j}_Nm"].abs().max() > 0:
            b.plot(t, df[f"exo_{j}_Nm"], color="#e67e22", lw=1.2, label="exo (P)")
        b.set_title(f"{j.capitalize()} torque (Nm)")
    ax[0, 0].legend(fontsize=7, ncol=2)
    ax[1, 0].legend(fontsize=7)

    bw = df.mass_kg.iloc[0] * 9.81
    for leg in ("P", "N"):
        ax[2, 0].plot(t, df[f"grf_{leg}_z_N"] / bw, color=COL[leg], lw=1.2, label=leg)
        ax[2, 1].plot(t, df[f"grf_{leg}_x_N"] / bw, color=COL[leg], lw=1.2, label=leg)
    ax[2, 0].set_title("Vertical GRF (body weights)")
    ax[2, 1].set_title("Fore-aft GRF (body weights)")
    ax[2, 0].legend(fontsize=7)
    ax[2, 2].plot(t, df.work_human_J.cumsum(), color="k", label="human")
    ax[2, 2].plot(t, df.work_exo_J.cumsum(), color="#e67e22", label="exo")
    ax[2, 2].set_title("Cumulative positive work (J)")
    ax[2, 2].legend(fontsize=7)

    ax[3, 0].plot(t, df.vx, color="k")
    ax[3, 0].set_title("Forward speed (m/s)")
    ax[3, 1].plot(t, df.torso_height, color="k")
    ax[3, 1].set_title("Hip height (m)")
    ax[3, 2].plot(t, df.pitch * 57.2958, color="k")
    ax[3, 2].set_title("Torso pitch (deg)")
    for a in ax[3]:
        a.set_xlabel("time (s)")
    for a in ax.ravel():
        a.grid(alpha=0.3)

    fell = "fell" if df.fell.iloc[-1] else "no fall"
    fig.suptitle(f"{csv.parent.name} / {csv.stem}: {t.iloc[-1]:.1f} s, "
                 f"{df.x.iloc[-1] - df.x.iloc[0]:.2f} m, {fell}")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    out = plot_episode(a.csv, a.out)
    summary = a.csv.parent / "summary.csv"
    if summary.exists():
        s = pd.read_csv(summary)
        ep = int(a.csv.stem.split("_")[-1])
        row = s[s.episode == ep]
        if not row.empty:
            print(row.T.to_string(header=False))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
