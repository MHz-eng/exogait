"""Watch a 3D controller on any terrain, live in the MuJoCo viewer or as a video or a strip of pictures.

    python experiments/walk3d_view.py results/phase3/policy3d_terrain --terrain mixed --difficulty 1 --live
    python experiments/walk3d_view.py results/phase3/policy3d_terrain --terrain slope --video walk.mp4

The controller is a run folder or module:function, as in walk3d_eval.py.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path


def main():
    from exogait.terrain import KINDS, make_course
    from exogait.terrain.suite import TEST_SEED0
    from walk3d_eval import START_SEED, _controller
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("controller")
    ap.add_argument("--terrain", choices=KINDS, default="mixed")
    ap.add_argument("--difficulty", type=float, default=1.0)
    ap.add_argument("--course", type=int, default=0, help="number of the test course")
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--camera", choices=["side", "wide", "front3q"], default="front3q")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--video", type=Path)
    ap.add_argument("--strip", type=Path, help="save 6 pictures side by side, 2 s apart")
    a = ap.parse_args()

    pictures = a.video or a.strip
    size = (720, 1280) if a.video else (420, 420)
    ctl = _controller(a.controller)
    env = ctl.make_env(seconds=a.seconds, terrain="flat" if a.terrain == "flat" else "mixed", camera=a.camera,
                       render_size=size, render_mode="rgb_array" if pictures else "human" if a.live else None)
    frames = []
    for ep in range(a.episodes):
        course = make_course(a.terrain, a.difficulty, TEST_SEED0 + a.course + ep)
        obs, _ = env.reset(seed=START_SEED + ep, options={"course": course})
        while True:
            t0 = time.time()
            obs, _, term, trunc, info = env.step(ctl.act(obs))
            if a.video or (a.strip and env.steps % 100 == 50):
                frames.append(env.render())
            elif a.live:
                time.sleep(max(0.0, env.dt - (time.time() - t0)))
            if term or trunc:
                break
        print(f"{a.terrain}, difficulty {a.difficulty:g}, course {a.course + ep}: "
              f"{'FELL' if term else 'no fall'}, {info['x']:.1f} m in {info['t']:.1f} s")
    if a.video:
        import imageio
        a.video.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(a.video, frames, fps=int(round(1 / env.dt)))
        print(f"saved {a.video}")
    if a.strip:
        import imageio.v3 as iio
        import numpy as np
        iio.imwrite(a.strip, np.hstack(frames[:6]))
        print(f"saved {a.strip}")
    env.close()


if __name__ == "__main__":
    main()
