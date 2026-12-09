"""Step 1 sanity check: play the patient's recorded gait on the biped kinematically
(no physics), so you can confirm the model and joint signs look right before training.

    python experiments/view_reference.py --subject 2            # opens the MuJoCo viewer
    python experiments/view_reference.py --subject 2 --mirror   # symmetric 'healthy mirror' target
    python experiments/view_reference.py --subject 2 --video ref_s2.mp4
    python experiments/view_reference.py --subject 2 --model human --exo   # human body wearing the exo
"""
from __future__ import annotations

import argparse
import time

import mujoco
import numpy as np

from exogait.sim.biped import biped_xml
from exogait.sim.human import human_exo_xml
from exogait.sim.reference import get_reference


def pose(model, data, ref, t, sites):
    phase = (t / ref.stride_time) % 1.0
    data.qpos[:] = 0
    data.qpos[0] = ref.speed * t
    data.qpos[3:] = ref.at_phase(phase)
    mujoco.mj_forward(model, data)
    data.qpos[1] -= min(data.site_xpos[s][2] for s in sites)  # keep the lowest foot on the floor
    mujoco.mj_forward(model, data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", type=int, default=2)
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--strides", type=int, default=4)
    ap.add_argument("--model", choices=["stick", "human"], default="stick")
    ap.add_argument("--exo", action="store_true", help="human model only: show the exoskeleton")
    ap.add_argument("--video", help="save an mp4 instead of opening the viewer (needs imageio[ffmpeg])")
    a = ap.parse_args()

    ref = get_reference(a.subject, mirror=a.mirror)
    xml = human_exo_xml(ref.body, exo=a.exo) if a.model == "human" else biped_xml(ref.body)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    sites = [model.site(f"{s}_{p}").id for s in ("P", "N") for p in ("heel", "toe")]
    print(f"sID {a.subject}: FAC {ref.chars.get('FAC')}, stride {ref.stride_time:.2f} s, "
          f"speed {ref.speed:.2f} m/s, mass {ref.body.mass:.0f} kg, mirrored={ref.mirrored}")
    duration, fps = a.strides * ref.stride_time, 50

    if a.video:
        import imageio
        r = mujoco.Renderer(model, 480, 640)
        frames = []
        for t in np.arange(0, duration, 1 / fps):
            pose(model, data, ref, t, sites)
            r.update_scene(data, camera="side")
            frames.append(r.render())
        imageio.mimsave(a.video, frames, fps=fps)
        print(f"saved {a.video}")
        return

    from mujoco import viewer as mj_viewer
    with mj_viewer.launch_passive(model, data) as v:
        t0 = time.time()
        while v.is_running():
            pose(model, data, ref, (time.time() - t0) % duration, sites)
            v.sync()
            time.sleep(1 / fps)


if __name__ == "__main__":
    main()
