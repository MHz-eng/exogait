"""Records a simulated walk at the physics rate (1 kHz) in the form assess_trace needs.

    rec = TraceRecorder(env)      # hooks into env.substep_hook
    env.reset(seed=0); ... env.step(a) until done ...
    metrics = assess_trace(rec.trace())

Works for any controller, in 2D and 3D. Costs a few microseconds per physics step.
"""
from __future__ import annotations

import math

import numpy as np

G = 9.81


class TraceRecorder:
    def __init__(self, env, attach: bool = True):
        self.env = env = getattr(env, "unwrapped", env)
        self.heels = [env.model.site(f"{leg}_heel").id for leg in ("P", "N")]
        self.clear()
        if attach:
            env.substep_hook = self

    def clear(self) -> None:
        self.t, self.q, self.v, self.load, self.site, self.com, self.tau = [], [], [], [], [], [], []

    def detach(self) -> None:
        """Free the recording and unhook. The recorder and the env refer to each other, so without
        this a long search keeps hundreds of MB of finished walks alive until Python's cycle collector runs."""
        self.clear()
        self.env.substep_hook = None

    def __call__(self, env) -> None:
        d = env.data
        self.t.append(d.time)
        self.q.append(d.qpos.copy())
        self.v.append(d.qvel.copy())
        self.load.append((env.foot_load("P"), env.foot_load("N")))
        self.site.append(d.site_xpos[self.heels])
        self.com.append(d.subtree_com[0].copy())
        self.tau.append(d.actuator_force.copy())

    def trace(self) -> dict:
        env = self.env
        t, q, load = np.array(self.t), np.array(self.q), np.array(self.load)
        site, com, tau = np.array(self.site), np.array(self.com), np.array(self.tau)
        ix, qj = env.ix, env.qj
        pitch = q[:, ix["pitch"]]
        dt = float(np.median(np.diff(t)))
        tr = {"t": t, "x": q[:, ix["x"]], "torso_height": env.h0 + q[:, ix["z"]], "pitch": pitch,
              "com_x": com[:, 0], "com_y": com[:, 1], "com_z": com[:, 2]}
        for i, leg in enumerate(("P", "N")):
            a = 3 * i
            tr[f"load_{leg}"] = load[:, i]
            tr[f"thigh_{leg}"] = q[:, qj[a]] - pitch
            tr[f"knee_{leg}"] = q[:, qj[a + 1]]
            tr[f"ankle_{leg}"] = q[:, qj[a + 2]]
            tr[f"ankle_tau_{leg}"] = -tau[:, a + 2] / env.mass          # plantarflexor +, Nm/kg
            tr[f"heel_vz_{leg}"] = np.gradient(site[:, i, 2], dt)
            tr[f"foot_x_{leg}"] = site[:, i, 0]
            if env.dims == 3:
                tr[f"foot_y_{leg}"] = site[:, i, 1]
                tr[f"hip_abd_{leg}"] = q[:, qj[6 + a]]
                tr[f"hip_rot_{leg}"] = q[:, qj[7 + a]]
        if env.dims == 3:
            leg_len = float(-env.model.body("P_shank").pos[2] - env.model.body("P_foot").pos[2])
            tr.update(roll=q[:, ix["roll"]], yaw=q[:, ix["yaw"]],
                      xcom_y=com[:, 1] + np.gradient(com[:, 1], dt) / math.sqrt(G / (1.1 * leg_len)))
        return tr
