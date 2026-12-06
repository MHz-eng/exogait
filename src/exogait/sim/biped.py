"""Generates a planar 7-link biped (MJCF) scaled to a patient.

Links: torso (head-arms-trunk), and per leg a thigh, shank and foot, which is
the same 7-link sagittal model as the dissertation. The root has 3 planar DOF
(x slide, z slide, pitch hinge), like dm_control's walker. Masses use the
Winter (2009) fractions from anthropometrics.py; lengths use the MATLAB ratios.

Joint sign convention (matches reference.py): hip flexion +, knee flexion +,
ankle dorsiflexion +.

Actuators are position servos (PD), one per joint, so a policy outputs joint
angle targets. Gains scale with body mass.
"""
from __future__ import annotations

from ..anthropometrics import MASS_FRACTION, BodyModel
from .config import (DAMPING, FRICTION, INTEGRATOR, JOINT_RANGE, KP,  # noqa: F401 (re-exported)
                     PHYSICS_TIMESTEP, REFERENCE_MASS, TORQUE_LIMIT)

LEG_NAMES = ("P", "N")
FRICTION_STR = " ".join(f"{f:g}" for f in FRICTION)


def biped_xml(body: BodyModel, timestep: float = PHYSICS_TIMESTEP, name: str = "patient_biped") -> str:
    H, M = body.height, body.mass
    thigh, shank = body.thigh_length, body.shank_length
    foot = body.foot_length
    ankle_h = 0.039 * H           # ankle height above the sole
    heel_back = 0.25 * foot       # heel behind the ankle
    torso_len = 0.288 * H         # hip to shoulder
    hip_h = thigh + shank + ankle_h
    scale = M / REFERENCE_MASS

    m_leg = {k: MASS_FRACTION[k] * M for k in ("thigh", "shank", "foot")}
    m_torso = M - 2 * sum(m_leg.values())  # HAT, about 67.8 % as in the report
    r_thigh, r_shank, r_torso = 0.06 * H / 1.7, 0.045 * H / 1.7, 0.10 * H / 1.7
    y_off = body.pelvis_width / 2

    def leg(side: str, y: float, rgba: str) -> str:
        j = lambda n: f"{side}_{n}"
        return f"""
      <body name="{j('thigh')}" pos="0 {y:.4f} 0">
        <joint name="{j('hip')}" axis="0 -1 0" range="{JOINT_RANGE['hip'][0]} {JOINT_RANGE['hip'][1]}" damping="{DAMPING['hip']}"/>
        <geom name="{j('thigh')}" type="capsule" fromto="0 0 0 0 0 {-thigh:.4f}" size="{r_thigh:.4f}" mass="{m_leg['thigh']:.3f}" rgba="{rgba}" class="leg"/>
        <body name="{j('shank')}" pos="0 0 {-thigh:.4f}">
          <joint name="{j('knee')}" axis="0 1 0" range="{JOINT_RANGE['knee'][0]} {JOINT_RANGE['knee'][1]}" damping="{DAMPING['knee']}"/>
          <geom name="{j('shank')}" type="capsule" fromto="0 0 0 0 0 {-shank:.4f}" size="{r_shank:.4f}" mass="{m_leg['shank']:.3f}" rgba="{rgba}" class="leg"/>
          <body name="{j('foot')}" pos="0 0 {-shank:.4f}">
            <joint name="{j('ankle')}" axis="0 -1 0" range="{JOINT_RANGE['ankle'][0]} {JOINT_RANGE['ankle'][1]}" damping="{DAMPING['ankle']}"/>
            <geom name="{j('foot')}" type="box" pos="{(foot / 2 - heel_back):.4f} 0 {-ankle_h / 2:.4f}" size="{foot / 2:.4f} 0.045 {ankle_h / 2:.4f}" mass="{m_leg['foot']:.3f}" rgba="{rgba}" class="leg" friction="{FRICTION_STR}"/>
            <site name="{j('heel')}" pos="{-heel_back:.4f} 0 {-ankle_h:.4f}" size="0.01"/>
            <site name="{j('toe')}" pos="{(foot - heel_back):.4f} 0 {-ankle_h:.4f}" size="0.01"/>
          </body>
        </body>
      </body>"""

    actuators = "\n".join(
        f'    <position name="{s}_{jn}" joint="{s}_{jn}" kp="{KP[jn] * scale:.1f}" '
        f'forcerange="{-TORQUE_LIMIT[jn] * scale:.1f} {TORQUE_LIMIT[jn] * scale:.1f}" '
        f'ctrlrange="{JOINT_RANGE[jn][0] * 3.14159 / 180:.3f} {JOINT_RANGE[jn][1] * 3.14159 / 180:.3f}"/>'
        for s in LEG_NAMES for jn in ("hip", "knee", "ankle"))

    return f"""<mujoco model="{name}">
  <compiler angle="degree" inertiafromgeom="true"/>
  <option timestep="{timestep}" integrator="{INTEGRATOR}"/>
  <default>
    <default class="leg">
      <geom contype="1" conaffinity="0" condim="3"/>
    </default>
  </default>
  <visual><global offwidth="1920" offheight="1080"/></visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1=".85 .85 .85" rgb2=".7 .7 .7" width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="40 40" texuniform="true"/>
  </asset>
  <worldbody>
    <light pos="0 -3 4" dir="0 1 -1"/>
    <geom name="floor" type="plane" size="200 2 0.1" material="grid" contype="0" conaffinity="1" condim="3" friction="{FRICTION_STR}"/>
    <body name="torso" pos="0 0 {hip_h:.4f}">
      <camera name="side" mode="trackcom" pos="0 -3.5 0.2" xyaxes="1 0 0 0 0 1"/>
      <camera name="wide" mode="trackcom" pos="0 -7.5 0.5" xyaxes="1 0 0 0 0 1" fovy="50"/>
      <joint name="rootx" type="slide" axis="1 0 0" damping="0"/>
      <joint name="rootz" type="slide" axis="0 0 1" damping="0"/>
      <joint name="rooty" type="hinge" axis="0 1 0" damping="0"/>
      <geom name="torso" type="capsule" fromto="0 0 {r_torso:.4f} 0 0 {torso_len:.4f}" size="{r_torso:.4f}" mass="{m_torso:.3f}" rgba=".6 .6 .7 1" contype="1" conaffinity="0"/>
      <site name="torso_imu" pos="0 0 0" size="0.01"/>
{leg("P", y_off, ".85 .25 .25 1")}
{leg("N", -y_off, ".25 .4 .85 1")}
    </body>
  </worldbody>
  <actuator>
{actuators}
  </actuator>
</mujoco>
"""


def standing_height(body: BodyModel) -> float:
    """Hip height with straight legs: the torso body's initial z."""
    return body.thigh_length + body.shank_length + 0.039 * body.height
