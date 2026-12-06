"""Human-shaped, patient-scaled body with an optional lower-limb exoskeleton.

How this relates to biped.py
----------------------------
The *physics* skeleton is identical to the 7-link biped: the same bodies,
joints, masses and contact geoms, so policies and tuning carry over. On top of
that come:

1. Visual-only geoms (pelvis, chest, head, arms, shaped limbs, shoes). They have
   no collision and negligible mass, so they change how it looks, not how it moves.
   The arms are rigid (fixed to the torso), because the model is planar.

2. An exoskeleton on the paretic leg (exo=True):
   - rigid parts with real mass: hip motor and pelvis belt, thigh strut and cuff,
     knee motor, shank strut and cuff, ankle motor and foot plate (about 5.4 kg in total);
   - three torque motors (exo_hip, exo_knee, exo_ankle) acting on the paretic
     joints *in parallel* with the human's own joint actuators. This is the key
     modelling idea: total joint torque = human torque + exo torque, so we can
     measure how much each contributes.

3. Paretic weakness: paretic_strength scales the torque limit of the human's
   paretic-side actuators (1.0 = normal, 0.5 = half strength), standing in for
   stroke-related muscle weakness.

Actuator order: P_hip, P_knee, P_ankle, N_hip, N_knee, N_ankle (human servos),
then exo_hip, exo_knee, exo_ankle (if exo=True). Exo ctrl is in [-1, 1] and is
multiplied by EXO_PEAK_TORQUE (the motor's gear).
"""
from __future__ import annotations

from ..anthropometrics import MASS_FRACTION, BodyModel
from .biped import FRICTION_STR
from .config import (DAMPING, EXO_MASS, EXO_PEAK_TORQUE, INTEGRATOR,  # noqa: F401 (re-exported)
                     JOINT_RANGE, KP, PHYSICS_TIMESTEP, REFERENCE_MASS, TORQUE_LIMIT)

SKIN, SHIRT, TROUSERS = ".87 .72 .60 1", ".25 .45 .65 1", ".22 .24 .30 1"
SHOE, EXO_FRAME, EXO_MOTOR, EXO_STRAP = ".12 .12 .12 1", ".75 .77 .80 1", ".95 .55 .10 1", ".10 .10 .12 .9"
VIS = 'contype="0" conaffinity="0" mass="0.0001"'   # visual only


def human_exo_xml(body: BodyModel, exo: bool = True, paretic_strength: float = 1.0,
                  timestep: float = PHYSICS_TIMESTEP, name: str = "patient_human_exo") -> str:
    H, M = body.height, body.mass
    s = H / 1.75
    thigh, shank, foot = body.thigh_length, body.shank_length, body.foot_length
    ankle_h, heel_back = 0.039 * H, 0.25 * foot
    torso_len = 0.288 * H
    hip_h = thigh + shank + ankle_h
    scale = M / REFERENCE_MASS
    m_leg = {k: MASS_FRACTION[k] * M for k in ("thigh", "shank", "foot")}
    m_torso = M - 2 * sum(m_leg.values())
    r_thigh, r_shank, r_torso = 0.06 * H / 1.7, 0.045 * H / 1.7, 0.10 * H / 1.7
    y_off = body.pelvis_width / 2
    sh_y = 0.20 * s                   # shoulder half-width
    upper_arm, forearm = 0.186 * H, 0.146 * H

    def exo_parts(part: str, lat: float) -> str:
        """Exo geoms attached to the paretic leg's bodies; lat = lateral y offset."""
        if not exo:
            return ""
        X = f'contype="0" conaffinity="0"'
        if part == "thigh":
            return f"""
        <geom name="exo_thigh_strut" type="box" pos="0 {lat:.4f} {-thigh / 2:.4f}" size="0.012 0.008 {thigh / 2 - 0.05:.4f}" mass="{EXO_MASS['thigh'] * 0.6:.3f}" rgba="{EXO_FRAME}" {X}/>
        <geom name="exo_thigh_cuff" type="cylinder" pos="0 0 {-thigh * 0.55:.4f}" size="{r_thigh + 0.015:.4f} 0.035" mass="{EXO_MASS['thigh'] * 0.4:.3f}" rgba="{EXO_STRAP}" {X}/>"""
        if part == "shank":
            return f"""
        <geom name="exo_knee_motor" type="cylinder" pos="0 {lat:.4f} 0" zaxis="0 1 0" size="{0.045 * s:.4f} 0.025" mass="{EXO_MASS['knee_unit']:.3f}" rgba="{EXO_MOTOR}" {X}/>
        <geom name="exo_shank_strut" type="box" pos="0 {lat:.4f} {-shank / 2:.4f}" size="0.012 0.008 {shank / 2 - 0.05:.4f}" mass="{EXO_MASS['shank'] * 0.6:.3f}" rgba="{EXO_FRAME}" {X}/>
        <geom name="exo_shank_cuff" type="cylinder" pos="0 0 {-shank * 0.45:.4f}" size="{r_shank + 0.015:.4f} 0.03" mass="{EXO_MASS['shank'] * 0.4:.3f}" rgba="{EXO_STRAP}" {X}/>"""
        if part == "foot":
            return f"""
            <geom name="exo_ankle_motor" type="cylinder" pos="0 {lat:.4f} 0" zaxis="0 1 0" size="{0.04 * s:.4f} 0.022" mass="{EXO_MASS['ankle_unit']:.3f}" rgba="{EXO_MOTOR}" {X}/>
            <geom name="exo_foot_plate" type="box" pos="{(foot / 2 - heel_back):.4f} 0 {-ankle_h + 0.012:.4f}" size="{foot / 2 - 0.01:.4f} 0.05 0.004" mass="{EXO_MASS['foot_plate']:.3f}" rgba="{EXO_FRAME}" {X}/>"""
        if part == "pelvis":
            return f"""
      <geom name="exo_belt" type="box" pos="0 0 {0.04 * s:.4f}" size="{0.10 * s:.4f} {y_off + 0.07:.4f} 0.03" mass="{EXO_MASS['hip_unit'] * 0.4:.3f}" rgba="{EXO_STRAP}" {X}/>
      <geom name="exo_hip_motor" type="cylinder" pos="0 {lat:.4f} 0" zaxis="0 1 0" size="{0.055 * s:.4f} 0.03" mass="{EXO_MASS['hip_unit'] * 0.6:.3f}" rgba="{EXO_MOTOR}" {X}/>"""
        return ""

    def leg(side: str, y: float) -> str:
        j = lambda n: f"{side}_{n}"
        lat = (1 if y > 0 else -1) * (r_thigh + 0.035)   # outside of this leg
        is_exo = side == "P"
        return f"""
      <body name="{j('thigh')}" pos="0 {y:.4f} 0">
        <joint name="{j('hip')}" axis="0 -1 0" range="{JOINT_RANGE['hip'][0]} {JOINT_RANGE['hip'][1]}" damping="{DAMPING['hip']}"/>
        <geom name="{j('thigh')}" type="capsule" fromto="0 0 0 0 0 {-thigh:.4f}" size="{r_thigh:.4f}" mass="{m_leg['thigh']:.3f}" rgba="0 0 0 0" class="leg"/>
        <geom type="ellipsoid" pos="0 0 {-thigh * 0.45:.4f}" size="{0.075 * s:.4f} {0.075 * s:.4f} {thigh * 0.55:.4f}" rgba="{TROUSERS}" {VIS}/>{exo_parts('thigh', lat) if is_exo else ''}
        <body name="{j('shank')}" pos="0 0 {-thigh:.4f}">
          <joint name="{j('knee')}" axis="0 1 0" range="{JOINT_RANGE['knee'][0]} {JOINT_RANGE['knee'][1]}" damping="{DAMPING['knee']}"/>
          <geom name="{j('shank')}" type="capsule" fromto="0 0 0 0 0 {-shank:.4f}" size="{r_shank:.4f}" mass="{m_leg['shank']:.3f}" rgba="0 0 0 0" class="leg"/>
          <geom type="sphere" size="{0.055 * s:.4f}" rgba="{TROUSERS}" {VIS}/>
          <geom type="ellipsoid" pos="-0.01 0 {-shank * 0.42:.4f}" size="{0.055 * s:.4f} {0.055 * s:.4f} {shank * 0.5:.4f}" rgba="{TROUSERS}" {VIS}/>{exo_parts('shank', lat) if is_exo else ''}
          <body name="{j('foot')}" pos="0 0 {-shank:.4f}">
            <joint name="{j('ankle')}" axis="0 -1 0" range="{JOINT_RANGE['ankle'][0]} {JOINT_RANGE['ankle'][1]}" damping="{DAMPING['ankle']}"/>
            <geom name="{j('foot')}" type="box" pos="{(foot / 2 - heel_back):.4f} 0 {-ankle_h / 2:.4f}" size="{foot / 2:.4f} 0.045 {ankle_h / 2:.4f}" mass="{m_leg['foot']:.3f}" rgba="0 0 0 0" class="leg" friction="{FRICTION_STR}"/>
            <geom type="ellipsoid" pos="{(foot / 2 - heel_back):.4f} 0 {-ankle_h * 0.55:.4f}" size="{foot * 0.55:.4f} 0.05 {ankle_h * 0.6:.4f}" rgba="{SHOE}" {VIS}/>{exo_parts('foot', lat) if is_exo else ''}
            <site name="{j('heel')}" pos="{-heel_back:.4f} 0 {-ankle_h:.4f}" size="0.01"/>
            <site name="{j('toe')}" pos="{(foot - heel_back):.4f} 0 {-ankle_h:.4f}" size="0.01"/>
          </body>
        </body>
      </body>"""

    def arm(side: float) -> str:
        y = side * sh_y
        return f"""
      <geom type="capsule" fromto="0 {y:.4f} {0.27 * H:.4f} 0.02 {y:.4f} {0.27 * H - upper_arm:.4f}" size="{0.038 * s:.4f}" rgba="{SHIRT}" {VIS}/>
      <geom type="capsule" fromto="0.02 {y:.4f} {0.27 * H - upper_arm:.4f} 0.07 {y:.4f} {0.27 * H - upper_arm - forearm:.4f}" size="{0.032 * s:.4f}" rgba="{SKIN}" {VIS}/>
      <geom type="sphere" pos="0.075 {y:.4f} {0.27 * H - upper_arm - forearm - 0.04:.4f}" size="{0.04 * s:.4f}" rgba="{SKIN}" {VIS}/>"""

    strength = {"P": paretic_strength, "N": 1.0}
    human_act = "\n".join(
        f'    <position name="{sd}_{jn}" joint="{sd}_{jn}" kp="{KP[jn] * scale:.1f}" '
        f'forcerange="{-TORQUE_LIMIT[jn] * scale * strength[sd]:.1f} {TORQUE_LIMIT[jn] * scale * strength[sd]:.1f}" '
        f'ctrlrange="{JOINT_RANGE[jn][0] * 3.14159 / 180:.3f} {JOINT_RANGE[jn][1] * 3.14159 / 180:.3f}"/>'
        for sd in ("P", "N") for jn in ("hip", "knee", "ankle"))
    exo_act = "" if not exo else "\n" + "\n".join(
        f'    <motor name="exo_{jn}" joint="P_{jn}" gear="{EXO_PEAK_TORQUE[jn]:.1f}" ctrlrange="-1 1"/>'
        for jn in ("hip", "knee", "ankle"))
    lat_p = r_thigh + 0.035

    return f"""<mujoco model="{name}">
  <compiler angle="degree" inertiafromgeom="true"/>
  <option timestep="{timestep}" integrator="{INTEGRATOR}"/>
  <default>
    <default class="leg">
      <geom contype="1" conaffinity="0" condim="3"/>
    </default>
  </default>
  <visual><global offwidth="1920" offheight="1080"/><headlight ambient=".35 .35 .35"/></visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1=".85 .85 .85" rgb2=".7 .7 .7" width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="40 40" texuniform="true"/>
    <texture name="sky" type="skybox" builtin="gradient" rgb1=".55 .7 .85" rgb2=".95 .95 .97" width="256" height="256"/>
  </asset>
  <worldbody>
    <light pos="0 -3 4" dir="0 1 -1"/>
    <geom name="floor" type="plane" size="200 2 0.1" material="grid" contype="0" conaffinity="1" condim="3" friction="{FRICTION_STR}"/>
    <body name="torso" pos="0 0 {hip_h:.4f}">
      <camera name="side" mode="trackcom" pos="0 -3.2 0.1" xyaxes="1 0 0 0 0 1"/>
      <camera name="wide" mode="trackcom" pos="0 -7.5 0.5" xyaxes="1 0 0 0 0 1" fovy="50"/>
      <camera name="front3q" mode="trackcom" pos="2.2 -2.2 0.4" xyaxes="0.707 0.707 0 -0.15 0.15 0.98"/>
      <joint name="rootx" type="slide" axis="1 0 0" damping="0"/>
      <joint name="rootz" type="slide" axis="0 0 1" damping="0"/>
      <joint name="rooty" type="hinge" axis="0 1 0" damping="0"/>
      <geom name="torso" type="capsule" fromto="0 0 {r_torso:.4f} 0 0 {torso_len:.4f}" size="{r_torso:.4f}" mass="{m_torso:.3f}" rgba="0 0 0 0" contype="1" conaffinity="0"/>
      <site name="torso_imu" pos="0 0 0" size="0.01"/>
      <geom type="ellipsoid" pos="0 0 {0.03 * s:.4f}" size="{0.10 * s:.4f} {y_off + 0.06:.4f} {0.09 * s:.4f}" rgba="{TROUSERS}" {VIS}/>
      <geom type="ellipsoid" pos="0 0 {0.16 * H:.4f}" size="{0.10 * s:.4f} {0.15 * s:.4f} {0.12 * H:.4f}" rgba="{SHIRT}" {VIS}/>
      <geom type="ellipsoid" pos="0 0 {0.245 * H:.4f}" size="{0.11 * s:.4f} {sh_y:.4f} {0.06 * H:.4f}" rgba="{SHIRT}" {VIS}/>
      <geom type="capsule" fromto="0 0 {0.29 * H:.4f} 0.01 0 {0.33 * H:.4f}" size="{0.04 * s:.4f}" rgba="{SKIN}" {VIS}/>
      <geom type="ellipsoid" pos="0.015 0 {0.38 * H:.4f}" size="{0.085 * s:.4f} {0.075 * s:.4f} {0.105 * s:.4f}" rgba="{SKIN}" {VIS}/>{arm(1)}{arm(-1)}{exo_parts('pelvis', y_off + lat_p)}
{leg("P", y_off)}
{leg("N", -y_off)}
    </body>
  </worldbody>
  <actuator>
{human_act}{exo_act}
  </actuator>
</mujoco>
"""
