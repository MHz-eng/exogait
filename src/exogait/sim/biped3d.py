"""Generates the 3D biped (MJCF): the 2D 7-link body plus what sideways balance needs.

Same patient scaling, segment lengths, leg masses and sagittal joints as biped.py, so 2D and
3D results can be compared. What is added, and why:

Root      6 free degrees of freedom: slides x, z, y, then hinges yaw, roll, pitch (heading
          first, so roll and pitch are always measured relative to where the body faces).
          Hinges instead of a quaternion keep every coordinate a plain angle; the only
          singular pose is lying on the side (roll 90 deg), long after a fall is declared.
Hip       flexion, then abduction, then rotation: the ISB / Vicon Plug-in Gait order, so the
          angles compare directly with the stroke and able-bodied datasets. Abduction places
          the foot sideways and holds the pelvis level over the stance leg (gluteus medius),
          the two main ways people balance sideways. Rotation controls heading: without it the
          planted foot and the pelvis would have to turn together.
Ankle     dorsiflexion plus inversion (subtalar), which moves the centre of pressure across the
          foot's width: the third, smaller, sideways balance mechanism.
Knee      stays a hinge; its sideways motion in healthy gait is only a few degrees.
Hips      0.10 x height apart (about 17 cm between hip joint centres; Bell et al. 1990). The
          2D model used the 0.191 x height body width, which has no effect in a plane but in
          3D would force a 33 cm wide stance.
Arms      two hanging arm masses (Winter 2009: 5 % of body mass each) at shoulder width,
          fixed to the torso. They give the trunk a realistic resistance to turning (a slim
          capsule has about half of it). Total body mass is unchanged.
Feet      a box for shape and mass; the ground contact is four spheres (inner and outer heel,
          inner and outer toe). Spheres are fast and steady on uneven ground. The support area
          is 0.055 x height wide (Drillis & Contini 1966), about 9 cm; the MATLAB code used 8 cm.
          A touch sensor under each sole gives the foot load (N) without looping over contacts.
Legs      shanks and feet collide with the other leg, so the legs cannot pass through each other.

Not modelled: a waist joint (pelvis and trunk are one body, so pelvic drop and trunk lean are
the same angle), a toe joint, and the obliquity of the subtalar axis.

Joint signs (the same meaning on both legs, so mirroring a pose = swapping the P and N blocks,
no sign changes in the legs; only y, yaw and roll of the root flip):
  hip +flexion, hip_abd +away from the midline, hip_rot +toes inward (internal rotation),
  knee +flexion, ankle +dorsiflexion, ankle_inv +inversion (sole towards the midline).
World: x forward, y left, z up. P is the leg on the +y (left) side, N on the -y side.
Root signs: yaw + turns left, roll + leans right (towards -y), pitch + leans forward.

Actuators (12): P hip, knee, ankle, N hip, knee, ankle (the 2D order), then P hip_abd, hip_rot,
ankle_inv, N hip_abd, hip_rot, ankle_inv. All are position servos with torque limits.
Contacts use MuJoCo's default pyramidal friction cone.
"""
from __future__ import annotations

from ..anthropometrics import MASS_FRACTION, BodyModel
from .config import (DAMPING, DAMPING_3D, FRICTION, INTEGRATOR, JOINT_RANGE, JOINT_RANGE_3D, KP, KP_3D,
                     PHYSICS_TIMESTEP, REFERENCE_MASS, TORQUE_LIMIT, TORQUE_LIMIT_3D)

HIP_SPACING = 0.10       # distance between the hip joint centres / height
FOOT_WIDTH = 0.055       # foot breadth / height
SHOULDER_HALF = 0.129    # shoulder half-width / height (Winter 2009)
ARM_MASS = 0.05          # one arm / body mass (Winter 2009)
CONTACT_RADIUS = 0.02    # m, foot contact spheres
ARMATURE = 0.01          # kg m2 added to each leg joint: numerical stability of the light foot
SAGITTAL = ("hip", "knee", "ankle")
LATERAL = ("hip_abd", "hip_rot", "ankle_inv")
FRICTION_STR = " ".join(f"{f:g}" for f in FRICTION)


def biped3d_xml(body: BodyModel, timestep: float = PHYSICS_TIMESTEP, name: str = "patient_biped_3d",
                extra_asset: str = "", extra_worldbody: str = "", ground: bool = True) -> str:
    """MJCF text of the 3D biped. extra_asset / extra_worldbody are pasted into those sections
    (terrain); ground=False leaves out the flat floor so the terrain can supply its own."""
    H, M = body.height, body.mass
    thigh, shank, foot = body.thigh_length, body.shank_length, body.foot_length
    ankle_h, heel_back = 0.039 * H, 0.25 * foot
    torso_len = 0.288 * H
    hip_h = thigh + shank + ankle_h
    scale = M / REFERENCE_MASS
    m_leg = {k: MASS_FRACTION[k] * M for k in ("thigh", "shank", "foot")}
    m_arm = ARM_MASS * M
    m_torso = M - 2 * sum(m_leg.values()) - 2 * m_arm
    r_thigh, r_shank, r_torso = 0.045 * H / 1.7, 0.040 * H / 1.7, 0.10 * H / 1.7
    y_hip, half_w = HIP_SPACING * H / 2, FOOT_WIDTH * H / 2
    arm_len, sh_y = 0.186 * H + 0.146 * H, SHOULDER_HALF * H
    rng, damp = {**JOINT_RANGE, **JOINT_RANGE_3D}, {**DAMPING, **DAMPING_3D}
    kp, lim = {**KP, **KP_3D}, {**TORQUE_LIMIT, **TORQUE_LIMIT_3D}

    def leg(side: str, rgba: str) -> str:
        s = 1 if side == "P" else -1            # P is the left (+y) leg
        axes = {"hip": "0 -1 0", "hip_abd": f"{s} 0 0", "hip_rot": f"0 0 {-s}",
                "knee": "0 1 0", "ankle": "0 -1 0", "ankle_inv": f"{-s} 0 0"}

        def joint(n: str) -> str:
            return (f'<joint name="{side}_{n}" axis="{axes[n]}" range="{rng[n][0]} {rng[n][1]}" '
                    f'damping="{damp[n]}" armature="{ARMATURE}"/>')
        # leg-to-leg collision: P geoms have contype 2, N geoms accept type 2
        cross = 'contype="2" conaffinity="0"' if side == "P" else 'contype="0" conaffinity="2"'
        r = CONTACT_RADIUS
        x_heel, x_toe = -heel_back + r, foot - heel_back - r
        spheres = "".join(f"""
            <geom name="{side}_{part}_{edge}" type="sphere" pos="{x:.4f} {y:.4f} {-ankle_h + r:.4f}" size="{r}" mass="0" rgba="{rgba}" contype="1" conaffinity="0" friction="{FRICTION_STR}"/>"""
                          for part, x in (("heel", x_heel), ("toe", x_toe))
                          for edge, y in (("in", -s * (half_w - r / 2)), ("out", s * (half_w - r / 2))))
        return f"""
      <body name="{side}_thigh" pos="0 {s * y_hip:.4f} 0">
        {joint('hip')}
        {joint('hip_abd')}
        {joint('hip_rot')}
        <geom name="{side}_thigh" type="capsule" fromto="0 0 0 0 0 {-thigh:.4f}" size="{r_thigh:.4f}" mass="{m_leg['thigh']:.3f}" rgba="{rgba}" contype="0" conaffinity="0"/>
        <body name="{side}_shank" pos="0 0 {-thigh:.4f}">
          {joint('knee')}
          <geom name="{side}_shank" type="capsule" fromto="0 0 0 0 0 {-shank:.4f}" size="{r_shank:.4f}" mass="{m_leg['shank']:.3f}" rgba="{rgba}" {cross}/>
          <body name="{side}_foot" pos="0 0 {-shank:.4f}">
            {joint('ankle')}
            {joint('ankle_inv')}
            <geom name="{side}_foot" type="box" pos="{(foot / 2 - heel_back):.4f} 0 {-ankle_h / 2:.4f}" size="{foot / 2:.4f} {half_w:.4f} {ankle_h / 2 - 0.004:.4f}" mass="{m_leg['foot']:.3f}" rgba="{rgba}" contype="0" conaffinity="0"/>
            <geom name="{side}_foot_core" type="capsule" fromto="{-heel_back + 0.03:.4f} 0 {-ankle_h / 2:.4f} {foot - heel_back - 0.03:.4f} 0 {-ankle_h / 2:.4f}" size="0.03" mass="0" rgba="0 0 0 0" {cross}/>{spheres}
            <site name="{side}_sole" type="box" pos="{(foot / 2 - heel_back):.4f} 0 {-ankle_h:.4f}" size="{foot / 2 + 0.01:.4f} {half_w + 0.01:.4f} 0.015" rgba="0 0 0 0"/>
            <site name="{side}_heel" pos="{-heel_back:.4f} 0 {-ankle_h:.4f}" size="0.01"/>
            <site name="{side}_toe" pos="{(foot - heel_back):.4f} 0 {-ankle_h:.4f}" size="0.01"/>
          </body>
        </body>
      </body>"""

    def arm(s: int) -> str:
        z = torso_len - 0.02
        return f"""
      <geom name="{'P' if s > 0 else 'N'}_arm" type="capsule" fromto="0 {s * sh_y:.4f} {z:.4f} 0.03 {s * sh_y:.4f} {z - arm_len:.4f}" size="0.035" mass="{m_arm:.3f}" rgba=".6 .6 .7 1" contype="0" conaffinity="0"/>"""

    actuators = "\n".join(
        f'    <position name="{s}_{jn}" joint="{s}_{jn}" kp="{kp[jn] * scale:.1f}" '
        f'forcerange="{-lim[jn] * scale:.1f} {lim[jn] * scale:.1f}" '
        f'ctrlrange="{rng[jn][0] * 3.14159 / 180:.3f} {rng[jn][1] * 3.14159 / 180:.3f}"/>'
        for group in (SAGITTAL, LATERAL) for s in ("P", "N") for jn in group)
    floor = "" if not ground else (
        f'<geom name="floor" type="plane" size="200 200 0.1" material="grid" contype="0" conaffinity="1" '
        f'condim="3" friction="{FRICTION_STR}"/>')

    return f"""<mujoco model="{name}">
  <compiler angle="degree" inertiafromgeom="true"/>
  <option timestep="{timestep}" integrator="{INTEGRATOR}"/>
  <visual><global offwidth="1920" offheight="1080"/></visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1=".85 .85 .85" rgb2=".7 .7 .7" width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="200 200" texuniform="true"/>
    {extra_asset}
  </asset>
  <worldbody>
    <light pos="0 -3 4" dir="0 1 -1" directional="true"/>
    {floor}
    {extra_worldbody}
    <body name="torso" pos="0 0 {hip_h:.4f}">
      <camera name="side" mode="trackcom" pos="0 -3.5 0.2" xyaxes="1 0 0 0 0 1"/>
      <camera name="wide" mode="trackcom" pos="0 -7.5 0.5" xyaxes="1 0 0 0 0 1" fovy="50"/>
      <camera name="front3q" mode="trackcom" pos="2.6 -2.6 0.4" xyaxes="0.707 0.707 0 -0.10 0.10 0.99"/>
      <joint name="rootx" type="slide" axis="1 0 0" damping="0"/>
      <joint name="rootz" type="slide" axis="0 0 1" damping="0"/>
      <joint name="rooty_pos" type="slide" axis="0 1 0" damping="0"/>
      <joint name="rootyaw" type="hinge" axis="0 0 1" damping="0"/>
      <joint name="rootroll" type="hinge" axis="1 0 0" damping="0"/>
      <joint name="rooty" type="hinge" axis="0 1 0" damping="0"/>
      <geom name="torso" type="capsule" fromto="0 0 {r_torso:.4f} 0 0 {torso_len:.4f}" size="{r_torso:.4f}" mass="{m_torso:.3f}" rgba=".6 .6 .7 1" contype="1" conaffinity="0"/>
      <geom name="pelvis" type="capsule" fromto="0 {-y_hip:.4f} 0 0 {y_hip:.4f} 0" size="0.05" mass="0" rgba=".5 .5 .6 1" contype="0" conaffinity="0"/>{arm(1)}{arm(-1)}
      <site name="torso_imu" pos="0 0 0" size="0.01"/>
{leg("P", ".85 .25 .25 1")}
{leg("N", ".25 .4 .85 1")}
    </body>
  </worldbody>
  <actuator>
{actuators}
  </actuator>
  <sensor>
    <touch name="P_load" site="P_sole"/>
    <touch name="N_load" site="N_sole"/>
  </sensor>
</mujoco>
"""
