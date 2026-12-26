"""Single source of truth for the simulation's physical settings (Phase 1).

Every number that defines the physics or the control loop lives here, so
experiments in later phases (CPG, RL, hybrid) all run on identical settings and
the report can cite one table.

Timing
------
PHYSICS_TIMESTEP = 1 ms  -> MuJoCo integrates at 1 kHz (matches the 1 kHz
                            solver rate in the dissertation).
CONTROL_HZ       = 50    -> the controller (policy, CPG, or exo PID) updates
                            every 20 physics steps and holds its command in
                            between (zero-order hold). Allowed range 50-100 Hz.

Units: angles in degrees in the joint tables (converted where needed),
torques in Nm, masses in kg, lengths in m.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..terrain.courses import KINDS

# --- timing ---------------------------------------------------------------
PHYSICS_TIMESTEP = 0.001   # s (1 kHz)
CONTROL_HZ = 50            # Hz, must be 50-100 and divide 1 kHz exactly
INTEGRATOR = "implicitfast"

# --- joints: range of motion (deg) ----------------------------------------
# Sign convention: hip flexion +, knee flexion +, ankle dorsiflexion +.
# Ranges cover normal and pathological gait with margin
# (normal walking: hip -20..35, knee 0..65, ankle -20..15).
JOINT_RANGE = {"hip": (-40, 100), "knee": (-5, 120), "ankle": (-45, 30)}

# Passive joint damping (Nm s/rad): soft tissue and joint friction.
DAMPING = {"hip": 5.0, "knee": 5.0, "ankle": 3.0}

# Extra joints of the 3D body (biped3d.py). Signs: abduction +, internal rotation +, inversion +.
# Normal walking stays within about -10..8 deg of abduction, +-10 deg rotation, +-10 deg inversion.
JOINT_RANGE_3D = {"hip_abd": (-25, 40), "hip_rot": (-35, 35), "ankle_inv": (-25, 30)}
DAMPING_3D = {"hip_abd": 5.0, "hip_rot": 2.0, "ankle_inv": 1.5}

# --- human joint actuators (position servos) --------------------------------
# Torque limits are for a 70 kg adult and scale linearly with body mass.
# Healthy peak walking torques are about 1.0-1.5 Nm/kg (hip, knee) and
# 1.5 Nm/kg (ankle push-off); the limits leave headroom for recovery steps.
TORQUE_LIMIT = {"hip": 150.0, "knee": 150.0, "ankle": 100.0}   # Nm at 70 kg
KP = {"hip": 300.0, "knee": 300.0, "ankle": 200.0}             # Nm/rad at 70 kg
# 3D joints: peak walking torques are about 1.0 Nm/kg (hip abductors), 0.2 Nm/kg (hip rotation)
# and 0.2-0.4 Nm/kg (subtalar) (Winter 2009); limits again leave headroom for recovery.
TORQUE_LIMIT_3D = {"hip_abd": 130.0, "hip_rot": 50.0, "ankle_inv": 40.0}
KP_3D = {"hip_abd": 300.0, "hip_rot": 100.0, "ankle_inv": 100.0}
REFERENCE_MASS = 70.0

# --- exoskeleton motors -------------------------------------------------------
# Peak torques typical of powered lower-limb orthoses.
EXO_PEAK_TORQUE = {"hip": 60.0, "knee": 60.0, "ankle": 50.0}   # Nm
EXO_MASS = {"hip_unit": 1.5, "thigh": 1.2, "knee_unit": 1.0, "shank": 0.8,
            "ankle_unit": 0.6, "foot_plate": 0.3}               # kg, 5.4 kg total

# --- contact ------------------------------------------------------------------
# MuJoCo friction triple: sliding, torsional, rolling.
# Sliding 1.0 is a rubber sole on a dry floor (typical 0.8-1.2).
FRICTION = (1.0, 0.02, 0.001)
CONTACT_CONDIM = 3      # 3 = sliding friction with a normal force (no spin)

# --- episode / termination -------------------------------------------------------
EPISODE_SECONDS = 20.0
FALL_HEIGHT_FRACTION = 0.6   # fall if hip height < 60 % of standing hip height
FALL_PITCH_RAD = 0.8         # or torso pitch beyond ~46 deg
FALL_ROLL_RAD = 0.8          # 3D: or torso roll beyond ~46 deg

# "flat", one family with random courses, or the training curriculum (see exogait/terrain/)
TERRAINS = (*KINDS, "train_mix")
CONTROLLER_MODES = ("rl", "rl_only", "cpg", "hybrid")


@dataclass(frozen=True)
class SimConfig:
    """Runtime view of the settings above; pass a modified copy to experiment."""
    timestep: float = PHYSICS_TIMESTEP
    control_hz: int = CONTROL_HZ
    friction: tuple = FRICTION
    episode_seconds: float = EPISODE_SECONDS
    joint_range: dict = field(default_factory=lambda: dict(JOINT_RANGE))
    torque_limit: dict = field(default_factory=lambda: dict(TORQUE_LIMIT))

    def __post_init__(self):
        if not 50 <= self.control_hz <= 100:
            raise ValueError("control_hz must be between 50 and 100")
        n = 1.0 / (self.timestep * self.control_hz)
        if abs(n - round(n)) > 1e-9:
            raise ValueError("control period must be a whole number of physics steps")

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step (20 at 1 kHz / 50 Hz)."""
        return int(round(1.0 / (self.timestep * self.control_hz)))

    @property
    def control_dt(self) -> float:
        return 1.0 / self.control_hz

    @property
    def max_steps(self) -> int:
        return int(round(self.episode_seconds * self.control_hz))

    @property
    def friction_str(self) -> str:
        return " ".join(f"{f:g}" for f in self.friction)


DEFAULT = SimConfig()


def config_table() -> str:
    """Markdown table of every setting, for the README or a report appendix."""
    rows = [("Physics timestep", f"{PHYSICS_TIMESTEP * 1000:g} ms (1 kHz), {INTEGRATOR}"),
            ("Control rate", f"{CONTROL_HZ} Hz (every {DEFAULT.frame_skip} physics steps, zero-order hold)"),
            ("Episode length", f"{EPISODE_SECONDS:g} s ({DEFAULT.max_steps} control steps)"),
            ("Friction (slide, torsion, roll)", ", ".join(f"{f:g}" for f in FRICTION)),
            ("Fall condition", f"hip < {FALL_HEIGHT_FRACTION:.0%} of standing height or |pitch| > {FALL_PITCH_RAD} rad")]
    for j in ("hip", "knee", "ankle"):
        rows.append((f"{j.capitalize()} range / damping",
                     f"{JOINT_RANGE[j][0]} to {JOINT_RANGE[j][1]} deg / {DAMPING[j]:g} Nm s/rad"))
        rows.append((f"{j.capitalize()} human torque limit / Kp (70 kg)",
                     f"{TORQUE_LIMIT[j]:g} Nm / {KP[j]:g} Nm/rad, scaled by mass/70"))
        rows.append((f"{j.capitalize()} exo peak torque", f"{EXO_PEAK_TORQUE[j]:g} Nm"))
    for j, label in (("hip_abd", "Hip abduction (3D)"), ("hip_rot", "Hip rotation (3D)"),
                     ("ankle_inv", "Ankle inversion (3D)")):
        rows.append((f"{label} range / damping",
                     f"{JOINT_RANGE_3D[j][0]} to {JOINT_RANGE_3D[j][1]} deg / {DAMPING_3D[j]:g} Nm s/rad"))
        rows.append((f"{label} torque limit / Kp (70 kg)",
                     f"{TORQUE_LIMIT_3D[j]:g} Nm / {KP_3D[j]:g} Nm/rad, scaled by mass/70"))
    out = ["| Setting | Value |", "|---|---|"] + [f"| {a} | {b} |" for a, b in rows]
    return "\n".join(out)
