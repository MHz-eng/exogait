"""Puts a course into a MuJoCo model.

The model is compiled once with all the ground it may need: a plane (level floor), a height field and
N_BARS boxes on mocap bodies. `Ground.set(course)` then switches between courses at an episode reset
without recompiling. On a flat course only the plane is active, so flat walking is exactly the same
simulation as with a plain floor.

Ground geoms have contact priority 1, so the ground's friction is the one that counts.
"""
from __future__ import annotations

import mujoco
import numpy as np

from .courses import BAR_LENGTHS, BAR_THICKNESS, CELL, N_BARS, NX, NY, X_MAX, X_MIN, Y_HALF, Course

Z_RANGE = 8.0              # m, heights the field can represent: -4 .. +4
BASE = 0.5                 # m of solid ground below the lowest point
FAR_BELOW = -50.0          # unused bars are parked here
HIDDEN_GROUP = 4           # MuJoCo draws groups 0-2 by default


def ground_xml(friction: str) -> tuple[str, str]:
    """(asset XML, worldbody XML) to insert into a robot's MJCF. Needs angle="degree" or no angles."""
    asset = (f'<hfield name="terrain" nrow="{NY}" ncol="{NX}" '
             f'size="{(X_MAX - X_MIN) / 2} {Y_HALF} {Z_RANGE} {BASE}"/>\n'
             '<texture name="ground" type="2d" builtin="checker" rgb1=".80 .82 .78" rgb2=".66 .70 .64" '
             'width="512" height="512"/>\n'
             '<material name="ground" texture="ground" texrepeat="2 2" texuniform="true"/>')
    props = f'contype="0" conaffinity="1" condim="3" priority="1" friction="{friction}"'
    world = [f'<geom name="floor" type="plane" size="200 20 0.1" material="ground" {props}/>',
             f'<geom name="terrain" type="hfield" hfield="terrain" material="ground" '
             f'pos="{(X_MAX + X_MIN) / 2} 0 {-Z_RANGE / 2}" {props}/>']
    for i, length in enumerate(BAR_LENGTHS):
        world.append(f'<body name="bar_{i}" mocap="true" pos="0 0 {FAR_BELOW}"><geom name="bar_{i}" type="box" '
                     f'size="{length / 2} {Y_HALF} {BAR_THICKNESS / 2}" mass="0" rgba=".80 .50 .20 1" {props}/></body>')
    return asset, "\n".join(world)


class FlatGround:
    """The plain floor of a model built without terrain."""

    course = Course()

    def __init__(self, model: mujoco.MjModel):
        self.is_ground = np.asarray(model.geom_bodyid == 0)

    @staticmethod
    def height(x, y):
        return np.zeros(np.broadcast(x, y).shape)

    def upload(self, renderer=None, viewer=None) -> None:
        pass


class Ground:
    """The ground of one simulation. Works with any model built with ground_xml()."""

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.floor = model.geom("floor").id
        self.field = model.geom("terrain").id
        self.bars = [model.geom(f"bar_{i}").id for i in range(N_BARS)]
        self._mocap = [int(model.body(f"bar_{i}").mocapid[0]) for i in range(N_BARS)]
        self._adr = int(model.hfield_adr[model.geom_dataid[self.field]])
        self.geoms = frozenset([self.floor, self.field, *self.bars])
        self.is_ground = np.zeros(model.ngeom, dtype=bool)      # fast lookup by geom id
        self.is_ground[list(self.geoms)] = True
        self.course = Course()
        self.changed = True     # a renderer has to re-upload the height field

    def set(self, course: Course, data: mujoco.MjData) -> None:
        """Lay out a course. Call before mj_forward."""
        self.course = course
        self.model.geom_conaffinity[self.floor] = int(course.is_flat)
        self.model.geom_conaffinity[self.field] = int(not course.is_flat)
        self.model.geom_group[self.floor] = 0 if course.is_flat else HIDDEN_GROUP
        self.model.geom_group[self.field] = HIDDEN_GROUP if course.is_flat else 0
        if not course.is_flat:
            z = np.clip(course.z / Z_RANGE + 0.5, 0.0, 1.0)
            self.model.hfield_data[self._adr:self._adr + NX * NY] = z.ravel()
        by_length = {i: float(BAR_LENGTHS[i]) for i in range(N_BARS)}
        pos = np.tile([0.0, 0.0, FAR_BELOW], (N_BARS, 1))
        for b in course.bars:      # give every bar a box of its length
            i = next(k for k, length in by_length.items() if abs(length - b.length) < 1e-6)
            del by_length[i]
            pos[i] = [b.x, 0.0, course.bar_top(b) - BAR_THICKNESS / 2]
        data.mocap_pos[self._mocap] = pos
        self.changed = True

    def height(self, x, y):
        return self.course.height(x, y)

    def set_friction(self, sliding: float) -> None:
        """Sliding friction of the whole ground (Phase 5)."""
        self.model.geom_friction[list(self.geoms), 0] = sliding

    def upload(self, renderer: mujoco.Renderer | None = None, viewer=None) -> None:
        """Show a new height field in a renderer or in the passive viewer."""
        if not self.changed:
            return
        hid = int(self.model.geom_dataid[self.field])
        if renderer is not None:
            renderer._gl_context.make_current()
            mujoco.mjr_uploadHField(self.model, renderer._mjr_context, hid)
        if viewer is not None:
            viewer.update_hfield(hid)
        self.changed = False
