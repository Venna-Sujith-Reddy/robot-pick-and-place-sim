"""Builds the MuJoCo scene: a 5 joint arm with a two finger gripper, a table,
a wall the arm has to reach over, a tray, an overhead depth camera and a few
random objects.

The arm is my own model, not a copy of a commercial robot:
  j1 base yaw, j2 shoulder pitch, j3 elbow pitch, j4 wrist pitch, j5 wrist roll.
Five joints are enough for top down grasps: three set the gripper position,
the wrist pitch keeps it pointing straight down and the roll lines the
fingers up with the object.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# workspace layout, metres. The robot base sits at the origin.
PICK_X = (0.34, 0.58)
PICK_Y = (-0.33, -0.09)
TRAY_CENTER = (0.44, 0.25)
TRAY_HALF = (0.115, 0.075)      # inside half sizes
WALL = dict(x=(0.25, 0.68), y=0.05, height=0.22, thickness=0.012)
CAMERA_POS = (0.46, -0.05, 1.05)

ARM_XML = """
    <body name="base" pos="0 0 0">
      <geom name="base_g" type="cylinder" size="0.07 0.05" pos="0 0 0.05" class="arm"/>
      <body name="link1" pos="0 0 0.10">
        <joint name="j1" axis="0 0 1" range="-3.1 3.1"/>
        <geom type="cylinder" size="0.05 0.05" pos="0 0 0.05" class="arm"/>
        <body name="link2" pos="0 0 0.10">
          <joint name="j2" axis="0 1 0" range="-1.9 1.9"/>
          <geom type="capsule" fromto="0 0 0 0 0 0.38" size="0.034" class="arm"/>
          <body name="link3" pos="0 0 0.38">
            <joint name="j3" axis="0 1 0" range="-1.3 2.7"/>
            <geom type="capsule" fromto="0 0 0 0.36 0 0" size="0.03" class="arm"/>
            <body name="link4" pos="0.36 0 0">
              <joint name="j4" axis="0 1 0" range="-2.4 2.4"/>
              <geom type="capsule" fromto="0 0 0 0.06 0 0" size="0.026" class="arm"/>
              <body name="hand" pos="0.07 0 0">
                <joint name="j5" axis="1 0 0" range="-3.1 3.1"/>
                <geom name="palm" type="box" size="0.015 0.055 0.02" class="arm"/>
                <site name="tcp" pos="0.095 0 0" size="0.005" rgba="1 0 0 1"/>
                <body name="finger_l" pos="0.015 0 0">
                  <joint name="fl" type="slide" axis="0 1 0" range="0 0.045"/>
                  <geom name="pad_l" type="box" size="0.045 0.006 0.012" pos="0.045 0.006 0" class="finger"/>
                </body>
                <body name="finger_r" pos="0.015 0 0">
                  <joint name="fr" type="slide" axis="0 -1 0" range="0 0.045"/>
                  <geom name="pad_r" type="box" size="0.045 0.006 0.012" pos="0.045 -0.006 0" class="finger"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
"""


@dataclass
class ObjectSpec:
    name: str
    shape: str          # "box", "cylinder" or "ell"
    size: tuple         # MuJoCo half sizes (box: hx, hy, hz; cylinder: r, hz;
                        # ell: bar half thickness t, first bar half length a, second bar half length b, hz)
    pos: tuple          # x, y of centre on the table
    yaw: float
    rgba: tuple

    @property
    def half_height(self) -> float:
        return self.size[{"box": 2, "cylinder": 1, "ell": 3}[self.shape]]

    def bars(self) -> list[tuple[np.ndarray, tuple[float, float]]]:
        """Rectangles that make up the top view, in the object's own frame:
        (centre xy, (half size x, half size y)). One for a box, two for an L."""
        if self.shape == "box":
            return [(np.zeros(2), (self.size[0], self.size[1]))]
        if self.shape == "ell":
            t, a, b, _ = self.size
            return [(np.zeros(2), (a, t)), (np.array([a - t, b - t]), (t, b))]
        return []


def random_objects(rng: np.random.Generator, n: int = 3, shapes=("box", "box", "cylinder"),
                   gap: float = 0.05) -> list[ObjectSpec]:
    """Non overlapping random objects in the pick zone, all narrow enough to grasp.
    Each object is kept inside a circle around the centre of its footprint, and
    circles stay `gap` apart."""
    out: list[ObjectSpec] = []
    palette = [(0.90, 0.35, 0.30, 1), (0.30, 0.65, 0.95, 1), (0.95, 0.80, 0.25, 1),
               (0.45, 0.85, 0.45, 1), (0.75, 0.45, 0.90, 1)]
    tries = 0
    while len(out) < n:
        tries += 1
        if tries > 2000:  # crowded start; throw the layout away and begin again
            out, tries = [], 0
        shape = shapes[len(out) % len(shapes)]
        yaw = None
        if shape == "box":
            size = (rng.uniform(0.012, 0.024), rng.uniform(0.02, 0.045), rng.uniform(0.015, 0.035))
        elif shape == "ell":
            t = rng.uniform(0.008, 0.012)
            size = (t, rng.uniform(0.03, 0.042), rng.uniform(0.02, 0.032), rng.uniform(0.012, 0.025))
            yaw = float(rng.uniform(-np.pi, np.pi))
        else:
            size = (rng.uniform(0.014, 0.024), rng.uniform(0.018, 0.035))
        radius = _radius_of(shape, size)
        x = rng.uniform(PICK_X[0] + radius, PICK_X[1] - radius)
        y = rng.uniform(PICK_Y[0] + radius, PICK_Y[1] - radius)
        if any(np.hypot(x - c[0], y - c[1]) < radius + _radius(o) + gap
               for o in out for c in [_footprint_centre(o)]):
            continue
        if yaw is None:
            yaw = float(rng.uniform(-np.pi, np.pi))
        off = _rot(_centre_offset(shape, size), yaw)   # body origin = footprint centre - offset
        out.append(ObjectSpec(f"obj{len(out)}", shape, tuple(map(float, size)),
                              (float(x - off[0]), float(y - off[1])), yaw, palette[len(out) % len(palette)]))
    return out


def _rot(v, yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def _centre_offset(shape: str, size) -> np.ndarray:
    """Centre of the top view footprint relative to the body origin, in the object frame."""
    if shape == "ell":
        t, a, b, _ = size
        return np.array([0.0, b - t])
    return np.zeros(2)


def _footprint_centre(o: ObjectSpec) -> np.ndarray:
    return np.array(o.pos) + _rot(_centre_offset(o.shape, o.size), o.yaw)


def _radius_of(shape: str, size) -> float:
    """Radius of a circle around the footprint centre that contains the whole object."""
    if shape == "box":
        return float(np.hypot(size[0], size[1]))
    if shape == "ell":
        t, a, b, _ = size
        return float(np.hypot(a, b))
    return float(size[0])


def _radius(o: ObjectSpec) -> float:
    return _radius_of(o.shape, o.size)


def _object_geoms(o: ObjectSpec) -> str:
    rgba = " ".join(map(str, o.rgba))
    common = f'rgba="{rgba}" friction="1.2 0.01 0.001" condim="4"'
    if o.shape == "ell":
        hz = o.size[3]
        out = []
        for k, (c, (hx, hy)) in enumerate(o.bars()):
            out.append(f'<geom name="{o.name}_g{k or ""}" type="box" size="{hx:.4f} {hy:.4f} {hz:.4f}" '
                       f'pos="{c[0]:.4f} {c[1]:.4f} 0" mass="0.04" {common}/>')
        return "\n      ".join(out)
    size = " ".join(f"{s:.4f}" for s in o.size)
    return f'<geom name="{o.name}_g" type="{o.shape}" size="{size}" mass="0.08" {common}/>'


def build_xml(objects: list[ObjectSpec]) -> str:
    wx0, wx1 = WALL["x"]
    tx, ty = TRAY_CENTER
    hx, hy = TRAY_HALF
    t = 0.006
    tray = f"""
    <body name="tray" pos="{tx} {ty} 0">
      <geom name="tray_floor" type="box" size="{hx + t} {hy + t} 0.003" pos="0 0 0.003" class="fixture"/>
      <geom type="box" size="{hx + t} {t / 2} 0.025" pos="0 {hy + t / 2} 0.025" class="fixture"/>
      <geom type="box" size="{hx + t} {t / 2} 0.025" pos="0 {-hy - t / 2} 0.025" class="fixture"/>
      <geom type="box" size="{t / 2} {hy} 0.025" pos="{hx + t / 2} 0 0.025" class="fixture"/>
      <geom type="box" size="{t / 2} {hy} 0.025" pos="{-hx - t / 2} 0 0.025" class="fixture"/>
    </body>"""
    objs = []
    for o in objects:
        q = np.array([np.cos(o.yaw / 2), 0, 0, np.sin(o.yaw / 2)])
        objs.append(f"""
    <body name="{o.name}" pos="{o.pos[0]:.4f} {o.pos[1]:.4f} {o.half_height + 0.0005:.4f}" quat="{' '.join(f'{v:.5f}' for v in q)}">
      <freejoint/>
      {_object_geoms(o)}
    </body>""")
    cx, cy, cz = CAMERA_POS
    return f"""
<mujoco model="pick_and_place">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" cone="elliptic" impratio="10"/>
  <visual><global offwidth="960" offheight="720"/><quality shadowsize="2048"/></visual>
  <default>
    <joint damping="2.0" armature="0.01"/>
    <default class="arm"><geom rgba="0.82 0.84 0.88 1" mass="0.4" contype="2" conaffinity="1"/></default>
    <default class="finger"><geom rgba="0.15 0.15 0.18 1" mass="0.05" contype="2" conaffinity="1" friction="1.6 0.02 0.001" condim="4" solref="0.005 1"/></default>
    <default class="fixture"><geom rgba="0.55 0.42 0.30 1" contype="1" conaffinity="3"/></default>
  </default>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.86 0.87 0.89" rgb2="0.80 0.81 0.84" width="300" height="300"/>
    <material name="table" texture="grid" texrepeat="8 8"/>
  </asset>
  <worldbody>
    <light pos="0.4 -0.4 1.8" dir="0 0.3 -1" diffuse="0.8 0.8 0.8"/>
    <light pos="-0.6 0.6 1.6" dir="0.5 -0.3 -1" diffuse="0.35 0.35 0.35"/>
    <geom name="table" type="plane" size="1.2 1.2 0.05" material="table"/>
    <geom name="wall" type="box" size="{(wx1 - wx0) / 2} {WALL['thickness'] / 2} {WALL['height'] / 2}"
          pos="{(wx0 + wx1) / 2} {WALL['y']} {WALL['height'] / 2}" rgba="0.35 0.40 0.48 1" class="fixture"/>
    {tray}
    <camera name="overhead" pos="{cx} {cy} {cz}" xyaxes="0 -1 0 1 0 0" fovy="50"/>
    <camera name="side" pos="1.30 -0.30 0.80" xyaxes="0.310 0.951 -0.000 -0.544 0.178 0.820" fovy="42"/>
    {ARM_XML}
    {''.join(objs)}
  </worldbody>
  <actuator>
    <position name="a1" joint="j1" kp="600" ctrlrange="-3.1 3.1"/>
    <position name="a2" joint="j2" kp="900" ctrlrange="-1.9 1.9"/>
    <position name="a3" joint="j3" kp="700" ctrlrange="-1.3 2.7"/>
    <position name="a4" joint="j4" kp="300" ctrlrange="-2.4 2.4"/>
    <position name="a5" joint="j5" kp="150" ctrlrange="-3.1 3.1"/>
    <position name="afl" joint="fl" kp="120" ctrlrange="0 0.045"/>
    <position name="afr" joint="fr" kp="120" ctrlrange="0 0.045"/>
  </actuator>
  <equality><joint joint1="fl" joint2="fr" polycoef="0 1 0 0 0"/></equality>
</mujoco>
"""
