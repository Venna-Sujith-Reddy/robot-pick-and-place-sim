"""Find objects on the table from one overhead depth image.

Steps:
1. Back project every pixel to a 3D point using the camera intrinsics
   (focal length from the vertical field of view) and the camera pose.
2. Keep points more than 4 mm above the table and inside the pick zone.
3. Split them into objects with connected component labelling.
4. For each object, keep the top surface (points within 6 mm of its
   highest point). Its centroid is the grasp centre. Principal component
   analysis of the top surface gives the long axis; the gripper closes
   across the short axis, because that is the narrow side.

Only depth is used, no colour, so the same code would work on a real
depth camera like a RealSense after calibration.
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from scipy import ndimage

from .scene import PICK_X, PICK_Y


@dataclass
class Detection:
    center: np.ndarray      # x, y, z of the top surface centre
    top_z: float
    yaw: float              # direction the fingers should close along (radians)
    width: float            # object size along that direction
    length: float           # size along the long axis
    n_pixels: int


class DepthCamera:
    def __init__(self, model: mujoco.MjModel, name: str = "overhead", width: int = 320, height: int = 240):
        self.m = model
        self.name = name
        self.cam = model.camera(name).id
        self.w, self.h = width, height
        self.renderer = mujoco.Renderer(model, height, width)
        self.renderer.enable_depth_rendering()
        fovy = np.deg2rad(model.cam_fovy[self.cam])
        self.f = (height / 2) / np.tan(fovy / 2)

    def depth(self, data: mujoco.MjData) -> np.ndarray:
        self.renderer.update_scene(data, self.name)
        return self.renderer.render().copy()

    def to_world(self, depth: np.ndarray, data: mujoco.MjData) -> np.ndarray:
        """(h, w, 3) array of world points for every pixel."""
        v, u = np.mgrid[0:self.h, 0:self.w].astype(float)
        cx, cy = (self.w - 1) / 2, (self.h - 1) / 2
        x = (u - cx) * depth / self.f
        y = -(v - cy) * depth / self.f
        z = -depth
        pts = np.stack([x, y, z], axis=-1)
        R = data.cam_xmat[self.cam].reshape(3, 3)
        return pts @ R.T + data.cam_xpos[self.cam]


def detect(points: np.ndarray, min_pixels: int = 15, margin: float = 0.04) -> list[Detection]:
    z = points[..., 2]
    mask = (z > 0.004) & (points[..., 0] > PICK_X[0] - margin) & (points[..., 0] < PICK_X[1] + margin) \
        & (points[..., 1] > PICK_Y[0] - margin) & (points[..., 1] < PICK_Y[1] + margin)
    labels, n = ndimage.label(mask)
    out: list[Detection] = []
    for k in range(1, n + 1):
        sel = labels == k
        if sel.sum() < min_pixels:
            continue
        pts = points[sel]
        top = pts[:, 2].max()
        surf = pts[pts[:, 2] > top - 0.006]
        xy = surf[:, :2]
        c = xy.mean(axis=0)
        cov = np.cov((xy - c).T)
        evals, evecs = np.linalg.eigh(cov)
        long_axis = evecs[:, 1]
        short_axis = evecs[:, 0]
        proj_s = (xy - c) @ short_axis
        proj_l = (xy - c) @ long_axis
        # the edges of the extent are half a pixel wide on each side
        out.append(Detection(
            center=np.array([c[0], c[1], top]), top_z=float(top),
            yaw=float(np.arctan2(short_axis[1], short_axis[0])),
            width=float(proj_s.max() - proj_s.min()), length=float(proj_l.max() - proj_l.min()),
            n_pixels=int(sel.sum())))
    return out
