"""Inverse kinematics with damped least squares, using MuJoCo for the
forward model and the Jacobian.

Each step solves  dq = J^T (J J^T + lambda^2 I)^-1 e  where e stacks the
position error and the orientation error (axis-angle) of the gripper. The
damping lambda keeps steps small near singular poses, where plain
pseudo-inverse IK would blow up.
"""
from __future__ import annotations

import mujoco
import numpy as np

ARM_JOINTS = ["j1", "j2", "j3", "j4", "j5"]
SHOULDER_Z = 0.20   # height of j2
L1, L2 = 0.38, 0.36  # upper arm, forearm
HAND_DROP = 0.07 + 0.095  # j4 to hand joint, hand joint to the grasp point (1 cm inside the fingertips)


class Kinematics:
    def __init__(self, model: mujoco.MjModel):
        self.m = model
        self.d = mujoco.MjData(model)   # private scratch data, never stepped
        self.qadr = np.array([model.jnt_qposadr[model.joint(j).id] for j in ARM_JOINTS])
        self.dadr = np.array([model.jnt_dofadr[model.joint(j).id] for j in ARM_JOINTS])
        self.lo = np.array([model.jnt_range[model.joint(j).id][0] for j in ARM_JOINTS])
        self.hi = np.array([model.jnt_range[model.joint(j).id][1] for j in ARM_JOINTS])
        self.site = model.site("tcp").id

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    @staticmethod
    def down_pose(yaw: float) -> np.ndarray:
        """Gripper pointing straight down, fingers closing along the world
        direction (cos yaw, sin yaw)."""
        approach = np.array([0.0, 0.0, -1.0])          # site x axis
        close = np.array([np.cos(yaw), np.sin(yaw), 0.0])  # site y axis
        return np.column_stack([approach, close, np.cross(approach, close)])

    def solve(self, pos, rot, q0, iters: int = 200, tol: float = 1e-4, damping: float = 0.02):
        """Returns (q, ok). ok means position error < 1 mm and angle error < 0.5 deg."""
        q = np.clip(np.array(q0, dtype=float), self.lo, self.hi)
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        err = np.zeros(6)
        for _ in range(iters):
            p, R = self.fk(q)
            err[:3] = pos - p
            dR = rot @ R.T
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, dR.flatten())
            mujoco.mju_quat2Vel(err[3:], quat, 1.0)
            if np.linalg.norm(err[:3]) < tol and np.linalg.norm(err[3:]) < 1e-3:
                break
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.site)
            J = np.vstack([jp[:, self.dadr], jr[:, self.dadr]])
            dq = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(6), err)
            q = np.clip(q + np.clip(dq, -0.3, 0.3), self.lo, self.hi)
        p, R = self.fk(q)
        dR = rot @ R.T
        ang = np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))
        return q, bool(np.linalg.norm(pos - p) < 1e-3 and ang < np.deg2rad(0.5))

    def analytic_seed(self, pos) -> np.ndarray | None:
        """Closed form start point for a straight down grasp, elbow up.

        With the gripper pointing down, the wrist joint j4 sits HAND_DROP above
        the target. Base yaw faces the target, and in the arm's plane the
        shoulder and elbow form a 2 link chain we can solve with circle
        intersection. The wrist pitch then makes the last link vertical.
        """
        x, y, z = pos
        j1 = np.arctan2(y, x)
        r, h = np.hypot(x, y), z + HAND_DROP - SHOULDER_Z
        d = np.hypot(r, h)
        if d > L1 + L2 - 1e-6 or d < abs(L1 - L2) + 1e-6:
            return None
        a = (L1 ** 2 - L2 ** 2 + d ** 2) / (2 * d)
        k = np.sqrt(max(L1 ** 2 - a ** 2, 0.0))
        mr, mh = a * r / d, a * h / d
        # two elbow positions; keep the higher one (elbow up)
        cands = [(mr - k * h / d, mh + k * r / d), (mr + k * h / d, mh - k * r / d)]
        er, eh = max(cands, key=lambda e: e[1])
        j2 = np.arctan2(er, eh)
        phi = np.arctan2(-(h - eh), r - er)
        return np.array([j1, j2, phi - j2, np.pi / 2 - phi, 0.0])

    def solve_multi(self, pos, rot, seeds):
        """Try several start points, keep the first that converges. IK has more
        than one answer (elbow up or down), and a bad seed can stall."""
        first = self.analytic_seed(pos)
        if first is not None:
            seeds = [first] + list(seeds)
        q = np.asarray(seeds[0], dtype=float) if len(seeds) else np.zeros(5)
        for s in seeds:
            q, ok = self.solve(pos, rot, s)
            if ok:
                return q, True
        return q, False
