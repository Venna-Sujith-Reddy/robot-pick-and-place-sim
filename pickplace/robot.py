"""Runs the full pick and place loop in simulation.

For each object: look with the depth camera, pick a target, plan a
collision free path to just above it, descend in a straight line, close the
gripper, lift, plan a path over the wall to the tray (with the object
attached in the collision check), lower, release, and go back home.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import mujoco
import numpy as np

from .kinematics import ARM_JOINTS, Kinematics
from .perception import DepthCamera, Detection, detect
from .planner import CollisionChecker, path_length, rrt_connect, shortcut
from .scene import TRAY_CENTER, TRAY_HALF, build_xml, random_objects

HOME = np.array([2.6, -0.2, 1.7, 1.2, 0.0])   # arm parked behind the base, out of the camera's view
OPEN, CLOSED = 0.045, 0.0
PREGRASP = 0.10                                 # hover height above the grasp
SLOTS = [-0.065, 0.0, 0.065]                    # x offsets in the tray for up to three objects
TIP_BELOW_TCP = 0.01                            # fingertips reach 1 cm below the grasp point
TRAY_FLOOR = 0.006


@dataclass
class PickResult:
    object: str
    detected: bool
    pos_error_mm: float | None = None
    yaw_error_deg: float | None = None
    grasped: bool = False
    placed: bool = False
    failure: str = ""
    plan_s: float = 0.0
    plan_checks: int = 0
    naive_path_collides: bool | None = None
    path_rad: float = 0.0
    wall_hit_steps: int = 0    # sim steps where the arm or held object touched the wall
    tray_hit_steps: int = 0    # sim steps where the arm, fingers or held object touched the tray rim,
                               # or the fingers touched the tray floor (the object resting on it is fine)


@dataclass
class EpisodeResult:
    seed: int
    picks: list[PickResult] = field(default_factory=list)
    sim_seconds: float = 0.0
    wall_seconds: float = 0.0


def yaw_error(est: float, true: float, symmetry: float) -> float:
    """Smallest angle between two grasp directions, given the object's symmetry
    (a box looks the same after 180 degrees)."""
    d = (est - true) % symmetry
    return float(np.degrees(min(d, symmetry - d)))


class PickPlace:
    def __init__(self, seed: int, n_objects: int = 3, record: bool = False, grasp_source=None,
                 record_every: int = 20, objects=None):
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.specs = objects if objects is not None else random_objects(self.rng, n_objects)
        self.m = mujoco.MjModel.from_xml_string(build_xml(self.specs))
        self.d = mujoco.MjData(self.m)
        self.kin = Kinematics(self.m)
        self.cam = DepthCamera(self.m)
        self.checker = CollisionChecker(self.m, [s.name for s in self.specs])
        self.qadr = self.kin.qadr
        self.lo, self.hi = self.kin.lo.copy(), self.kin.hi.copy()
        self.lo[0], self.hi[0] = -0.6, 3.1  # yaw range that covers home, pick zone and tray
        self.grasp_source = grasp_source  # optional callable(model, data) -> list[Detection], e.g. a learned model
        self.record = record
        self.record_every = record_every
        self.frames: list[np.ndarray] = []
        self._viewer = mujoco.Renderer(self.m, 360, 480) if record else None
        self._steps = 0
        tray = self.m.body("tray").id
        self._wall = self.m.geom("wall").id
        self._tray_floor = self.m.geom("tray_floor").id
        self._fixtures = {g for g in range(self.m.ngeom)
                          if self.m.geom_bodyid[g] == tray or g == self._wall}
        self._robot_bodies = {self.m.body(b).id for b in
                              ("link1", "link2", "link3", "link4", "hand", "finger_l", "finger_r")}
        self.carrying: int | None = None
        self.wall_hits = 0
        self.tray_hits = 0
        self.d.qpos[self.qadr] = HOME
        self.d.ctrl[:5] = HOME
        self._set_fingers(OPEN)
        self.d.qpos[[self.m.jnt_qposadr[self.m.joint(j).id] for j in ("fl", "fr")]] = OPEN
        mujoco.mj_forward(self.m, self.d)
        self.step(400)

    # ---- low level -------------------------------------------------------
    def _set_fingers(self, v: float) -> None:
        self.d.ctrl[5] = v
        self.d.ctrl[6] = v

    def step(self, n: int = 1) -> None:
        dadr = self.kin.dadr
        for _ in range(n):
            # gravity compensation, as on a real arm controller: cancel the arm's own weight
            # so the position servos do not sag (the held object's weight is not compensated)
            self.d.qfrc_applied[dadr] = self.d.qfrc_bias[dadr]
            mujoco.mj_step(self.m, self.d)
            self._steps += 1
            wall = tray = False
            for c in self.d.contact[:self.d.ncon]:
                g1, g2 = c.geom1, c.geom2
                if g1 in self._fixtures:
                    fix, other = g1, self.m.geom_bodyid[g2]
                elif g2 in self._fixtures:
                    fix, other = g2, self.m.geom_bodyid[g1]
                else:
                    continue
                robot = other in self._robot_bodies
                if not (robot or other == self.carrying):
                    continue
                if fix == self._wall:
                    wall = True
                elif fix != self._tray_floor or robot:
                    tray = True
            self.wall_hits += wall
            self.tray_hits += tray
            if self.record and self._steps % self.record_every == 0:
                self._viewer.update_scene(self.d, "side")
                self.frames.append(self._viewer.render().copy())

    def q(self) -> np.ndarray:
        return self.d.qpos[self.qadr].copy()

    def follow(self, path, vmax: float = 2.0, settle: int = 100) -> None:
        """Track a joint path with minimum jerk timing on every segment."""
        dt = self.m.opt.timestep
        for a, b in zip(path, path[1:]):
            T = max(np.abs(b - a).max() / vmax * 1.875, 0.25)  # 1.875 = peak speed factor of min jerk
            n = int(T / dt)
            for i in range(1, n + 1):
                s = i / n
                s = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
                self.d.ctrl[:5] = a + (b - a) * s
                self.step()
        self.step(settle)

    def linear(self, target: np.ndarray, yaw: float, steps: int = 12, vmax: float = 0.6) -> bool:
        """Straight line move of the fingertips, solved as a chain of IK problems."""
        p0, _ = self.kin.fk(self.q())
        R = Kinematics.down_pose(yaw)
        qs = [self.q()]
        for t in np.linspace(0, 1, steps + 1)[1:]:
            q, ok = self.kin.solve(p0 + (target - p0) * t, R, qs[-1])
            if not ok:
                return False
            qs.append(q)
        self.follow(qs, vmax=vmax, settle=100)
        return True

    def gripper(self, v: float, steps: int = 300) -> None:
        self._set_fingers(v)
        self.step(steps)

    def plan(self, goal, finger: float, result: PickResult) -> list | None:
        self.checker.sync(self.d)
        path, st = rrt_connect(self.checker, self.q(), goal, self.lo, self.hi, self.rng, finger=finger)
        result.plan_s += st["seconds"]
        if path is None:
            return None
        path = shortcut(self.checker, path, self.rng, finger=finger)
        result.path_rad += path_length(path)
        return path

    # ---- perception -------------------------------------------------------
    def look(self) -> tuple[list[Detection], np.ndarray]:
        if self.grasp_source is not None:
            return self.grasp_source(self.m, self.d), None
        depth = self.cam.depth(self.d)
        pts = self.cam.to_world(depth, self.d)
        # no confidence score from PCA, so start with the object nearest the robot
        return sorted(detect(pts), key=lambda e: float(np.linalg.norm(e.center[:2]))), depth

    def body_pos(self, name: str) -> np.ndarray:
        return self.d.xpos[self.m.body(name).id].copy()

    def match(self, det: Detection, remaining: list[str]) -> str:
        return min(remaining, key=lambda n: np.linalg.norm(self.body_pos(n)[:2] - det.center[:2]))

    def true_grasp_yaw(self, name: str) -> tuple[float, float]:
        spec = next(s for s in self.specs if s.name == name)
        if spec.shape == "cylinder":
            return 0.0, np.pi * 2  # any direction works
        R = self.d.xmat[self.m.body(name).id].reshape(3, 3)
        if spec.shape == "ell":
            ax = R[:, 1]  # across the first bar, which the body origin sits on
        else:
            ax = R[:, 0] if spec.size[0] <= spec.size[1] else R[:, 1]
        return float(np.arctan2(ax[1], ax[0])), np.pi

    # ---- one pick and place ----------------------------------------------
    def pick_one(self, slot: int, remaining: list[str]) -> PickResult | None:
        dets, _ = self.look()
        if not dets:
            return None
        det = dets[0]   # grasp sources return their grasps best first
        name = self.match(det, remaining)
        res = PickResult(object=name, detected=True)
        wall0, tray0 = self.wall_hits, self.tray_hits
        true_p = self.body_pos(name)
        spec = next(s for s in self.specs if s.name == name)
        true_top = true_p[2] + spec.half_height
        res.pos_error_mm = float(np.linalg.norm([det.center[0] - true_p[0], det.center[1] - true_p[1],
                                                 det.top_z - true_top]) * 1000)
        ty, sym = self.true_grasp_yaw(name)
        res.yaw_error_deg = 0.0 if spec.shape == "cylinder" else yaw_error(det.yaw, ty, sym)

        if det.width > 2 * OPEN - 0.01:
            res.failure = "too wide for gripper"
            return res
        # grip 2.2 cm below the top, but keep the fingertips 2 mm off the table
        grasp_z = max(det.top_z - 0.022, TIP_BELOW_TCP + 0.002)
        grasp = np.array([det.center[0], det.center[1], grasp_z])
        yaw = det.yaw
        R = Kinematics.down_pose(yaw)
        q_pre, ok1 = self.kin.solve_multi(grasp + [0, 0, PREGRASP], R, [self.q()])
        q_g, ok2 = self.kin.solve_multi(grasp, R, [q_pre])
        if not (ok1 and ok2):
            # the fingers can close along yaw or yaw + 180 degrees; try the other
            yaw = yaw + np.pi if yaw < 0 else yaw - np.pi
            R = Kinematics.down_pose(yaw)
            q_pre, ok1 = self.kin.solve_multi(grasp + [0, 0, PREGRASP], R, [self.q()])
            q_g, ok2 = self.kin.solve_multi(grasp, R, [q_pre])
        if not (ok1 and ok2):
            res.failure = "no IK solution for grasp"
            return res

        self.checker.carry(None)
        path = self.plan(q_pre, OPEN, res)
        if path is None:
            res.failure = "no path to object"
            return res
        self.follow(path)
        if not self.linear(grasp, yaw):
            res.failure = "descent IK failed"
            return res
        self.gripper(CLOSED, 350)
        z0 = self.body_pos(name)[2]
        self.linear(grasp + [0, 0, PREGRASP], yaw, vmax=0.5)
        res.grasped = bool(self.body_pos(name)[2] > z0 + 0.05)
        if not res.grasped:
            res.failure = "grasp slipped"
            self.gripper(OPEN, 150)
            return res

        # place: object bottom sits about 8 mm above the tray floor on release
        # the object stood on the table (z = 0), so the grasp point sat grasp_z above its bottom.
        # Only camera data is used here, not the true object size.
        drop = grasp_z
        tx, ty = TRAY_CENTER
        place = np.array([tx + SLOTS[slot % len(SLOTS)], ty, TRAY_FLOOR + drop + 0.008])
        place_yaw = 0.0
        Rp = Kinematics.down_pose(place_yaw)
        q_pp, ok3 = self.kin.solve_multi(place + [0, 0, 0.12], Rp, [self.q()])
        if not ok3:
            place_yaw = np.pi
            Rp = Kinematics.down_pose(place_yaw)
            q_pp, ok3 = self.kin.solve_multi(place + [0, 0, 0.12], Rp, [self.q()])
        if not ok3:
            res.failure = "no IK solution for place"
            return res
        self.checker.sync(self.d)
        self.checker.carry(name, self.d)
        self.carrying = self.m.body(name).id
        res.naive_path_collides = not self.checker.segment_free(self.q(), q_pp, finger=CLOSED)
        before = self.checker.checks
        path = self.plan(q_pp, CLOSED, res)
        res.plan_checks = self.checker.checks - before
        if path is None:
            res.failure = "no path to tray"
            self.checker.carry(None)
            self.carrying = None
            return res
        self.follow(path, vmax=1.2)
        self.linear(place, place_yaw, vmax=0.4)
        self.carrying = None  # from here the object resting in the tray is expected
        # open only a little: wide open fingers would hit the tray rim or a neighbour
        # read where the fingers are now (they stopped on the object) and open 8 mm more,
        # so the release does not depend on the camera's width estimate
        held = float(self.d.qpos[self.m.jnt_qposadr[self.m.joint("fl").id]])
        self.gripper(min(OPEN, held + 0.008), 250)
        self.checker.carry(None)
        self.linear(place + [0, 0, 0.12], place_yaw)
        self.gripper(OPEN, 60)
        p = self.body_pos(name)
        res.placed = bool(abs(p[0] - tx) < TRAY_HALF[0] and abs(p[1] - ty) < TRAY_HALF[1] and p[2] < 0.08)
        res.wall_hit_steps = self.wall_hits - wall0
        res.tray_hit_steps = self.tray_hits - tray0
        if not res.placed:
            res.failure = "dropped outside tray"
        return res

    def run(self) -> EpisodeResult:
        t0 = time.perf_counter()
        ep = EpisodeResult(self.seed)
        remaining = [s.name for s in self.specs]
        for slot in range(len(self.specs)):
            r = self.pick_one(slot, remaining)
            if r is None:
                break
            ep.picks.append(r)
            if r.object in remaining:
                remaining.remove(r.object)
            res = PickResult(object="home", detected=False)
            path = self.plan(HOME, OPEN, res)
            if path is not None:
                self.follow(path)
            else:
                break
        ep.sim_seconds = self._steps * self.m.opt.timestep
        ep.wall_seconds = time.perf_counter() - t0
        return ep
