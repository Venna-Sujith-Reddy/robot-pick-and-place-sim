"""Collision checking and RRT-Connect in joint space.

The checker sets a candidate joint configuration on a scratch copy of the
simulation, runs MuJoCo's collision detection and reports a hit if any part
of the robot (or the object it is holding) touches the table, the wall, the
tray or another object. Fixtures get a 2.5 cm safety margin so planned paths
keep some clearance.

RRT-Connect (Kuffner and LaValle, 2000) grows one tree from the start and
one from the goal. Each round, one tree extends towards a random sample and
the other tree tries to connect straight to the new node. When they meet,
the path is the start tree branch plus the goal tree branch. After that,
random shortcutting removes most of the zig-zags.
"""
from __future__ import annotations

import copy
import time

import mujoco
import numpy as np

from .kinematics import ARM_JOINTS

ROBOT_BODIES = ["link1", "link2", "link3", "link4", "hand", "finger_l", "finger_r"]
FIXTURE_MARGIN = 0.025


def _quat_mul(a, b):
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, a, b)
    return out


class CollisionChecker:
    def __init__(self, model: mujoco.MjModel, object_bodies: list[str]):
        self.m = copy.deepcopy(model)
        self.d = mujoco.MjData(self.m)
        self.qadr = np.array([model.jnt_qposadr[model.joint(j).id] for j in ARM_JOINTS])
        self.finger_adr = [model.jnt_qposadr[model.joint(j).id] for j in ("fl", "fr")]
        self.robot = {self.m.body(b).id for b in ROBOT_BODIES}
        self.objects = {b: self.m.body(b).id for b in object_bodies}
        fixtures = [g for g in range(self.m.ngeom)
                    if self.m.geom(g).name in ("wall", "table") or self.m.geom_bodyid[g] == self.m.body("tray").id]
        for g in fixtures:
            self.m.geom_margin[g] = FIXTURE_MARGIN
        self.table = self.m.geom("table").id
        self.site = self.m.site("tcp").id
        self.carried: tuple[int, np.ndarray, np.ndarray] | None = None
        self.checks = 0

    def sync(self, data: mujoco.MjData) -> None:
        """Copy the real object poses into the scratch copy."""
        self.d.qpos[:] = data.qpos

    def carry(self, body: str | None, data: mujoco.MjData | None = None) -> None:
        """Attach an object to the gripper for checking, keeping its current offset."""
        if body is None:
            self.carried = None
            return
        bid = self.objects[body]
        tcp_p = data.site_xpos[self.site].copy()
        tcp_R = data.site_xmat[self.site].reshape(3, 3).copy()
        rel_p = tcp_R.T @ (data.xpos[bid] - tcp_p)
        tq = np.zeros(4)
        mujoco.mju_mat2Quat(tq, tcp_R.flatten())
        tq_inv = np.zeros(4)
        mujoco.mju_negQuat(tq_inv, tq)
        rel_q = _quat_mul(tq_inv, data.xquat[bid])
        self.carried = (bid, rel_p, rel_q)

    def in_collision(self, q: np.ndarray, finger: float = 0.045) -> bool:
        self.checks += 1
        d, m = self.d, self.m
        d.qpos[self.qadr] = q
        for a in self.finger_adr:
            d.qpos[a] = finger
        mujoco.mj_kinematics(m, d)
        carried_id = None
        if self.carried is not None:
            carried_id, rel_p, rel_q = self.carried
            R = d.site_xmat[self.site].reshape(3, 3)
            tq = np.zeros(4)
            mujoco.mju_mat2Quat(tq, R.flatten())
            adr = m.jnt_qposadr[m.body_jntadr[carried_id]]
            d.qpos[adr:adr + 3] = d.site_xpos[self.site] + R @ rel_p
            d.qpos[adr + 3:adr + 7] = _quat_mul(tq, rel_q)
            mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)
        for c in d.contact[:d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            mine1 = b1 in self.robot or b1 == carried_id
            mine2 = b2 in self.robot or b2 == carried_id
            if mine1 == mine2:
                continue  # robot with itself or with what it holds, or two objects
            if carried_id is not None and (c.geom1 == self.table or c.geom2 == self.table) and \
                    (b1 == carried_id or b2 == carried_id) and c.dist > -0.001:
                continue  # an object resting on the table at lift-off is fine
            return True
        return False

    def segment_free(self, a: np.ndarray, b: np.ndarray, step: float = 0.04, finger: float = 0.045) -> bool:
        n = max(2, int(np.ceil(np.abs(b - a).max() / step)) + 1)
        return not any(self.in_collision(a + (b - a) * t, finger) for t in np.linspace(0, 1, n)[1:])


def rrt_connect(checker: CollisionChecker, start, goal, lo, hi, rng: np.random.Generator,
                step: float = 0.25, max_iter: int = 4000, finger: float = 0.045):
    """Returns (path, stats). path is a list of joint vectors or None."""
    t0 = time.perf_counter()
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    stats = {"iterations": 0, "nodes": 0, "seconds": 0.0, "direct": False}
    if checker.in_collision(start, finger) or checker.in_collision(goal, finger):
        stats["seconds"] = time.perf_counter() - t0
        stats["error"] = "start or goal in collision"
        return None, stats
    if checker.segment_free(start, goal, finger=finger):
        stats.update(direct=True, seconds=time.perf_counter() - t0)
        return [start, goal], stats

    trees = [([start], [-1]), ([goal], [-1])]

    def nearest(tree, q):
        nodes = np.array(tree[0])
        return int(np.argmin(np.linalg.norm(nodes - q, axis=1)))

    def extend(tree, q):
        i = nearest(tree, q)
        base = tree[0][i]
        diff = q - base
        dist = np.linalg.norm(diff)
        new = q if dist <= step else base + diff * (step / dist)
        if checker.segment_free(base, new, finger=finger):
            tree[0].append(new)
            tree[1].append(i)
            return len(tree[0]) - 1, np.allclose(new, q)
        return None, False

    def branch(tree, i):
        out = []
        while i != -1:
            out.append(tree[0][i])
            i = tree[1][i]
        return out

    for it in range(max_iter):
        sample = rng.uniform(lo, hi) if rng.random() > 0.1 else trees[1][0][0]
        a, b = trees
        ia, _ = extend(a, sample)
        if ia is not None:
            target = a[0][ia]
            while True:  # connect: keep stepping the other tree towards the new node
                ib, reached = extend(b, target)
                if ib is None:
                    break
                if reached:
                    pa, pb = branch(a, ia), branch(b, ib)
                    path = pa[::-1] + pb[1:] if trees[0][0][0] is start else pb[::-1] + pa[1:]
                    if not np.allclose(path[0], start):
                        path = path[::-1]
                    stats.update(iterations=it + 1, nodes=len(a[0]) + len(b[0]),
                                 seconds=time.perf_counter() - t0)
                    return path, stats
        trees.reverse()
    stats.update(iterations=max_iter, nodes=sum(len(t[0]) for t in trees),
                 seconds=time.perf_counter() - t0, error="no path found")
    return None, stats


def shortcut(checker: CollisionChecker, path, rng: np.random.Generator, rounds: int = 80, finger: float = 0.045):
    path = [np.asarray(p) for p in path]
    for _ in range(rounds):
        if len(path) < 3:
            break
        i, j = sorted(rng.choice(len(path), 2, replace=False))
        if j - i < 2:
            continue
        if checker.segment_free(path[i], path[j], finger=finger):
            path = path[:i + 1] + path[j:]
    return path


def path_length(path) -> float:
    return float(sum(np.linalg.norm(b - a) for a, b in zip(path, path[1:])))
