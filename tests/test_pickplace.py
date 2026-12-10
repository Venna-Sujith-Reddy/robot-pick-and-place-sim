import mujoco
import numpy as np
import pytest

from pickplace.kinematics import Kinematics
from pickplace.perception import DepthCamera, detect
from pickplace.planner import CollisionChecker, rrt_connect
from pickplace.robot import HOME, PickPlace, yaw_error
from pickplace.scene import PICK_X, PICK_Y, TRAY_CENTER, ObjectSpec, build_xml


def model(objects=()):
    m = mujoco.MjModel.from_xml_string(build_xml(list(objects)))
    return m, mujoco.MjData(m)


def test_ik_reaches_the_pick_zone_pointing_down():
    m, _ = model()
    kin = Kinematics(m)
    rng = np.random.default_rng(0)
    for _ in range(40):
        p = np.array([rng.uniform(*PICK_X), rng.uniform(*PICK_Y), rng.uniform(0.02, 0.15)])
        yaw = rng.uniform(-np.pi / 2, np.pi / 2)
        R = Kinematics.down_pose(yaw)
        q, ok = kin.solve_multi(p, R, [np.array(HOME)])
        assert ok
        pos, rot = kin.fk(q)
        assert np.linalg.norm(pos - p) < 1e-3
        assert np.degrees(np.arccos(np.clip((np.trace(rot.T @ R) - 1) / 2, -1, 1))) < 0.5


def test_yaw_error_respects_symmetry():
    assert yaw_error(0.0, np.pi, np.pi) == pytest.approx(0.0, abs=1e-9)
    assert yaw_error(0.1, -0.1, np.pi) == pytest.approx(np.degrees(0.2))
    assert yaw_error(np.pi / 2, 0.0, np.pi) == pytest.approx(90.0)
    assert yaw_error(1.0, 2.5, 2 * np.pi) == pytest.approx(np.degrees(1.5))


def test_depth_detection_finds_a_box_where_it_is():
    box = ObjectSpec("obj0", "box", (0.015, 0.035, 0.02), (0.46, -0.20), 0.6, (1, 0, 0, 1))
    m, d = model([box])
    d.qpos[Kinematics(m).qadr] = HOME  # the robot looks from home, where the arm is out of the picture
    mujoco.mj_forward(m, d)
    cam = DepthCamera(m)
    dets = detect(cam.to_world(cam.depth(d), d))
    assert len(dets) == 1
    det = dets[0]
    assert np.linalg.norm(det.center[:2] - np.array(box.pos)) < 0.002
    assert abs(det.top_z - 0.04) < 0.002
    # the fingers must close across the 3 cm side, i.e. along the box's local x axis
    assert yaw_error(det.yaw, box.yaw, np.pi) < 3.0
    assert abs(det.width - 0.03) < 0.006


def test_planner_gets_over_the_wall_and_a_straight_move_does_not():
    m, d = model()
    mujoco.mj_forward(m, d)
    kin = Kinematics(m)
    checker = CollisionChecker(m, [])
    lo, hi = kin.lo.copy(), kin.hi.copy()
    lo[0], hi[0] = -0.6, 3.1
    R = Kinematics.down_pose(0.0)
    start, ok1 = kin.solve_multi(np.array([0.46, -0.20, 0.06]), R, [np.array(HOME)])
    goal, ok2 = kin.solve_multi(np.array([TRAY_CENTER[0], TRAY_CENTER[1], 0.06]), R, [np.array(HOME)])
    assert ok1 and ok2
    assert not checker.segment_free(start, goal)
    path, stats = rrt_connect(checker, start, goal, lo, hi, np.random.default_rng(1))
    assert path is not None
    for a, b in zip(path, path[1:]):
        assert checker.segment_free(a, b, step=0.01)


@pytest.mark.slow
def test_one_full_episode_places_everything_without_touching_the_wall():
    ep = PickPlace(seed=0).run()
    assert len(ep.picks) == 3
    assert all(p.placed for p in ep.picks)
    assert all(p.wall_hit_steps == 0 for p in ep.picks)
