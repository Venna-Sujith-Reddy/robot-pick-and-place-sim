# Robot pick and place in simulation

A 5 joint arm in MuJoCo that finds objects with an overhead depth camera,
works out a grasp, plans a collision free path over a wall and places each
object in a tray. Everything is written from scratch in Python: the
perception, the inverse kinematics, the RRT-Connect planner and the
controller.

![The arm picking three objects and placing them in the tray](assets/demo.gif)

(5x speed. A 2x speed video is in `assets/demo.mp4`.)

## Results

From `python scripts/evaluate.py --episodes 60`, full tables in
`results/summary.md`.

| measure | result |
|---|---|
| Objects detected (300 random scenes) | 900 of 900 |
| Grasp centre error, median | 0.5 mm |
| Grasp angle error for boxes, median / 95th percentile | 0.6 / 9.4 degrees |
| Objects grasped (60 scenes, 3 objects each) | 180 of 180 |
| Objects placed in the tray | 180 of 180 |
| Straight joint moves to the tray that would hit the wall or tray | 180 of 180 |
| Executed picks that touched the wall | 0 of 180 |
| Executed picks that touched the tray rim | 0 of 180 |
| Planning time per pick, median / max | 0.08 / 0.20 s |

The simulator's true object poses are only used to score results. The robot
itself only sees the depth image.

These numbers are from a clean simulation: perfect depth, known camera pose,
boxes and cylinders spread apart. The grasp detection project
(`grasp-detection-cnn`) adds sensor noise and harder shapes and shows where
the PCA grasp step here starts to fail.

## How it works

1. **Look.** Render a 320 x 240 depth image from the overhead camera and
   turn every pixel into a 3D point.
2. **Find objects.** Keep points above the table, split them into objects
   with connected components, take each object's top surface, and use PCA
   to find its short axis. The fingers close across the short axis.
3. **Inverse kinematics.** Analytic first guess (elbow up), then damped
   least squares to within 1 mm and 0.5 degrees, gripper pointing down.
4. **Plan.** RRT-Connect in joint space, with MuJoCo's own collision
   detection on a copy of the scene, a 2.5 cm margin around the wall and
   tray, and the held object attached to the hand. Then random
   shortcutting to straighten the path.
5. **Move.** Minimum jerk timing on each path segment, straight line IK
   moves for going down and up, gravity compensation on the arm joints.
6. **Place.** Lower the object to about 8 mm above the tray floor, open the
   fingers just enough to let go, lift.

`docs/HOW_IT_WORKS.md` explains each step in more depth, with the questions
I expect in an interview.

## Run it

```
pip install -r requirements.txt
export MUJOCO_GL=egl            # headless rendering; use glfw on a desktop
python -m pytest -q             # 5 tests, about 6 s
python scripts/evaluate.py --episodes 60
python scripts/record_demo.py --seed 0
```

## Layout

| file | what it does |
|---|---|
| `pickplace/scene.py` | Arm model, wall, tray, cameras, random objects (boxes, cylinders, L shapes) |
| `pickplace/kinematics.py` | Forward kinematics, analytic seed, damped least squares IK |
| `pickplace/perception.py` | Depth camera, back projection, object detection and grasp axis |
| `pickplace/planner.py` | Collision checker, RRT-Connect, shortcutting |
| `pickplace/robot.py` | Controller, the pick and place loop, contact monitor |
| `scripts/evaluate.py` | Benchmarks that produce `results/` |

## What I would do next

- Replace the PCA grasp step with a learned grasp detector (that is the
  next project).
- Add depth noise, camera calibration error and random friction and mass,
  then measure how far the success rate drops.
- Port it to ROS 2: perception as a node publishing grasp poses, MoveIt 2
  for planning, ros2_control for the joints. Not done here.
