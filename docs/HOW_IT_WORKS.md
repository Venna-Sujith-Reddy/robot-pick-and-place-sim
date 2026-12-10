# How it works, and what an interviewer will ask

Read this before an interview. Each part names the file, explains the idea in
plain words, and ends with the questions I expect.

The pipeline for one object is:

look (depth image) -> find objects -> pick a grasp -> inverse kinematics ->
plan a path over the wall -> move -> close gripper -> plan to the tray ->
move -> release -> lift.

## 1. The scene

File: `pickplace/scene.py`

A 5 joint arm I modelled myself (base yaw, shoulder, elbow, wrist pitch,
wrist roll) with a two finger parallel gripper. The fingers are two slide
joints tied together by an equality constraint, so they always move as a
pair. Each joint has a position servo (MuJoCo `position` actuator, a PD
controller with gain `kp`).

A wall sits between the pick zone and the tray. Without it a straight joint
move would work every time and there would be nothing to plan. With it, a
straight move from the pick zone to the tray hits the wall or the tray in
every one of the 180 transfers I measured.

**Q: Why 5 joints and not 6 or 7?** For top down grasps the gripper only
needs a position (3 numbers) plus a rotation around the vertical axis (1
number). Pointing straight down is one more constraint that the wrist pitch
takes care of. Five joints is the smallest arm that does that. A 6 or 7 joint
arm would allow tilted grasps and has spare freedom to avoid obstacles, but
the IK gets redundant and needs an extra objective.

**Q: Why disable collisions between the arm links?** Neighbouring links
touch at the joints all the time in a simple model. Left on, those contacts
fight the servos and the arm stops tracking. Real arms are designed so links
cannot hit each other in their joint range, so turning those contacts off
matches reality better than leaving them on. I did it with MuJoCo's
`contype` and `conaffinity` bit masks: arm parts only collide with fixtures
and objects.

## 2. Perception from one depth image

File: `pickplace/perception.py`

1. Render a 320 x 240 depth image from the overhead camera.
2. Back project every pixel to a 3D point. With focal length `f` (from the
   vertical field of view) and principal point `(cx, cy)`:
   `x = (u - cx) * depth / f`, `y = -(v - cy) * depth / f`, then rotate and
   shift by the camera pose.
3. Keep points more than 4 mm above the table inside the pick zone.
4. Connected component labelling splits them into objects.
5. For each object keep its top surface (within 6 mm of its highest
   point). The centroid is the grasp centre.
6. Principal component analysis (PCA) of those top points: the eigenvector
   with the smaller eigenvalue is the short axis. The fingers close along
   it, because the short side is the one that fits in the gripper.

Only depth is used, no colour, so the same code works on a real depth camera
such as a RealSense once the camera pose is calibrated.

Measured on 900 objects: median position error 0.5 mm, median yaw error
0.6 degrees for boxes. The 95th percentile yaw error is 9.4 degrees. That
tail comes from boxes whose top is close to square, where the long and
short axes are nearly the same length and PCA cannot tell them apart well.
It does not hurt grasping because a nearly square box fits either way.

**Q: What breaks this?** Objects touching each other (connected components
merges them into one blob), shapes that are not convex (an L shape's
centroid can fall in empty space), clutter piled up, and noisy or missing
depth on shiny or dark surfaces. That is the reason for the third project, a
learned grasp detector.

**Q: Why is the cylinder width 3 mm short?** A cylinder's top edge is a
circle, and pixels at the rim sample the side or the table. The 6 mm top
surface band drops them. It does not matter for grasping.

## 3. Inverse kinematics

File: `pickplace/kinematics.py`

Damped least squares (also called Levenberg Marquardt):
`dq = J^T (J J^T + lambda^2 I)^-1 e`, where `e` stacks the position error
and the orientation error (axis times angle), and `J` is the 6 x 5 Jacobian
from MuJoCo. The damping `lambda` keeps the step finite near singular poses
where plain `J^-1` blows up. Steps are clipped to 0.3 rad so it does not
jump.

Local methods depend on the start. So I compute a start point
analytically: base yaw from `atan2(y, x)`, then shoulder and elbow from the
law of cosines on the two link triangle (elbow up), wrist pitch so the
gripper points down. That seed is usually within a few millimetres, and
DLS polishes it.

A solution counts if it is within 1 mm and 0.5 degrees.

**Q: Why the Jacobian came out zero at first?** `mj_jac` needs `mj_comPos`
to have been run after `mj_kinematics`. I only ran kinematics, so the
Jacobian was all zeros and IK never moved. Worth mentioning as a debugging
story.

**Q: Analytic or numeric IK?** Analytic is exact and fast but specific to one
arm. Numeric works for any arm and for extra constraints. I use both: the
analytic answer as the seed, the numeric one to finish.

## 4. Motion planning over the wall

File: `pickplace/planner.py`

**Collision checking.** A separate copy of the MuJoCo model. To test a joint
vector, write it in, run forward kinematics and MuJoCo's collision detection,
and see if any arm or finger geometry touches a fixture or another object.
Fixtures get a 2.5 cm safety margin. While carrying, the held object is
attached to the hand and checked too, so the box cannot clip the wall even
when the arm clears it.

A straight segment is checked by sampling every 0.04 rad of the largest
joint change.

**RRT-Connect** (Kuffner and LaValle, 2000). Grow one random tree from the
start and one from the goal in joint space. Each step: sample a random
joint vector (10% of the time use the other tree's root, the goal bias),
extend one tree toward it by 0.25 rad, then let the other tree try to
connect to the new node in a straight line. When they meet, join the two
branches into a path. First it tries the straight line, in case there is no
obstacle.

**Shortcutting.** RRT paths zigzag. Pick two random points on the path; if
the straight segment between them is free, cut out everything between. 80
rounds. This often turns 20 waypoints into 3 or 4.

Measured: median 0.08 s per pick for both planning calls together, max
0.24 s.

**Q: Why RRT and not A\* on a grid?** A grid over 5 joints at, say, 50 cells
each is 300 million cells. Sampling based planners do not build the whole
space; they only explore where they need to.

**Q: Is the path optimal?** No. RRT-Connect finds a path, not the shortest.
Shortcutting helps a lot in practice. RRT\* would converge to the shortest
but is slower. For pick and place in a fixed cell a common industry trick is
to precompute a few good routes (a roadmap) and plan only the short ends.

**Q: Why plan in joint space and not Cartesian space?** The obstacles are
simple in Cartesian space, but the arm is not a point: every link has to
clear the wall. In joint space the whole arm is one point, and collision
checking answers whether that point is free.

## 5. Executing the motion

File: `pickplace/robot.py`

Each path segment is timed with a minimum jerk profile
`s(t) = 10t^3 - 15t^4 + 6t^5`, which starts and stops with zero velocity and
zero acceleration, so there are no jolts that shake the object loose. Peak
speed is capped (1.2 rad/s while carrying).

Vertical moves (down to grasp, up after) use a chain of 12 IK solutions along
the line, so the fingertips go straight down instead of swinging.

**Gravity compensation.** Each step adds the joint torques that cancel the
arm's own weight (`qfrc_bias`). Without it the position servos sag by about
1 cm at full reach, and in my first runs the fingertips brushed the tray
floor and a carried box clipped the top of the wall. Real arm controllers do
the same thing. The held object's weight is not compensated.

**Grasp.** Go to 10 cm above the grasp, go straight down to 2.2 cm below the
object's top (never lower than 2 mm above the table), close, lift, and count
it as grasped if the object rose with the hand.

**Place.** Plan to 12 cm above a slot in the tray, go down until the object
is about 8 mm above the tray floor, open the fingers only a little (a wide
open gripper hits the tray rim or the object placed before), lift, then open
fully. The place height only uses what the camera measured: the object
stood on the table, so its bottom was `grasp_z` below the grasp point.

## 6. How I measure it

File: `scripts/evaluate.py`

- 300 random scenes for perception alone: detection rate, position and yaw
  error against the true pose from the simulator.
- 60 random scenes with 3 objects each for the full loop: grasp success,
  placed in tray, planning time, whether a straight move would have hit the
  wall, and a contact monitor that counts every simulation step in which
  the arm, the fingers or the held object touch the wall or the tray rim.

The simulator's true poses are used only to score the result, never to
decide what the robot does.

Latest numbers are in `results/summary.md`.

**Q: Would this work on a real robot?** The structure would, but expect
these gaps: real depth is noisy and has holes; calibration errors between
camera and arm add a few millimetres; friction and object mass are unknown;
real objects are not perfect boxes. The fixes are a hand eye calibration
step, a grasp detector trained on real or randomised data, force sensing to
detect a failed grasp, and a retry loop.

**Q: ROS2?** Not used here. The parts map directly onto it: the camera
would publish a depth image topic, perception would be a node that
publishes grasp poses, MoveIt 2 would do IK and planning, and
`ros2_control` would run the joint servos.
