# Results

Run on 2026-12-10, 4 CPU threads, MuJoCo simulation, total wall time 84 s.

## Perception (overhead depth camera, 320 x 240)

900 objects in 300 random scenes. Detected: 900 (100.0%).

| shape | objects | median xy error (mm) | 95th pct xy error (mm) | median yaw error (deg) | 95th pct yaw error (deg) | median width error (mm) |
|---|---|---|---|---|---|---|
| box | 600 | 0.47 | 0.92 | 0.60 | 9.44 | -0.0 |
| cylinder | 300 | 0.53 | 1.04 | n/a | n/a | -2.9 |

## Full pick and place

60 scenes, 180 pick attempts (3 objects per scene: two boxes, one cylinder).

- Grasp success: 180 of 180 (100.0%)
- Placed in tray: 180 of 180 (100.0%)
- The wall stands between the pick zone and the tray. A straight joint space move from lift to tray would have hit it (or the tray) in 180 of 180 transfers (100%), so a planner is needed.
- Picks where the arm or the held object touched the wall during execution: 0 of 180.
- Picks where the arm, fingers or held object touched the tray rim (or the fingers touched the tray floor): 0 of 180.
- Planning time per pick (both RRT-Connect calls plus shortcutting): median 0.08 s, max 0.20 s
- Simulated time per scene: median 78 s for three objects
