# ur7e: arm motion (Part 3)

This package runs striker pickup and placement, then converts a
`PaddleTarget` or a manual point into checked MoveIt trajectories.
`ArmStatus` reports arm readiness and paddle position to prediction.

The UR7e holds the striker (a disk with a foam cube on top, blue square on the
cube) in its Robotiq Hand-E gripper the whole time. Every session starts with an
automatic pick-and-place using the **wrist RealSense**; play itself uses the
second (overhead) camera. See [live play](../../quick_commands.md#guided-station-startup)
for the integrated launch and the configuration it needs.

## Layout

The structure follows our lab 5 `planning` package: an `ament_python` package
with `launch/` and `config/` installed to `share/`. As in the rest of the repo,
`*_node.py` / CLI files are thin ROS wrappers; the logic is in plain modules
(no `rclpy`) with `pytest` tests.

```
ur7e/
├── README.md
├── package.xml / setup.py / setup.cfg / resource/ur7e
├── config/
│   └── ur7e.yaml              # ALL tuning: safety box, gripper, striker/crease detection,
│                              #   pick, place, play, table boundary
├── launch/
│   ├── ur7e.launch.py         # MoveIt (ur_moveit_config) + arm_controller_node
│   └── pick.launch.py         # wrist RealSense + wrist->camera TF + detector (+ MoveIt)
├── ur7e/
│   ├── constants.py           # joint names, frames, MoveIt group, service/action names
│   ├── safety.py              # WorkspaceLimits: x/y box (+ optional convex region) + min z
│   ├── moveit_interface.py    # MoveItArm: plan → safety-check → execute (blocking API)
│   ├── arm_controller_node.py # NODE: PaddleTarget / goal_point → MoveItArm, publishes ArmStatus
│   ├── strike_motion.py       # contact timing and speed from a checked strike path
│   ├── gripper.py             # Robotiq Hand-E client over the URCap socket (pos/speed/force)
│   ├── gripper_tuner.py       # CLI: find the grip position for the foam cube
│   ├── striker_detector.py    # lib: blue square on the striker cube in the point cloud
│   ├── crease_detector.py     # lib: front point of the red goal crease
│   ├── striker_detector_node.py # NODE: wrist cloud → /striker/detection, /crease/detection
│   ├── pick_math.py           # lib: grasp heights, grasp yaw, quaternion/frame helpers
│   ├── pick_striker.py        # CLI: startup pick, --place on the crease (keeps holding)
│   ├── grip_store.py          # lib: saved play height/orientation + boundary files
│   ├── slide_y.py             # CLI: move the held striker along base_link y (+ --sweep)
│   ├── table_boundary.py      # lib: robot-half zone from the cloud (WIP, on hold)
│   ├── table_boundary_cli.py  # CLI: record the zone, show it in RViz (WIP, on hold)
│   ├── boundary_markers.py    # RViz markers for the zone
│   ├── move_to_point.py       # CLI: move the paddle to X Y Z once, then exit
│   ├── home_arm.py            # CLI: move to the home joint pose
│   ├── kinematics.py          # (future) own IK for high-rate streaming
│   └── motion_profile.py      # (future) velocity/accel-limited setpoint generation
└── test/                      # pytest: safety, detectors, pick math, boundary, grip store
```

## Startup: pick up the striker and put it on the crease

```
wrist RealSense cloud ──► striker_detector_node ──► /striker/detection (blue square)
                                                └──► /crease/detection (red crease front point)
pick_striker --place:
  0. open gripper; detect striker + crease from the start pose (must see both)
  1. close look: camera straight above the cube (same height, sideways only), detect again
  2. ONE trajectory: over the cube, then straight down slowly to the grip height
  3. close to grip position 74 for the new cube (speed 30, force 0)
  4. lift until the striker bottom is 10 cm above the lower table
  5. close look at the crease, move over its front point, lower to 6.9 cm (just touching)
  6. keep holding; save wrist height + orientation to ~/.ros/airhockey/striker_grip.yaml
```

## Play: how a goal becomes motion

```
PaddleTarget (table frame) ──TF table→base_link──► check measured zone ──┐
PointStamped /ur7e/goal_point ──TF──► reject if outside safety zone ──────┤  (x/y only)
                                                                          ▼
     MoveIt Cartesian path at play height and orientation
   1. wrist goal = (x, y, saved wrist z), saved wrist orientation
   2. plan: /compute_cartesian_path ONLY (straight line, no joint-space fallback)
   3. check: /compute_fk on EVERY trajectory point:
        inside the safety zone, never below the play height,
        tool rotation <= max_rotation_deg (1°) from the saved orientation
   4. run: FollowJointTrajectory → /scaled_joint_trajectory_controller
```

## Architecture choices

**1. Use the lab's MoveIt + trajectory-controller pipeline first.**
Same `compute_ik` / `compute_cartesian_path` / `plan_kinematic_path` /
`scaled_joint_trajectory_controller` stack as labs 3, 5 and 7. The controller
respects the pendant speed slider. Play uses the reported scaling to decide
when to dispatch a strike and whether it can reach the contact point in time.

**2. The striker never rotates and never changes height while held.**
The striker is round and just touching the table, so any tilt or dip would
press it into the table. During play every move is a straight Cartesian line
between poses with the **same** wrist orientation saved at placement. Play
uses Cartesian paths and checks the tool angle at each sampled trajectory
point. `play.max_rotation_deg` sets the allowed deviation from the saved
orientation and defaults to 1°. HOME goals target the center of the defense
line at play height.

**3. Heights come from the grip, not from the camera.**
The camera's depth is good to about ±1 cm at our distances, but the place needs
~1 mm. So place and play heights are defined as "striker bottom above the lower
table" and measured from the grip: when the gripper closes, the striker bottom
is on its support surface, so raising the wrist by X puts the bottom X up. The
camera is only used to tell *which* surface the striker started on (lower table
vs air hockey table, 6.6 cm apart). The final height was tuned by hand
(`--tune-place`) and the resulting wrist height is saved per session; the
controller refuses to move without a fresh file (< 6 h), because it belongs to
one grip.

**4. Check the whole path, not just the endpoint.**
`safety.py` defines an axis-aligned box in `base_link` (`x_min..x_max`,
`y_min..y_max`, `z ≥ z_min`), optionally intersected with a convex polygon
(the future table boundary). Goals are checked against it, and every planned
trajectory is FK-checked against it too. During the pick, `z_min` is a
fingertip floor above the table; while holding the striker, it's the striker
bottom at the place height.

**5. Enforce the measured play zone.**
Set `play.x_min/x_max` and `play.y_min/y_max` from the actual setup. A target
outside this zone is rejected. A strike also requires its staging point,
follow-through endpoint and planned path to fit the zone.

**6. Robust detection instead of tight color thresholds.**
The table has blue and red markings of its own, so color alone is never enough:
- *Striker*: blue blob, grouped in 3D, must be a 4 cm square, raised (nothing at
  its height right around it) and with a surface exactly 6.2 cm below it.
- *Crease*: red blob with a RANSAC circle fit; must be a one-sided arc (not a
  line, not a full circle) and the table must **end** behind its center (goal
  line). The closest such arc to the robot wins.
- Several look-alikes → no detection (never guess what to grab).
- Detections are averaged over 10 frames and must agree within 5 mm.

**7. A close look before grabbing.**
The open fingers clear the 4 cm cube by only ~4.5 mm per side, and the far
detection was off by up to 17 mm. So the arm first puts the **camera** straight
above the cube (keeping its current height, 22–35 cm) and detects again; the
residual wrist-camera bias (from the lab 5 transform) is a fixed
`center_offset` in the gripper frame. The same is done over the crease.

**8. Blocking API plus a background executor.**
`MoveItArm` methods block until their service or action finishes. The node is
spun by a `MultiThreadedExecutor` in a background thread, and the main thread
makes the blocking calls. One class serves the CLIs and the long-running node,
and there are no nested `spin_until_future_complete` deadlocks. Every service
call has a timeout. Trajectory timeouts account for the controller's reported
speed scaling.

**9. Latest goal wins.**
New targets overwrite a single slot. Expired or materially changed targets
stop queued or in-progress play motions. Goals within `goal_deadband` of the
position already reached are ignored.

**10. Plan in `base_link` and report play state in `table`.**
The prediction package speaks the table frame. `arm_controller_node` converts it
to `base_link` via the measured static transform supplied to live bring-up.
The workspace limits stay in `base_link`. The controller converts measured
positions back to `table` when publishing `ArmStatus`.

**11. Joint states are always indexed by name.**
`/joint_states` is not published in kinematic order and may include gripper
joints. `constants.UR_JOINT_NAMES` defines the order we use.

**12. Gentle gripper control instead of the staff toggle.**
`/toggle_gripper` only sends full open or full close **at full force**, which
would crush the foam cube. `gripper.py` talks to the same URCap socket
(port 63352) with an explicit position, speed and force.

## Manual pickup and sweep

Use the lab setup with `ros2 run ur7e_utils enable_comms`, the pendant's
external control program ready, and `EE106_UR_ROBOT_IP` set on the lab PC.
Make sure the wrist camera can see the striker and the full goal crease.
Use separate sourced terminals for the wrist launch and pickup command.

```bash
colcon build --packages-select airhockey_msgs ur7e && source install/setup.bash
CFG=install/ur7e/share/ur7e/config/ur7e.yaml

# startup (wrist camera must see the striker AND the whole red crease)
ros2 launch ur7e pick.launch.py
ros2 run ur7e pick_striker --yes --place --ros-args --params-file "$CFG"

# test motion of the held striker (arm_controller_node NOT running)
ros2 run ur7e slide_y --ros-args --params-file "$CFG"
ros2 run ur7e slide_y --sweep 0.59 0.70 --speed 0.15 --ros-args --params-file "$CFG"
```

See the [live play instructions](../../quick_commands.md#guided-station-startup)
for the launch that connects prediction, uses the measured table transform
and runs automatic pickup and placement before play.

Calibration tools (re-run only if hardware changes):

| Tool | Finds | Saves to `ur7e.yaml` |
|---|---|---|
| `gripper_tuner` | grip position for the foam cube | `gripper.grip_pos` |
| `pick_striker --tune-z` | grip height on the cube | `pick.palm_clearance` |
| `pick_striker --center-check` | x/y centering over the cube | `pick.center_offset_x/y` |
| `pick_striker --place` | place height (just touching), tuned by hand every run | saved per run to the play-height file; `place.bottom_height` only for `--no-tune` |
| `tf2_echo base_link wrist_3_link` | striker center at each side wall | `play.y_min/y_max`, `safety.y_min/y_max` |

Useful RViz displays (fixed frame `base_link`): `/striker/markers` (green box =
striker, red = rejected blue blobs), `/crease/markers` (cyan ball = place
point), `/striker/blue_points`, `/crease/points` (accepted crease only),
`/crease/red_points` (every red point in view, even when the crease is rejected).

## Lab verification

The November 25, 2026 logs show successful pickup and placement with the
striker held at 6.9 cm above the lower table, followed by sweeps between
base-frame y = 0.59 m and 0.70 m. The reported round trips took about 5.5 s
at both requested sweep speeds of 0.25 m/s and 0.30 m/s. Use measured
motion time when tuning strike deadlines.

On that setup, the gripper could report no contact and still complete a
placement. Visually confirm the hold during the supervised check. A new
session needs a fresh pick and place before play. If pickup stops early,
inspect the wrist detections in RViz. The lab logs recorded too few striker
detections, one crease misidentification, and one descent timeout.

### Checks for live play

- [ ] Measure the current `play.x_min/x_max` and confirm the y limits.
- [ ] Confirm fresh `/ur7e/arm_status` feedback and active controller scaling.
- [ ] Verify prediction-driven blocking, then timed strikes, on the robot.
- [ ] Record planning and motion latency at the lab's approved settings.

The merged wrist-camera table boundary is still experimental. The current
setup uses measured play bounds. Earlier tests used a 1.5 cm centering offset
for the lab wrist-camera transform. Recheck alignment if the mount changes.

## Next step for speed: streaming control

Once blocking works, measure how long a full goal-width sweep takes
(`tools/measure_latency.py`). If that's too slow for real shots, switch to
streaming:
- `kinematics.py`: an IK lookup table along the defense line.
- `motion_profile.py`: a trapezoid profile, retargeted every cycle.
- Send joint positions at 125–500 Hz to `forward_position_controller`.

`arm_controller_node` keeps the same inputs, outputs and safety rules, so the
rest of the system doesn't change.
