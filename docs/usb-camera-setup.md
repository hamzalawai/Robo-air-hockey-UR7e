# Overhead USB camera for any robot in the lab

This sets up a USB webcam above an air hockey table (or any flat workspace) and works
out where the webcam is relative to **your** robot's `base_link`. You can mount the
webcam anywhere it sees the table. Nothing has to be measured between the webcam and
the robot: two ArUco tags on the table are seen by both the webcam and the robot's
wrist RealSense, and the transforms chain:

```
base_link ──(wrist RealSense sees the tags)──► table ──(webcam sees the tags)──► overhead_camera
```

Result: `base_link -> overhead_camera` in TF (and in a YAML file), plus the puck
tracked by the webcam on `/vision/puck_state` in the `table` frame.

Tested on the EE106A lab PCs: UR7e, wrist Intel RealSense D435i, the lab's `ros2`
distrobox (ROS 2 Humble, OpenCV 4.5.4), Tewiky 1080p USB webcam.

## What depends on what

| Redo this... | ...when this changes | Command (step) |
| --- | --- | --- |
| Lens intrinsics | a different webcam unit or model, or its focus/zoom/resolution | `calibrate_intrinsics.py` (3) |
| Tag layout | the tags are moved on the table | edit `marker_layout.yaml` (4) |
| Webcam pose | the webcam or the table moves | `calibrate_extrinsics.py` (5) |
| Wrist camera mount | a different robot / RealSense mount | `cam_*` args of `pick.launch.py` (6) |
| Table registration | the robot or the table moves | `table_to_base_aruco` (7) |

## 0. You need

- This repository in your lab workspace, and the lab `ros2` distrobox. Run every
  command below inside it, from the repository root.
- A USB webcam (UVC, which nearly every webcam is) that sees the whole table from above.
- Two printed ArUco tags from `DICT_4X4_50` (IDs 0 and 1 by default), lying **flat**
  on the table or rails, both visible to the webcam and, from one arm pose, to the wrist
  camera. Far apart is better (opposite ends of the table).
- A wrist-mounted RealSense and the lab UR driver (`ros2 run ur7e_utils enable_comms`).

```bash
python3 tools/generate_aruco_markers.py --size-mm 60 --out markers.svg   # print at 100 % scale
```

## 1. Build

```bash
source /opt/ros/humble/setup.bash
colcon build            # plain build; this workspace is not set up for --symlink-install
source install/setup.bash
```

## 2. Plug in the webcam and check it

```bash
ros2 run vision check_camera        # expect: PASS ... 1920x1080 at ~30 fps
ros2 run vision usb_camera_node     # view /usb_cam/image_preview in RViz (Add > By topic > Image)
```

`device: auto` finds the webcam by its `/dev/v4l/by-id` name and never picks the
RealSense. If you have several webcams, pass the device explicitly
(`ros2 run vision check_camera /dev/video2`, `--device /dev/video2` for the calibration
scripts, and `camera.device: /dev/video2` in `src/airhockey_bringup/config/camera.yaml`
for the tracker).
Only one program can use the webcam at a time; stop `usb_camera_node` before the next steps.

**Another webcam model.** Everything runs at 1920 × 1080 MJPEG, 30 fps. If
`check_camera` says the camera "gave" another size or codec, find a mode it supports
(`v4l2-ctl -d /dev/video0 --list-formats-ext` on the host), set `WIDTH, HEIGHT, FPS` in
`src/vision/vision/usb_camera.py` and the same numbers in
`src/airhockey_bringup/config/camera.yaml`, rebuild, and redo step 3 at that size.
In dim light many webcams drop their frame rate on their own; turn the lights on.

## 3. Lens intrinsics (once per webcam)

`src/vision/calibration/intrinsics.yaml` is for **our** Tewiky webcam at 1920 × 1080.
Another webcam, even the same model, needs its own. Print a checkerboard; the script is
set to 9 × 6 squares of 23 mm (8 × 5 inner corners). Change `INNER_CORNERS_*` and
`SQUARE_SIZE_MM` at the top of the script for another board.

```bash
python3 src/vision/calibration/calibrate_intrinsics.py      # live: move the board around
# or from photos (also works on Windows: calibrate_intrinsics_windows.py)
python3 src/vision/calibration/calibrate_intrinsics.py --images path/to/photos
colcon build --packages-select vision                        # installs the new intrinsics
```

Aim for an RMS reprojection error under about 1 px. Cover the center, edges and corners
of the image at different tilts and distances.

## 4. Measure the tag layout (once per table)

Fill in every value in `src/vision/calibration/marker_layout.yaml`. The **table frame**
has its origin at the center of the playing surface, +x toward the opponent's goal (away
from the robot), +y to the left when standing behind the robot's goal, +z up.

| Key | Meaning |
| --- | --- |
| `marker_side_m` | outer black square of the printed tag |
| `rail_height_m` | tag surface above the playing surface |
| `puck_thickness_m` | puck height (the tracker uses the puck's top face) |
| `markers[i].center_xy_m` | tag center in the table frame |
| `markers[i].rotation_deg` | 0 = tag upright when standing behind the robot's goal; counterclockwise positive |

Both calibration tools refuse to run and name every value that is still missing.

## 5. Webcam pose (whenever the webcam or the table moves)

With the webcam in its final mount and both tags visible:

```bash
python3 src/vision/calibration/calibrate_extrinsics.py --layout src/vision/calibration/marker_layout.yaml
```

It writes `src/vision/calibration/camera_pose.yaml` (`table -> overhead_camera`) and
`camera_pose_debug.png`. Open the PNG: the drawn axes should sit on the table with x along
it. The tag reprojection error must be under 2 px.

## 6. Wrist camera mount (once per robot)

`src/ur7e/launch/pick.launch.py` publishes where the RealSense sits on the wrist. The
`cam_x/y/z/qx/qy/qz/qw` arguments are `wrist_3_link -> camera_depth_optical_frame`
(our defaults: `-0.025 0.13 0.0`, no rotation, from lab 5). Use your own robot's values,
for example from your lab 5 `static_tf_transform.py`:

```bash
ros2 launch ur7e pick.launch.py cam_x:=-0.025 cam_y:=0.13 cam_z:=0.0
ros2 run tf2_ros tf2_echo wrist_3_link camera_depth_optical_frame   # should echo your values
```

The launch opens whichever RealSense is connected; pin one with
`serial_no:="'<serial>'"` if a station has two (`rs-enumerate-devices -s` lists them).
The table registration below is only as accurate as this mount. A quick check: touch a
tag corner with the gripper tip and compare with the corner the camera reports.

## 7. Locate the table from the robot (whenever the robot or the table moves)

Keep `pick.launch.py` running. Move the arm so the wrist camera sees **both** tags
(free drive, `ros2 run ur7e_utils freedrive`, or `ros2 run ur7e home_arm`), then hold it still:

```bash
ros2 run vision table_to_base_aruco \
  --layout src/vision/calibration/marker_layout.yaml \
  --output table_to_base_live.yaml \
  --camera-pose src/vision/calibration/camera_pose.yaml
```

It prints the table center and the **webcam position in `base_link`**, and writes
`table_to_base_live.yaml` (`base_link -> table`, plus `overhead_camera_in_base`). It
refuses the result if the arm moved, or if a tag corner fits worse than 5 mm, and warns
if the table looks tilted by more than 5 deg (usually a mistake in the layout).

## 8. Run

```bash
# overhead tracking (webcam -> /vision/puck_state, TF table -> overhead_camera)
ros2 launch airhockey_bringup vision.launch.py table_config:=$PWD/table_live.yaml \
  camera_pose_path:=$PWD/src/vision/calibration/camera_pose.yaml
# robot side: publishes base_link -> table from step 7
ros2 launch airhockey_bringup airhockey.launch.py enable_motion:=true \
  table_config:=$PWD/table_live.yaml table_registration:=$PWD/table_to_base_live.yaml \
  arm_config:=$PWD/ur7e_live.yaml
```

`table_live.yaml` is a copy of `src/airhockey_bringup/config/table.yaml` with your table's
inside dimensions and puck radius. Set the puck colour (`hsv_low`, `hsv_high`) in
`src/airhockey_bringup/config/vision.yaml` under your lab lighting.

### Using it from your own code

With both launches running, any node can look up the webcam in the robot frame:

```bash
ros2 run tf2_ros tf2_echo base_link overhead_camera
```

or use the saved numbers in `table_to_base_live.yaml` (`overhead_camera_in_base`) and
`camera_pose.yaml` without running this project's nodes.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `cannot open /dev/...` | another program (usb_camera_node, the tracker, a calibration) has the webcam; or it is unplugged |
| `gave 1280x720 'YUYV', expected 1920x1080 MJPG` | another webcam model: see step 2 |
| `check_camera` FAIL at ~15 fps | dim light (webcam auto exposure) |
| `table_to_base_aruco`: "tags seen in the last frame: []" | the wrist camera does not see the tags: raise the arm, check lighting and that tags are DICT_4X4_50 |
| "no TF base_link -> camera_color_optical_frame" | `pick.launch.py` not running, or an old version (it must publish the RealSense TF) |
| corner error above 5 mm | wrong `marker_side_m`, a tag's `center_xy_m`/`rotation_deg` swapped or mis-measured, or a tag not flat |
| puck reported in the wrong place | redo step 5 after moving the webcam; check `puck_thickness_m` and the HSV range |
