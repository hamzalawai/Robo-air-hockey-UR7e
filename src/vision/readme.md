# Vision

The overhead **USB webcam** (Tewiky, 1920 × 1080 MJPEG at 30 fps) is plugged into the
**lab PC**. `puck_tracker_node` reads it, finds the puck and publishes the filtered
position and velocity on `/vision/puck_state` in the `table` frame. Everything runs in
the lab's `ros2` distrobox (ROS 2 Humble, OpenCV 4.5 with ArUco). Run the commands
below from the repository root inside the distrobox, after
`source /opt/ros/humble/setup.bash && colcon build && source install/setup.bash`.

Setting this up for another robot or lab station: follow
[docs/usb-camera-setup.md](../../docs/usb-camera-setup.md) step by step.

All camera code opens the webcam through [vision/usb_camera.py](vision/usb_camera.py),
so everything uses the mode the lens was calibrated in. `device: auto` finds the
webcam by its `/dev/v4l/by-id/*USB_CAMERA*` name, so it is not confused with the
wrist RealSense, whose `/dev/video*` numbers change when either camera is re-plugged.
Only one program can use the webcam at a time.

## Check the overhead stream

```bash
ros2 run vision check_camera              # or: python3 src/vision/vision/check_camera.py /dev/video0
```

It should print `PASS ... 1920x1080 at ~30 fps`. In dim light the webcam lowers its
frame rate on its own; turn the lights on.

To look at the image, run `ros2 run vision usb_camera_node` and add
`/usb_cam/image_preview` (960 × 540) or `/usb_cam/image_raw` (1920 × 1080) as an
**Image** display in RViz, or open `ros2 run rqt_image_view rqt_image_view`. Stop it
before starting the tracker or a calibration script.

## Calibrate the camera lens (intrinsics)

[calibration/intrinsics.yaml](calibration/intrinsics.yaml) already holds a 1920 × 1080
calibration (0.74 px RMS) made from checkerboard photos on Windows. Redo it only if
the focus, zoom or resolution changes. The board is **9 × 6 squares of 23 mm**
(8 × 5 inner corners); change `INNER_CORNERS_*` and `SQUARE_SIZE_MM` in
[calibrate_intrinsics.py](calibration/calibrate_intrinsics.py) if you print another.

| Where | Command |
| --- | --- |
| Lab PC, live webcam | `python3 src/vision/calibration/calibrate_intrinsics.py` |
| Lab PC, saved photos | `python3 src/vision/calibration/calibrate_intrinsics.py --images src/vision/calibration/images` |
| Windows, saved photos | `python src\vision\calibration\calibrate_intrinsics_windows.py` (needs `pip install numpy opencv-python`) |

Live mode saves sharp, varied views to `calibration/images/` while you move the
board through the center, edges and corners at different distances and tilts.
Photos taken elsewhere must be 1920 × 1080, unmirrored, with the same focus and
zoom. If you calibrate on Windows, copy the new `intrinsics.yaml` to
`src/vision/calibration/` on the lab PC and rebuild `vision` (the launch file uses
the installed copy by default).

The OpenCV YAML holds `camera_matrix`, `distortion_coefficients`, `image_width`,
`image_height` and `rms_reprojection_error`.

## Calibrate the camera pose (extrinsics)

[calibration/calibrate_extrinsics.py](calibration/calibrate_extrinsics.py) uses the
intrinsics and all eight corners of two ArUco markers (`DICT_4X4_50`) seen across 15
frames. Keep the webcam fixed in its play mount. The markers must lie **flat** on the
rails and share a plane. Measure their XY centers relative to the center of the
playing surface, with +X pointing toward the opposing goal. +Y is to the left when
standing behind the robot's goal and looking across the table.

Fill in [calibration/marker_layout.yaml](calibration/marker_layout.yaml) (every
`null`). Enter lengths and positions in meters. Measure the marker side across the
outer black border. Measure the tag surface's vertical height above the playing
surface for `rail_height_m`. The horizontal wall thickness is a different
measurement. Set each rotation in degrees counterclockwise from a print with its
right toward table +X and its top toward table +Y. The same file is used by the
wrist RealSense below, so both cameras agree on where the table is.

```bash
python3 src/vision/calibration/calibrate_extrinsics.py --layout src/vision/calibration/marker_layout.yaml
```

If you need new tags, run
`python3 tools/generate_aruco_markers.py --size-mm 50 --out markers.svg`.
Print at full size and measure the black border before recording `marker_side_m`.

- `camera_pose.yaml` contains the `table` → `overhead_camera` transform, puck
  plane height, capture size and RMS pose reprojection error.
- `camera_pose_debug.png` shows the detected markers and projected table axes.

Check the debug axes and place the puck at known points on both halves to verify
the projected coordinates. Recalibrate after moving the camera or the table. The
vision launch publishes the saved transform. For a separate TF check, the
calibration script also accepts `--publish-saved`.

## Locate the table from the robot (wrist RealSense)

The wrist RealSense finds the same two tags and, through the robot's own TF, gives
`base_link -> table`. Together with the webcam's `table -> overhead_camera` above,
that places the webcam in `base_link` wherever it is mounted and for any robot with a
calibrated wrist camera. It replaces the hand-measured point pairs of
`table_to_base_calibrator`.

```bash
ros2 launch ur7e pick.launch.py                 # RealSense + wrist TF + MoveIt
# move the arm so the wrist camera sees BOTH tags (free drive, or home_arm), keep it still
ros2 run vision table_to_base_aruco --layout src/vision/calibration/marker_layout.yaml \
  --output table_to_base_live.yaml --camera-pose src/vision/calibration/camera_pose.yaml
```

It averages 15 frames, rejects the result if the arm moved, if a corner fits worse
than 5 mm (`--max-error`) or prints a warning if the table looks tilted by more than
5 deg. The output has the same format as `table_to_base_calibrator`, so pass it as
`table_registration:=` to `airhockey.launch.py`; with `--camera-pose` it also prints
and saves the webcam's pose in `base_link` (`overhead_camera_in_base`). While the arm
launch and `vision.launch.py` both run, TF has the full chain
`base_link -> table -> overhead_camera`.

Accuracy notes: the result is only as good as the wrist camera TF in
`ur7e/launch/pick.launch.py` (measured by hand; check it by touching a tag corner
with the gripper) and the measured tag layout. With two small tags the fit is
tightest along the line between them, so heights far from that line are the least
certain (a few mm).

## Track the puck

Fill in the measured `puck_radius` in the shared table YAML. The
[vision parameters](../airhockey_bringup/config/vision.yaml) start with an HSV range
for a red puck and [camera.yaml](../airhockey_bringup/config/camera.yaml) sets the
1920 × 1080 / 30 fps capture. Set `hsv_low` and `hsv_high` for the actual puck under
the lab lighting (the webcam's white balance gives the image a warm cast).

```bash
ros2 launch airhockey_bringup vision.launch.py table_config:=$PWD/table_live.yaml \
  camera_pose_path:=$PWD/src/vision/calibration/camera_pose.yaml
# add record_images:=true to publish the frames on /vision/overhead/image_raw
```

Check that a stationary puck reports the expected table coordinates. Test a
straight shot, a bank shot and a brief occlusion. The timestamp marks when OpenCV
delivers the frame on the lab PC, so it is on the same clock as prediction.

See [USB webcam setup](../../docs/usb-camera-setup.md#8-run) for the ROS launch commands.
