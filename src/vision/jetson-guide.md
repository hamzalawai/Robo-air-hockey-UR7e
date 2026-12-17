# Jetson and IMX219 overhead camera

The Jetson captures frames through its CSI camera and estimates puck state. It sends those estimates over UDP to the ROS 2 workstation. The workstation republishes the same tracking topics used by the USB webcam pipeline.

On a Jetson with a working IMX219 Argus/GStreamer capture pipeline, install the system Python bindings for GStreamer, OpenCV, NumPy, and PyYAML. Use the same `table_live.yaml` and measured [ArUco marker layout](calibration/marker_layout.yaml) on both computers.

From the repository root on the Jetson, check capture and calibrate the camera at its operating resolution:

```bash
python3 src/vision/vision/check_camera_imx219.py
python3 src/vision/calibration/calibrate_intrinsics_imx219.py
python3 src/vision/calibration/calibrate_extrinsics_imx219.py
python3 src/vision/vision/check_camera_imx219.py --detect
```

Adjust the puck detection settings using the camera check output. Start the tracker on the Jetson:

```bash
python3 src/vision/vision/jetson_tracker_imx219.py --table-config table_live.yaml
```

On the workstation, build and source the ROS 2 workspace. Check the link and then start the receiver:

```bash
python3 -m vision.link_imx219 --jetson-host 192.168.55.1
ros2 launch airhockey_bringup vision_imx219.launch.py table_config:="$PWD/table_live.yaml"
```

The address in this example is the default for the Jetson end of the USB device link. Set `jetson_host:=<address>` if your link uses a different address. Run one overhead pipeline at a time since both publish to the same topics. Inspect `/vision/imx219/status` for capture rate and dropped frames. Check the actual field of view and end-to-end latency on your setup before relying on it for play.
