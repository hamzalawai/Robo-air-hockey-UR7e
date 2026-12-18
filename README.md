# Robot Air Hockey

Can a robotic arm play air hockey against a person? In this project, we use a 6 DOF UR7e robotic arm to play air hockey. An overhead camera tracks the puck. The software predicts where direct and bank shots will go, moves the striker to block, and looks for a timed return toward the opposite goal. A wrist-mounted RealSense camera helps the arm pick up the striker and place it on the table at startup.

## Try it in a browser

The simulator uses the project's puck model, tracking filter, and planner. It runs locally with Python and needs no ROS, camera, or robot. From the repository root:

**Linux and macOS**
```bash
python3 -m pip install numpy pyyaml
PYTHONPATH=tools:src/prediction:src/vision python3 tools/play_sim.py
```

**Windows PowerShell**
```powershell
python -m pip install numpy pyyaml
$env:PYTHONPATH = 'tools;src/prediction;src/vision'
python tools/play_sim.py
```

Open [the simulator](http://127.0.0.1:8765). Choose a direct or bank shot and watch the puck estimate, predicted path, and paddle. Turn off autopilot to control the paddle yourself. Stop the server with Ctrl+C.

## How it works

| Stage | ROS 2 package | Role |
| --- | --- | --- |
| Track | [`vision`](src/vision) | Uses camera calibration, color segmentation, and a Kalman filter to estimate puck position and velocity in table coordinates. |
| Plan | [`prediction`](src/prediction) | Models wall bounces and selects a block or a timed strike based on puck motion and arm feedback. |
| Move | [`ur7e`](src/ur7e) | Handles pickup and placement, checks gameplay targets and planned paths, and sends trajectories through MoveIt. |
| Integrate | [`airhockey_msgs`](src/airhockey_msgs) and [`airhockey_bringup`](src/airhockey_bringup) | Define the shared message types, launch files, and configuration. |

The table frame is centered on the playing surface and uses meters. The vision and planning nodes work in that frame. The arm controller transforms targets into the robot's base frame.

## Run the ROS 2 demo

In a ROS 2 Humble environment with colcon, NumPy, and PyYAML, run from the repository root:

```bash
colcon build --packages-select airhockey_msgs prediction
source install/setup.bash
ros2 launch ./src/airhockey_bringup/launch/prediction.launch.py demo:=true enable_strike:=true
```

In a second sourced terminal, run `ros2 topic echo /airhockey_demo/prediction/paddle_target` to see decisions from synthetic puck tracks. The demo uses isolated topics and starts no arm controller.

## Calibrate a physical setup

Live play uses ROS 2 Humble, a compatible UR driver and MoveIt setup, an overhead camera, and a wrist RealSense for pickup. The project station also uses course-specific driver utilities. Use the checked-in geometry and camera settings as examples. Measure your table and play bounds and generate a fresh table-to-robot transform before enabling motion.

- [USB webcam setup and table registration](docs/usb-camera-setup.md)
- [Optional Jetson and IMX219 camera pipeline](src/vision/jetson-guide.md)
- [Arm integration and pickup](src/ur7e/README.md)
- [Guided station workflow](quick_commands.md)
- [Offline simulator, benchmarking, and latency analysis](docs/offline-development.md)
