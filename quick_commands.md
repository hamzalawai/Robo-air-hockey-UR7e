# Station commands for Robo-air-hockey

## Guided station startup

From the project directory inside the lab `ros2` distrobox, use one visible terminal.
Stop any previous camera, MoveIt, prediction, or play launches first. You can leave
the lab driver running. The guide starts it if needed.

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch airhockey_bringup station.launch.py
```

1. Check both live feeds in RViz. **Wrist color** shows the RealSense and
   **Webcam debug** shows the overhead webcam. Press **Enter** when both are visible.
2. Puck tracking starts on the overhead feed. Check that the green outline cuts across both corners beside the robot goal. The circles show the striker footprint. Verify clearance from the physical rails before play.
   Press **Enter** to start pickup at 20%.
3. Follow the pickup prompts in the launch terminal. At **PLACE HEIGHT**, use
   `d 2` or `u 2` to jog 2 mm. Press **Enter** at contact to save the height.
   If the speed request gets no reply after a retry, verify **20%** on the
   pendant and press **Enter**. The station checks live speed before pickup.
   At the grip prompt, `POS 74, OBJ 3` means the fingers reached the new cube's
   grip setting without detecting contact. Check that the cube is held before
   confirming the lift, or press **q** to abort.
4. Enter **1** for Defense or **2** for Offense. Offense blocks incoming shots
   and looks for a timed return into the far goal, directly or off a side rail.
   Offense starts a goalward swing from the current striker pose when it has room
   to accelerate and follow through inside the box. A moving puck gets a timed
   intercept. For a parked puck the arm swings as soon as its path checks pass.
   If the angle is too shallow or the striker is touching the puck, it takes a local
   backswing. If the puck stays on the robot’s half after a completed swing, the striker
   can reposition and hit again after one second. Incoming shots can still be blocked.
   Tracking loss or a puck pinned against a rail sends it back toward center.
   Choose **3** for **Offense Test**. For a close, slow puck it watches for 0.35 seconds before backing up. For other slow pucks it starts a backswing once observations have called for one for 0.16 seconds. A direct shot can start sooner. After a completed swing it watches for one second before trying again.
   Use **q** at the menu to exit. **Ctrl+C** ends the round and requests 20% pickup speed.

During play, a cancellation unanswered for one second clears queued targets.
For a stuck goal at a verified stationary endpoint, it asks the controller to hold
that same position once. After confirmation, the controller waits for a fresh target.
If confirmation fails or a second goal gets stuck within ten seconds of a replacement,
the round ends. The terminal and the saved timing report show the outcome and goal ID.

### Start gameplay with the striker already placed

To adjust Z first, keep the driver and MoveIt running, stop gameplay, and set
the pendant to 20%. Hold the striker upright inside the green box. From the
repository root in the ROS terminal, run:

```bash
source install/setup.bash
ros2 run ur7e adjust_height
```

At the first prompt, press Enter if the saved placement is from this same grip,
or enter the measured gap between the striker bottom and the playing surface in mm.
Use `u 2` or `d 2` to move up or down 2 mm. Press Enter to save the measured height.
`q` leaves the striker at its current height and discards the save.

With the gripper holding the striker still, upright and at playing height inside
the green box, run this from the project directory in the lab `ros2` distrobox.

```bash
source install/setup.bash
ros2 launch airhockey_bringup gameplay.launch.py
```

The mode menu opens immediately. Select **1** for Defense, **2** for Offense, **3** for Offense Test, or **q** to exit.
All three modes use the current wrist height and orientation and reuse the table registration.
Ctrl+C ends the round and requests 20% pickup speed. Offense Test recordings use the `bags/offense_test_*` prefix. Offensive rounds are saved under
`bags/offense_*` and include the predicted contact windows and any rejected swings.
The round summary counts staging, wind-ups, redirects, swings, recovery and defensive fallback.

If calibration is delayed, the terminal stays open until a fresh fit passes.
If the held striker leaves the green box during play, the controller drops its puck targets and checks
a slow, straight return to the nearest position 2 mm inside the box. It resumes
on a new puck frame after stationary feedback confirms re-entry. A rejected
return leaves puck tracking paused and logs the reason. Stop gameplay with Ctrl+C
and confirm 20% on the pendant before supervised repositioning.

## Defense after placement

Run each terminal inside the `ros2` distrobox, from the project directory, with
`source /opt/ros/humble/setup.bash && source install/setup.bash`. Keep the
driver, cameras, MoveIt and play box running. Finish `pick_striker --place`
and save the contact height at the 20% pickup setting.

After rebuilding airhockey_bringup, restart the overhead vision launch to load
the updated puck filter. Stop the old vision launch with Ctrl+C first.

```bash
ros2 launch airhockey_bringup vision.launch.py rviz:=true \
  camera_pose_path:="$PWD/src/vision/calibration/camera_pose.yaml"
```

Stop any old live prediction launches with Ctrl+C, then start one in its own terminal.

```bash
ros2 launch airhockey_bringup prediction.launch.py
```

With the arm stationary and the previous play controller stopped, run this in
a second sourced terminal. It requests the approved **90%** defense slider, verifies the
driver feedback, and starts the arm controller.

```bash
bash tools/start_defense.sh
```

Live prediction reads the clipped striker-center polygon from the same
ur7e configuration as the arm. Incoming blocks can change depth and lateral
position. A freshly observed stationary puck on our half gets a contact
approach inside the box. On the opponent's half the ready position shades
toward the puck while keeping a centered shot within reach of the striker. At Defense
startup, the controller should report `50% joint velocity, 50% acceleration, <= 0.20 m/s`.
The speed cap is nominal, before the driver applies the pendant slider.

While the striker is settled at its ready position, the controller checks possible
blocks in eight directions. The predictor can use these travel times as soon as
they arrive. You can start shooting as soon as defense is ready. The trace report
shows how many positions were precomputed and the forecast error at three lead times.

Stop the controller with Ctrl+C. With the arm stopped, restore **20%** before
the next pickup or home move.

```bash
ros2 service call /io_and_status_controller/set_speed_slider ur_msgs/srv/SetSpeedSliderFraction \
  '{speed_slider_fraction: 0.20}'
ros2 topic echo --once /speed_scaling_state_broadcaster/speed_scaling std_msgs/msg/Float64
```

To measure a round, use another sourced terminal. Start the recorder before
the shots, then stop it with Ctrl+C and run the last command.

```bash
ros2 param set /puck_tracker_node trace_timing true
ros2 param set /trajectory_predictor_node trace_timing true
ros2 param set /intercept_planner_node trace_timing true
BAG=bags/defense_$(date +%Y%m%d_%H%M%S)
bash tools/record_shots.sh "$BAG"
python3 tools/measure_latency.py "$BAG"
```

### One-command traced defense round with the overhead webcam

After placement, leave one overhead vision launch, one live prediction launch, the driver,
MoveIt and play box running. From a sourced ROS terminal at the station, with the arm's
area clear, run:

```bash
python3 tools/trace_defense.py
```

This starts live motion after a fresh accepted webcam calibration and after the
recorder subscribes to live timing, paddle targets and joint states. It checks
driver feedback at 90%. The script verifies the saved samples after the bag closes.
Press Ctrl+C once to stop the controller, request and check 20%, close the bag and
print the timing and crossing reports. Each run gets a new directory under `bags/`.
For a short image-diagnostic run add `--images` with vision launched with
`record_images:=true`. Raw 1080p BGR at 30 fps is about 187 MB/s before storage
overhead, and can change the timing being measured.
