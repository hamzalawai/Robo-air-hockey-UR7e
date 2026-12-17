# Offline development

Run these commands from the repository root. The simulator, benchmarks, and
Gymnasium environment use the Python puck model, Kalman filter, and intercept
planner used by gameplay. They have no ROS or robot connection.

## Interactive simulator

```bash
export PYTHONPATH=tools:src/prediction:src/vision
python3 tools/play_sim.py --seed 7
```

Open [the simulator](http://127.0.0.1:8765) in a browser. Select a direct or
bank shot, or disable autopilot and move the paddle with the pointer or
arrow keys. The simulator shows the actual puck, the noisy estimate, the
predicted path, and the paddle. Strikes can be toggled. Use Ctrl+C in the
terminal to stop the server.

## Randomized benchmarks and Gymnasium

```bash
python3 tools/benchmark_sim.py --shots 1000 --seed 7
python3 tools/benchmark_sim.py --shots 1000 --seed 7 --block-only
```

The trial count is per shot family. Both runs use the same seeded shots if
the seed is unchanged. The benchmark varies incoming speed and angle,
simulated drag and restitution, measurement noise, delay, and dropped
observations. It reports simulated outcomes, paddle contacts, first forecast
errors, and the last available forecast at least 150 ms before the
uninterrupted puck would cross the defense line. Missing forecasts and
simulated episode timeouts are counted. The motion model uses a bounded
2D paddle and approximate disk contacts. Its outcomes measure software
behavior under those assumptions.

With seed 7 and strikes enabled, the 150 ms lead p95 crossing error was
7.8 mm for direct shots and 70.0 mm for banks. The 2,000 simulated trials
produced 464 scores. The same trials with blocking alone produced 329.
Bank-shot error remains a priority for recorded-shot calibration.

Install Gymnasium separately if you want to train an agent. The observation
contains estimated puck position and velocity, paddle position and velocity,
and a tracking-valid flag. Actions set normalized XY paddle positions.
Goals end an episode and the time limit truncates it.

```python
import gymnasium as gym
import gym_airhockey  # Registers AirHockeyOffline-v0

env = gym.make("AirHockeyOffline-v0", render_mode="rgb_array")
observation, info = env.reset(seed=7, options={"bank": True})
observation, reward, terminated, truncated, info = env.step([0.0, 0.0])
pixels = env.render()
env.close()
```

## Identify physics from recorded shots

Use a bag containing `/vision/puck_detection` or a CSV file with columns
`shot,t,x,y`. Give each uninterrupted incoming free-flight shot its own ID
and use seconds and table-frame meters. Record direct shots and banks with
several clean observations on either side of contact. The bag reader splits
tracks at gaps and reversals. The fit uses raw detections, estimates linear
drag from longitudinal motion, and estimates normal restitution from clean
rail bounces. It reserves every fifth usable shot for validation when enough
shots are available.

```bash
python3 tools/identify_puck.py shots --table-config table_live.yaml --output physics_fit.yaml
```

The fit requires SciPy. A bag also requires the ROS bag Python packages and
the workspace messages on the machine running the fit. Review training and
validation errors and the bounce counts before copying the values into the
vision and prediction configurations. No restitution is emitted without usable
bank data. The checked-in defaults retain lossless rails and zero drag.

## Latency tracing

Enable `trace_timing` on the nodes being measured. The ROS preview can trace
tracking and prediction without arm motion.

```bash
ros2 param set /puck_tracker_node trace_timing true
ros2 param set /trajectory_predictor_node trace_timing true
ros2 param set /intercept_planner_node trace_timing true
bash tools/record_shots.sh shots
```

For a later supervised arm session, enable the same parameter on
`/arm_controller_node` to collect MoveIt planning, FK validation, action
acknowledgement and terminal events. The recorder loads the built workspace
if needed for the `airhockey_msgs` types. It also records the UR speed scaling
feedback in percent. Stop recording before analysis.

```bash
python3 tools/measure_latency.py shots --csv topic_latency.csv --stages-csv stage_latency.csv
```

`camera_read_wait` measures the local OpenCV read call, which can include the
wait for the next frame. Exposure and pre-delivery latency need a separate
measurement. Vision publish to prediction callback includes transport and
executor queueing. Vision and prediction both run on the lab PC, so they share a clock. The joint-motion estimate is the first
sample that moves beyond the threshold from a quiet pre-dispatch baseline. It
includes feedback sampling delay. The controller acknowledgement is logged
separately. Dispatch-to-terminal includes canceled actions. The report counts
cancel requests and flags recordings that lack puck states, targets or action
dispatches.

During play, `moveit_nominal_duration` is the duration MoveIt returned.
`limited_nominal_duration` includes the play joint limits and sampled Cartesian
speed cap. `estimated_scaled_execution` divides that duration by the UR speed
scaling at dispatch. Compare it with a completed move at steady scaling.

## MoveIt and safety audit

Gameplay still uses the lab's scaled joint trajectory action. Each move uses
Cartesian planning and sampled FK verification. The arm abandons obsolete
planning and FK waits, requests cancellation of obsolete or late-accepted
goals, and waits for a terminal action result before sending a replacement.
For a block, the arm can finish the checked move if the revised target still
falls under the striker face, then refine the position to the usual deadband.
This also lets an in-progress ready-position move cover the first block.
For larger corrections, a checked position move can finish if its endpoint
lies on the way from the measured wrist to the revised target. The worker then
plans the remaining distance. A sustained reversal triggers replanning.
The planner waits for a second valid frame before publishing a return-home
command or a material same-mode revision. It retains the original observation
stamp and deadline while waiting. HOLD, tracking loss and expiry remain
immediate, and the first block of a new shot goes out on its first prediction.

The combined live launch checks the circular paddle footprint at the target
and sampled FK points against the inner rails. Existing measured workspace,
height, orientation, joint feedback, scaling and freshness checks still
apply. After timed contact, a checked strike can finish its bounded
follow-through under the joint-state and scaling watchdogs. Sampled clearance
does not establish continuous collision clearance or account for an
unmodeled gripper or tool shape.

The lab's installed streaming interfaces, collision model, and physical
latencies still need measurement and verification. Use the timing report to
find the dominant delay before changing controllers.
