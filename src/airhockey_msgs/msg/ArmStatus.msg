# ur7e -> (prediction, tools)           topic: /ur7e/arm_status
# Feedback from the arm controller. The intercept planner uses it to know
# whether the paddle can still make it in time; tools/ log it for evaluation.

uint8 STATE_DISABLED = 0      # driver not connected / program not running / e-stop
uint8 STATE_IDLE = 1          # ready, no target
uint8 STATE_HOMING = 2
uint8 STATE_MOVING = 3        # tracking a target
uint8 STATE_AT_TARGET = 4
uint8 STATE_FAULT = 5         # protective stop, IK failure, etc. (see message)

std_msgs/Header header        # frame_id = "table"; stamp is the status publication time
uint8 state

# Measured paddle position/velocity in header.frame_id (from TF / forward kinematics)
float64 paddle_x
float64 paddle_y
float64 paddle_vy

# The target currently being tracked, after workspace validation
float64 target_x
float64 target_y
bool target_clamped           # reserved for controllers that clamp incoming goals

float64 time_to_target        # estimated seconds to reach target with current vel/accel limits
float64 speed_scaling         # current controller factor 0..1, or 0 when unavailable

string message                # human-readable detail for FAULT / debugging
