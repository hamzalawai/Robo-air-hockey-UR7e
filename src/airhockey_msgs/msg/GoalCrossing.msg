# prediction (trajectory_predictor -> intercept_planner)   topic: /prediction/goal_crossing
# Where and when the puck will cross OUR defense line (x = defense_line_x),
# including wall bounces. Published once per PuckState.

std_msgs/Header header        # stamp = stamp of the PuckState this was computed from, frame_id = "table"

bool tracking_valid           # false on lost tracking, wrong frame or stale capture
bool will_cross               # false if puck is moving away, stopped, or tracking is lost

# Crossing point on the defense line (TABLE frame, meters)
float64 y_cross
float64 y_cross_std           # 1-sigma uncertainty of y_cross (m), propagated from the KF covariance

# Puck velocity at the crossing (after bounces) - needed later for hitting it back
float64 vx_cross
float64 vy_cross

builtin_interfaces/Time t_cross   # absolute predicted crossing time
float64 time_to_cross             # seconds, measured from header.stamp

uint8 num_bounces             # wall reflections before reaching the line (0 = direct shot)

# Predicted path as a polyline for visualization / logging:
# start point, each bounce point, then the crossing point.
# With no crossing, a single point is a freshly observed stationary puck.
float64[] path_x
float64[] path_y
