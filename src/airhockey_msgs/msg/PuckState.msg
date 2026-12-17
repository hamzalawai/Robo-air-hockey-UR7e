# vision -> prediction                  topic: /vision/puck_state
# Kalman-filtered puck state in the TABLE frame. Published every camera frame.

uint8 STATUS_LOST = 0         # no recent detections, state is stale/invalid
uint8 STATUS_ACQUIRING = 1    # just (re)acquired, velocity not trustworthy yet
uint8 STATUS_TRACKING = 2     # steady tracking, safe to predict from

std_msgs/Header header        # stamp = overhead frame delivery time on the Jetson, frame_id = "table"
                              # Prediction uses the stamp and any measured pre-delivery delay.
uint8 status

# Position (m) and velocity (m/s), TABLE frame
float64 x
float64 y
float64 vx
float64 vy

# 4x4 covariance of [x, y, vx, vy], row-major
float64[16] covariance

float64 time_since_detection  # seconds since the last frame where the puck was actually seen
