# vision (internal / debugging)         topic: /vision/puck_detection
# Raw, unfiltered single-frame puck measurement. Published every camera frame.
# The Kalman filter consumes this; it is also handy for recording rosbags and
# tuning the detector offline.

std_msgs/Header header        # stamp = overhead frame delivery time, frame_id = "table"

bool detected                 # false if no puck found in this frame (other fields invalid)

# Image coordinates (pixels)
float64 u
float64 v
float64 radius_px

# Same point in the TABLE frame (meters), via the homography
float64 x
float64 y

float32 confidence            # 0..1, e.g. contour circularity * color-mask fill ratio
