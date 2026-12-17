# vision -> (prediction, tools)        topic: /vision/table_calibration
# Published once per (re)calibration with TRANSIENT_LOCAL ("latched") QoS so
# late subscribers still receive it.
#
# Maps undistorted camera pixels to the puck plane in the TABLE frame.
# TABLE frame (shared by every package, see README):
#   origin = center of the playing surface, z up
#   +x     = from OUR goal toward the opponent's goal
#   +y     = to the left when standing behind our goal
#   walls  at y = +/- table_width / 2, our goal at x = -table_length / 2

std_msgs/Header header        # saved calibration publication time and optical frame

bool valid                    # the saved intrinsics and pose were validated

# 3x3 homography, row-major:  s * [x, y, 1]^T = H * [u, v, 1]^T
# (u, v) in undistorted pixels  ->  (x, y) in meters, TABLE frame
float64[9] homography

# Playing-surface size in meters (inside of the rails)
float64 table_length          # along x
float64 table_width           # along y

# Detected marker centers in pixels ordered by marker_ids. Unused IDs are -1.
int32[4] marker_ids
float64[8] marker_centers_px

# RMS pose reprojection error, in pixels
float64 reprojection_error
