# ur7e striker_detector_node -> pick_striker        topic: /crease/detection
# Red semicircle (goal crease) at the robot's end of the air hockey table, wrist RealSense.
# See crease_detector.py.

std_msgs/Header header   # stamp = point cloud capture time, frame_id = "base_link"

float64 front_x          # middle of the arc, farthest from the goal: where the striker goes
float64 front_y
float64 center_x         # circle center (on the goal line)
float64 center_y
float64 radius
float64 dir_x            # unit vector center -> front point (toward the table center)
float64 dir_y
float64 surface_z        # height of the red line = air hockey table surface (m, base_link)
float64 span_deg         # how much of the arc was seen
uint32 num_points
