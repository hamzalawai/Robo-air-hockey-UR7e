# ur7e striker_detector_node -> pick_striker        topic: /striker/detection
# Blue square on top of the striker's foam cube, seen by the wrist RealSense.
# Only published when exactly ONE blob passes every check (see striker_detector.py).

std_msgs/Header header   # stamp = point cloud capture time, frame_id = "base_link"

float64 x                # center of the blue square (m, base_link)
float64 y
float64 top_z            # height of the blue top surface (m, base_link)
float64 yaw              # square's edge direction about +z, in [0, pi/2) (square is 90-deg symmetric)
float64 table_z          # surface the striker stands on (lower table), measured (m, base_link)
float64 side_a           # measured side lengths of the blue square (m)
float64 side_b
uint32 num_points        # points in the blue square cluster
uint32 num_blue_blobs    # blue blobs seen in total (incl. rejected ones on the table)
