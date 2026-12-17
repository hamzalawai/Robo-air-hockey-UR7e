"""RViz markers for the table boundary (shared by table_boundary and arm_controller_node).

    white  = the robot half of the playing surface, as seen (convex outline)
    green  = where the striker CENTER may go (outline moved in by radius + clearance)
    red    = the center line
"""

from geometry_msgs.msg import Point
from visualization_msgs.msg import Marker, MarkerArray


def _strip(header, mid, pts, z, rgb, width, closed=True):
    m = Marker(header=header, ns='table_boundary', id=mid, type=Marker.LINE_STRIP,
               action=Marker.ADD)
    m.pose.orientation.w = 1.0
    m.scale.x = width
    m.color.r, m.color.g, m.color.b = rgb
    m.color.a = 1.0
    seq = list(pts) + ([pts[0]] if closed and pts else [])
    m.points = [Point(x=float(x), y=float(y), z=float(z)) for x, y in seq]
    return m


def boundary_markers(header, data: dict) -> MarkerArray:
    """``data`` = the dict saved in table_boundary.yaml."""
    z = float(data['surface_z']) + 0.003
    arr = MarkerArray()
    arr.markers.append(Marker(header=header, ns='table_boundary', action=Marker.DELETEALL))
    arr.markers.append(_strip(header, 1, data['hull'], z, (1.0, 1.0, 1.0), 0.004))
    arr.markers.append(_strip(header, 2, data['safe'], z, (0.1, 1.0, 0.2), 0.008))
    arr.markers.append(_strip(header, 3, data['line_extent'], z, (1.0, 0.1, 0.1), 0.006,
                              closed=False))
    txt = Marker(header=header, ns='table_boundary', id=4, type=Marker.TEXT_VIEW_FACING,
                 action=Marker.ADD)
    sx = sum(p[0] for p in data['safe']) / len(data['safe'])
    sy = sum(p[1] for p in data['safe']) / len(data['safe'])
    txt.pose.position.x, txt.pose.position.y, txt.pose.position.z = sx, sy, z + 0.05
    txt.pose.orientation.w = 1.0
    txt.scale.z = 0.025
    txt.color.r = txt.color.g = txt.color.b = txt.color.a = 1.0
    txt.text = f'striker center zone (r {data["striker_radius"] * 100:.2f} + {data["clearance"] * 100:.1f} cm)'
    arr.markers.append(txt)
    return arr
