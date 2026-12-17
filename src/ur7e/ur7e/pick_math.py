"""Geometry for picking up the striker (pure Python + numpy, no rclpy).

Heights (all base_link z, "tip" = gripper fingertips, see the lab 5 grasp figure):

    lift_tip_z  = top_z + lift_height            after grabbing, carry it up here
    pre_tip_z   = top_z + pre_grasp_clearance    hover above the cube, fingers open
    grasp_tip_z = top_z - grasp_depth            fingertips this far below the blue top
    floor       = table_z + min_tip_above_table  fingertips NEVER go below this

The IK target is wrist_3_link, which sits ``fingertip_length`` above the tips.
"""

import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np

Quat = Tuple[float, float, float, float]   # (x, y, z, w)


# ---------------------------------------------------------------- quaternions
def quat_mul(a: Quat, b: Quat) -> Quat:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz)


def quat_from_yaw(yaw: float) -> Quat:
    return (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))


def quat_angle(a: Quat, b: Quat) -> float:
    """Angle (rad, 0..pi) of the rotation between two orientations."""
    dot = abs(sum(x * y for x, y in zip(a, b)))
    return 2.0 * math.acos(min(1.0, dot))


def tool_down_quat(yaw: float, down: Quat) -> Quat:
    """Tool pointing down (``down`` orientation) then rotated by ``yaw`` about base +z."""
    return quat_mul(quat_from_yaw(yaw), down)


def choose_grasp_yaw(square_yaw: float, offset: float, current: Quat, down: Quat) -> float:
    """The square looks the same every 90 deg, so pick the grasp yaw (of the 4+
    equivalent ones) that needs the least wrist rotation from ``current``."""
    best = None
    for k in range(4):
        yaw = math.remainder(square_yaw + offset + k * math.pi / 2, 2 * math.pi)  # (-pi, pi]
        ang = quat_angle(tool_down_quat(yaw, down), current)
        if best is None or ang < best[0] - 1e-9:
            best = (ang, yaw)
    return best[1]


# -------------------------------------------------------------------- heights
@dataclass
class PickHeights:
    pre_tip_z: float
    grasp_tip_z: float
    lift_tip_z: float
    floor_tip_z: float
    warnings: List[str]


def pick_heights(top_z: float, table_z: float, pre_grasp_clearance: float,
                 grasp_depth: float, lift_height: float,
                 min_tip_above_table: float) -> PickHeights:
    warnings = []
    floor = table_z + min_tip_above_table
    grasp = top_z - grasp_depth
    if top_z - table_z < min_tip_above_table:
        raise ValueError(f'blue top is only {(top_z - table_z) * 100:.1f} cm above the table, '
                         f'below the fingertip floor ({min_tip_above_table * 100:.1f} cm). '
                         'Wrong detection or wrong parameters.')
    if grasp < floor:
        warnings.append(f'grasp height raised by {(floor - grasp) * 1000:.0f} mm to stay '
                        f'{min_tip_above_table * 100:.1f} cm above the table')
        grasp = floor
    return PickHeights(top_z + pre_grasp_clearance, grasp, top_z + lift_height, floor, warnings)


# --------------------------------------------------------- detection averaging
def average_detections(samples: Sequence[Tuple[float, float, float, float, float]]):
    """samples: (x, y, top_z, yaw, table_z). Returns (median values, max x/y spread in m).

    Yaw is 90-deg periodic, so it's averaged as an angle of 4*yaw.
    """
    arr = np.asarray(samples, dtype=float)
    x, y, top, table = (float(np.median(arr[:, i])) for i in (0, 1, 2, 4))
    yaw4 = math.atan2(np.mean(np.sin(4 * arr[:, 3])), np.mean(np.cos(4 * arr[:, 3])))
    yaw = (yaw4 / 4) % (math.pi / 2)
    spread = float(np.max(np.hypot(arr[:, 0] - x, arr[:, 1] - y)))
    return (x, y, top, yaw, table), spread


# ------------------------------------------------------------ frame helpers
def quat_rotate(q: Quat, v: Sequence[float]) -> Tuple[float, float, float]:
    """Rotate vector v by quaternion q."""
    x, y, z, w = q
    vx, vy, vz = v
    # t = 2 * cross(q.xyz, v); v' = v + w t + cross(q.xyz, t)
    tx, ty, tz = 2 * (y * vz - z * vy), 2 * (z * vx - x * vz), 2 * (x * vy - y * vx)
    return (vx + w * tx + (y * tz - z * ty),
            vy + w * ty + (z * tx - x * tz),
            vz + w * tz + (x * ty - y * tx))


def tool_offset_to_base(q: Quat, dx: float, dy: float) -> Tuple[float, float]:
    """A horizontal offset given in the wrist (gripper) frame, expressed in base_link x/y."""
    bx, by, _ = quat_rotate(q, (dx, dy, 0.0))
    return bx, by


def wrist_xy_with_camera_over(target_xy, q: Quat, cam_in_wrist) -> Tuple[float, float]:
    """Wrist x/y that puts the wrist camera straight above ``target_xy`` (wrist orientation q)."""
    cx, cy, _ = quat_rotate(q, cam_in_wrist)
    return target_xy[0] - cx, target_xy[1] - cy


def side_margin(open_gap: float, cube_width: float, yaw_error: float = 0.0) -> float:
    """Free space on each side of the cube between the open fingers (m)."""
    e = abs(yaw_error)
    return (open_gap - cube_width * (math.cos(e) + math.sin(e))) / 2
