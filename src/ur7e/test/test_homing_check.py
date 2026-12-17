"""Homing moves: only the descending parts of a path are safety-checked."""
from types import SimpleNamespace

import pytest

pytest.importorskip('moveit_msgs')

from builtin_interfaces.msg import Duration  # noqa: E402
from moveit_msgs.msg import MoveItErrorCodes  # noqa: E402
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint  # noqa: E402

from ur7e.moveit_interface import MoveItArm  # noqa: E402
from ur7e.safety import WorkspaceLimits  # noqa: E402

LIM = WorkspaceLimits(x_min=-0.3, x_max=0.3, y_min=0.5, y_max=0.8, z_min=0.05)


def fake_arm(tool_xyz):
    """MoveItArm whose FK returns tool_xyz[i] (paddle point) for trajectory point i."""
    arm = MoveItArm.__new__(MoveItArm)
    arm.limits, arm.check_descending_only = LIM, False
    arm.p = {'paddle_length': 0.0, 'fk_check_stride': 5, 'base_frame': 'base_link',
             'ik_link': 'wrist_3_link'}
    arm.fk_client = None

    def call(_client, req, _name, _guard=None):
        x, y, z = tool_xyz[int(round(req.robot_state.joint_state.position[0]))]
        pose = SimpleNamespace(position=SimpleNamespace(x=x, y=y, z=z))
        return SimpleNamespace(error_code=SimpleNamespace(val=MoveItErrorCodes.SUCCESS),
                               pose_stamped=[SimpleNamespace(pose=pose)])
    arm._call = call
    traj = JointTrajectory(joint_names=['j'])
    for i in range(len(tool_xyz)):
        traj.points.append(JointTrajectoryPoint(positions=[float(i)],
                                                time_from_start=Duration(sec=i + 1)))
    return arm, traj


def run(tool_xyz, descending_only):
    arm, traj = fake_arm(tool_xyz)
    arm.check_descending_only = descending_only
    return arm.check_trajectory(traj)[0]


def test_rising_from_below_the_box_is_allowed_only_in_homing_mode():
    up = [(0.0, 0.45, 0.02 + 0.05 * i) for i in range(8)]      # starts low and outside y
    assert not run(up, False)
    assert run(up, True)


def test_descending_outside_the_box_is_still_rejected():
    down = [(0.0, 0.45, 0.40 - 0.05 * i) for i in range(8)]
    assert not run(down, True)


def test_descending_inside_the_box_is_fine():
    down = [(0.0, 0.65, 0.40 - 0.03 * i) for i in range(8)]
    assert run(down, True)
