"""Run the operator's jog/save loop with simulated wrist feedback."""

from types import SimpleNamespace

import pytest

pytest.importorskip('moveit_msgs')
from geometry_msgs.msg import Pose
from sensor_msgs.msg import JointState
from ur7e import adjust_height, grip_store
from ur7e.constants import UR_JOINT_NAMES


@pytest.mark.parametrize('saved,finish', [(True, ''), (False, ''), (True, 'q')])
def test_vertical_jogs_and_floor(tmp_path, monkeypatch, saved, finish):
    record = str(tmp_path / 'grip.yaml')
    initial = .048
    if saved:
        grip_store.save(dict(play_wrist_z=initial, striker_bottom_height=.066), record)
    registration = tmp_path / 'table.yaml'
    registration.write_text('parent_frame: base_link\nchild_frame: table\ntranslation: [0, 0, 0]\nrotation_xyzw: [0, 0, 0, 1]\n')
    params = {'play_height_file': record, 'place.min_bottom_height': .060, 'table_registration': str(registration),
              'play_box.x_min': -.345, 'play_box.x_max': -.03, 'play_box.y_min': -.128, 'play_box.y_max': .128}
    node = SimpleNamespace(declare_parameter=lambda k,v: SimpleNamespace(value=params.get(k,v)),
                           get_node_names=lambda: ['adjust_height'],
                           get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=0)))
    js = JointState(name=UR_JOINT_NAMES, velocity=[0.]*6)
    p = Pose()
    p.position.x, p.position.z = -.2, initial
    p.orientation.y, p.orientation.w = 1., 0.
    moves = []
    def plan(x, y, z, quat, length, *, joint_fallback, guard):
        assert (x,y,quat,length,joint_fallback) == (-.2,0.,(0.,1.,0.,0.),0.,False)
        assert guard()
        return z, 'planned'
    def execute(z, *, guard):
        assert guard()
        moves.append(z)
        p.position.z = z
        return True
    arm = SimpleNamespace(wait_until_ready=lambda: True, trajectory_controller_active=lambda: True,
                          joint_state=lambda: js, speed_scaling=lambda: .20,
                          current_wrist_pose=lambda: p, plan_tool_to=plan, execute=execute,
                          slow_down=lambda *a: None, check_trajectory=lambda *a, **kw: (True, 'ok'))
    keys = iter(['' if saved else '0', 'd 10', 'u nan', 'u 3', 'd 1', finish])
    monkeypatch.setattr('builtins.input', lambda _: next(keys))
    monkeypatch.setattr(adjust_height.rclpy, 'ok', lambda: True)
    adjust_height.adjust(node, arm)
    assert moves == pytest.approx([.051, .050])
    result = grip_store.load(record)
    assert result['play_wrist_z'] == pytest.approx(initial if finish else .050)
    assert result['striker_bottom_height'] == pytest.approx(.066 if finish else .068)
