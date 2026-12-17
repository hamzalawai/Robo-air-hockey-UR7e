"""Exercise the defense startup gate without accessing a ROS graph."""

from types import SimpleNamespace

import pytest

pytest.importorskip('airhockey_msgs.msg')
import check_defense_inputs as check


@pytest.mark.parametrize('case, error', [
    ('late discovery', None),
    ('replacement', None),
    ('missing', 'no discovered publisher'),
    ('silent', 'no recent message'),
    ('stopped publishing', 'no recent message'),
    ('duplicate', '2 publishers'),
    ('controller active', 'running arm controller'),
    ('offense ready', None),
    ('recorder only', 'planner mode differs'),
    ('offense missing window', 'strike_window has no discovered publisher'),
    ('defense with offense planner', 'planner mode differs'),
    ('protective stop', 'UR safety mode is PROTECTIVE_STOP'),
    ('no safety feedback', 'no robot safety-mode feedback'),
])
def test_startup_requires_one_live_publisher(monkeypatch, case, error):
    now = 0.0
    crossing = '/prediction/goal_crossing'
    callbacks = {}
    offense = case in ('offense ready', 'recorder only', 'offense missing window')

    def subscribers(topic):
        assert topic == '/prediction/strike_window'
        names = ['rosbag2_recorder']
        if case in ('offense ready', 'defense with offense planner'):
            names.append('intercept_planner_node')
        return [SimpleNamespace(node_name=name, node_namespace='/') for name in names]

    first = SimpleNamespace(endpoint_gid=[1], node_namespace='/', node_name='predictor')
    second = SimpleNamespace(endpoint_gid=[2], node_namespace='/', node_name='other')

    def endpoints(topic):
        if case == 'offense missing window' and topic == '/prediction/strike_window':
            return []
        if topic == crossing:
            if case == 'missing' or (case == 'late discovery' and now < 1.5):
                return []
            if case == 'duplicate' and now >= 0.6:
                return [first, second]
            if case == 'replacement' and now >= 0.6:
                return [second]
        return [first]

    def spin(_node, timeout_sec):
        nonlocal now
        now += timeout_sec
        for topic, callback in callbacks.items():
            if topic == '/io_and_status_controller/safety_mode':
                if case != 'no safety feedback':
                    mode = check.SafetyMode.PROTECTIVE_STOP if case == 'protective stop' else check.SafetyMode.NORMAL
                    callback(SimpleNamespace(mode=mode))
                continue
            if topic == crossing and (case == 'silent' or (case == 'stopped publishing' and now > 0.2)):
                continue
            callback(None)

    node = SimpleNamespace(
        create_subscription=lambda typ, topic, cb, qos: callbacks.update({topic: cb}),
        get_node_names_and_namespaces=lambda: [['arm_controller_node', '/']] if case == 'controller active' else [],
        get_publishers_info_by_topic=endpoints,
        get_subscriptions_info_by_topic=subscribers,
    )
    monkeypatch.setattr(check, 'time', SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(check.rclpy, 'spin_once', spin)
    monkeypatch.setattr(check.rclpy, 'ok', lambda: True)
    if error:
        with pytest.raises(RuntimeError, match=error):
            check.wait_for_inputs(node, timeout=3, offense=offense)
    else:
        check.wait_for_inputs(node, timeout=3, offense=offense)
        assert now >= {'late discovery': 2.5, 'replacement': 1.6}.get(case, 1.0)
