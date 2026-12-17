"""A requested jaw position and a confirmed grasp are separate outcomes."""

from types import SimpleNamespace

import pytest

from ur7e import gripper


@pytest.mark.parametrize('pre,obj,finished', [(0, 3, False), (66, 0, False), (66, 2, True), (66, 3, True)])
def test_move_waits_for_its_command_and_final_object_status(monkeypatch, pre, obj, finished):
    now = 0.

    def sleep(seconds):
        nonlocal now
        now += seconds

    monkeypatch.setattr(gripper, 'time', SimpleNamespace(monotonic=lambda: now, sleep=sleep))
    values = {'PRE': pre, 'OBJ': obj, 'POS': 60 if obj == 2 else pre, 'FLT': 0}
    registers = SimpleNamespace(set=lambda *_: None, get=values.__getitem__, status=lambda: values)
    if finished:
        assert gripper.RobotiqGripper.move(registers, 66, timeout=.1) == (values['POS'], obj)
    else:
        with pytest.raises(TimeoutError, match='did not finish position 66'):
            gripper.RobotiqGripper.move(registers, 66, timeout=.1)
