"""The same menu selects and retries the same round in both station launches."""

from contextlib import nullcontext
from pathlib import Path
import signal
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize('gameplay_only', [False, True])
@pytest.mark.parametrize('choice, mode', [('1', 'defense'), ('2', 'offense'), ('3', 'offense test')])
def test_launch_mode_reaches_the_traced_round_and_survives_retry(monkeypatch, tmp_path, gameplay_only, choice, mode):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / 'src/airhockey_bringup/scripts'))
    import station

    for name in ('install/ur7e/share/ur7e/config/ur7e.yaml', 'src/vision/calibration/camera_pose.yaml',
                 'src/vision/calibration/marker_layout.yaml', 'table_to_base_live.yaml', 'tools/trace_defense.py'):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(station, 'node_names', lambda: set())
    prepare, start = Mock(), Mock()
    monkeypatch.setattr(station, 'prepare_striker', prepare)
    monkeypatch.setattr(station, 'start_gameplay', start)
    select = Mock(return_value=nullcontext())
    monkeypatch.setattr(station, 'planner_mode', select)
    calls = []

    def round_command(command, *, operator, grace):
        assert operator
        calls.append(command.copy())
        return len(calls) == 2

    terminal = SimpleNamespace(answer=Mock(side_effect=['4', choice]), run=round_command, enter=Mock(),
                               log=SimpleNamespace(name='test.log'))
    station.guide(terminal, tmp_path, gameplay_only=gameplay_only)
    assert terminal.answer.call_count == 2
    menu = terminal.answer.call_args.args[0]
    assert '3. Offense Test' in menu and 'Defense + Offense' not in menu
    select.assert_called_once_with(terminal, mode)
    if gameplay_only:
        assert start.call_args.args[-1] == mode
        prepare.assert_not_called()
    else:
        prepare.assert_called_once()
        start.assert_not_called()
    flags = ['--' + mode.replace(' ', '-')] if mode != 'defense' else []
    assert calls[0][2:] == flags + (['--current-height'] if gameplay_only else [])
    assert calls[1][2:] == flags + ['--current-height']
    terminal.enter.assert_called_once()


def test_round_shutdown_cleans_up_a_controller_that_outlives_ros2_run(monkeypatch):
    pytest.importorskip('rclpy')
    import trace_defense

    launcher = Mock(pid=1234)
    launcher.poll.return_value = 0
    signals = []

    def killpg(pgid, sig):
        assert pgid == launcher.pid
        if sig:
            signals.append(sig)
        elif signal.SIGTERM in signals:
            raise ProcessLookupError

    monkeypatch.setattr(trace_defense.os, 'killpg', killpg)
    trace_defense.stop_group(launcher, interrupt_timeout=0, terminate_timeout=0)
    assert signals == [signal.SIGINT, signal.SIGTERM]
