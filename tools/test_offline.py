"""Regression checks for the ROS-independent lab tools."""

import numpy as np
import pytest

from airhockey_sim import Game, make_scenario, settings
from identify_puck import fit_puck
from measure_latency import stage_samples
from prediction.puck_physics import State, Table, propagate


def test_system_id_recovers_synthetic_drag_and_bank_restitution():
    pytest.importorskip('scipy')
    table = Table(.8, .4, .02, restitution=.76, drag=.42)
    shots = []
    for i in range(10):
        initial = State(.25, .02, -.45-i*.007, .42 if i % 2 else -.45)
        points = []
        for j in range(64):
            t = j / 60
            state, _, _ = propagate(initial, t, table)
            points.append((t, state.x, state.y))
        shots.append(np.asarray(points))
    result = fit_puck(shots, table.side_wall)
    assert result['validation_shots'] == 2
    assert result['linear_drag'] == pytest.approx(.42, abs=.004)
    assert result['wall_restitution'] == pytest.approx(.76, abs=.02)


def test_stage_report_joins_clock_domains_and_quiet_joint_baseline():
    t = 10**9
    events = [
        dict(stage='prediction', frame_ns=t, receive_ns=t+5_000_000, processing_ns=800_000),
        dict(stage='vision', frame_ns=t, publish_ns=t+3_000_000, read_wait_ns=5_000_000,
             processing_ns=3_000_000),
        dict(stage='play_retime', frame_ns=t, original_ns=300_000_000, nominal_ns=450_000_000),
        dict(stage='play_execution_estimate', frame_ns=t, expected_ns=600_000_000, speed_scaling=.75),
        dict(stage='action_dispatch', frame_ns=t, at_ns=t+20_000_000, attempt=1),
        dict(stage='action_accepted', frame_ns=t, at_ns=t+24_000_000, attempt=1),
        dict(stage='action_terminal', frame_ns=t, at_ns=t+80_000_000, attempt=1),
    ]
    joints = [(t, (0.,)), (t+10_000_000, (0.,)), (t+40_000_000, (.003,))]
    result = {name: duration for name, _, duration in stage_samples(events, joints)}
    assert result['vision_publish_to_prediction_callback'] == 2
    assert result['controller_ack'] == 4
    assert result['dispatch_to_observed_joint_motion'] == 20
    assert result['moveit_nominal_duration'] == 300
    assert result['limited_nominal_duration'] == 450
    assert result['estimated_scaled_execution'] == 600


def test_closed_loop_and_gym_seed_replay():
    rng = np.random.default_rng(9)
    config = settings()
    game = Game(rng, make_scenario(rng, *config[:2], bank=True), *config)
    while game.outcome is None:
        game.step()
        assert np.all(game.paddle >= game.low) and np.all(game.paddle <= game.high)
    assert game.first_prediction is not None
    gym = pytest.importorskip('gymnasium')
    import gym_airhockey  # registers the offline environment

    env = gym.make('AirHockeyOffline-v0', render_mode='rgb_array')
    obs, _ = env.reset(seed=3)
    next_obs, _, _, _, _ = env.step([0., 0.])
    assert env.observation_space.contains(obs)
    assert env.render().shape == (360, 640, 3)
    env.reset(seed=3)
    np.testing.assert_array_equal(next_obs, env.step([0., 0.])[0])
    env.close()
