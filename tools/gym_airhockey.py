"""Gymnasium interface to the offline air-hockey loop."""

import gymnasium as gym
import numpy as np

from airhockey_sim import DT, Game, make_scenario, settings


class AirHockeyEnv(gym.Env):
    """Actions are desired XY paddle positions mapped from [-1, 1] on each axis.

    Observations are estimated puck XY/VXY, paddle XY/VXY and tracking validity.
    Ground truth is used by the simulator to determine the episode outcome.
    """

    metadata = {'render_modes': ['rgb_array'], 'render_fps': round(1 / DT)}

    def __init__(self, render_mode=None):
        super().__init__()
        if render_mode not in (None, 'rgb_array'):
            raise ValueError('supported render mode is rgb_array')
        self.render_mode = render_mode
        self.config = settings()
        self.game = None
        self.action_space = gym.spaces.Box(-1., 1., (2,), np.float32)
        low = np.array([-1, -1, -10, -10, -1, -1, -1, -1, 0], dtype=np.float32)
        high = np.array([1, 1, 10, 10, 1, 1, 1, 1, 1], dtype=np.float32)
        self.observation_space = gym.spaces.Box(low, high, dtype=np.float32)

    def observation(self):
        game = self.game
        tracked = game.filter.status == game.filter.TRACKING
        puck = game.filter.state if tracked else np.zeros(4)
        vector = np.array([*puck, *game.paddle, *game.velocity, float(tracked)], dtype=np.float32)
        return np.clip(vector, self.observation_space.low, self.observation_space.high)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        bank = options.get('bank')
        if bank is None:
            bank = bool(self.np_random.integers(0, 2))
        scenario = make_scenario(self.np_random, *self.config[:2], bank=bank, randomized=True)
        self.game = Game(self.np_random, scenario, *self.config)
        return self.observation(), self.info()

    def info(self):
        return {'outcome': self.game.outcome, 'contacts': self.game.contacts,
                'baseline_mode': self.game.target.mode.name}

    def step(self, action):
        if self.game is None or self.game.outcome is not None:
            raise RuntimeError('reset the environment before starting an episode')
        action = np.asarray(action, dtype=np.float32)
        if not self.action_space.contains(action):
            raise ValueError('expected a finite normalized XY action')
        desired = self.game.low + (action + 1) / 2 * (self.game.high - self.game.low)
        self.game.step(desired)
        outcome = self.game.outcome
        reward = {'scored': 1.0, 'conceded': -1.0}.get(outcome, 0.0)
        return self.observation(), reward, outcome in ('scored', 'conceded'), outcome == 'timeout', self.info()

    def render(self):
        if self.render_mode is None or self.game is None:
            return None
        game = self.game
        width, height = 640, 360
        image = np.full((height, width, 3), (25, 52, 60), dtype=np.uint8)
        grid_y, grid_x = np.ogrid[:height, :width]
        factor = min((width - 28)/game.model.length, (height - 28)/game.model.width)
        x, y = (grid_x-width/2)/factor, (height/2-grid_y)/factor
        rails = ((np.abs(x) >= game.model.length/2 - .003) |
                 (np.abs(y) >= game.model.width/2 - .003))
        image[rails] = (150, 183, 183)
        image[(np.abs(x - game.params.line_x) < .0015).repeat(height, axis=0) & ~rails] = (83, 126, 138)
        image[(x-game.puck.x)**2 + (y-game.puck.y)**2 <= game.model.puck_radius**2] = (255, 109, 87)
        image[(x-game.paddle[0])**2 + (y-game.paddle[1])**2 <= game.params.paddle_radius**2] = (102, 210, 225)
        return image


if 'AirHockeyOffline-v0' not in gym.registry:
    gym.register(id='AirHockeyOffline-v0', entry_point=AirHockeyEnv)
