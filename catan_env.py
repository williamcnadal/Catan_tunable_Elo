import gymnasium as gym
import numpy as np
from stable_baselines3.common.monitor import Monitor
from sb3_contrib.common.wrappers import ActionMasker
import catanatron_gym

try:
    from catanatron import Color
except ImportError:
    from catanatron.models.player import Color

from catanatron.players.weighted_random import WeightedRandomPlayer


def mask_fn(env):
    """Generates a boolean mask of valid actions for the current Catan state."""
    mask = np.zeros(env.action_space.n, dtype=bool)
    valid_ids = env.unwrapped.get_valid_actions()
    mask[valid_ids] = True
    return mask


def default_4p_enemies():
    """Three WeightedRandomPlayer heuristic opponents (agent plays BLUE)."""
    return [
        WeightedRandomPlayer(Color.RED),
        WeightedRandomPlayer(Color.ORANGE),
        WeightedRandomPlayer(Color.WHITE),
    ]


def make_catan_env(enemies=None, monitor_file=None):
    """Initializes 4-player Catanatron with Monitor logging and ActionMasker."""
    if enemies is None:
        enemies = default_4p_enemies()

    base_env = gym.make(
        "catanatron_gym:catanatron-v1",
        config={"enemies": enemies},
    )
    monitored_env = Monitor(base_env, filename=monitor_file)
    return ActionMasker(monitored_env, action_mask_fn=mask_fn)