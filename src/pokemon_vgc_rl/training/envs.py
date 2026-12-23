"""Builds the training envs for one RunConfig (several copies, each with its own opponent)."""

from __future__ import annotations

from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv
from vgc2.agent import BattlePolicy
from vgc2.agent.battle import GreedyBattlePolicy

from pokemon_vgc_rl.env import make_masked_env
from pokemon_vgc_rl.training.configs import RunConfig
from pokemon_vgc_rl.training.opponents import PoolOpponent


def make_opponent(config: RunConfig, seed: int) -> BattlePolicy:
    """The opponent for ONE env copy."""
    if config.opponent == "pool":
        return PoolOpponent(delta=config.delta, seed=seed)
    if config.opponent == "bot":
        return GreedyBattlePolicy()
    raise ValueError(f"unknown opponent type: {config.opponent!r}")


def make_vec_env(config: RunConfig, seed: int, n_envs: int = 8) -> VecEnv:
    """n_envs independent battles running side by side; PPO collects steps from all of them."""

    def make_one(rank: int):
        def _init():
            env = make_masked_env(
                opponent=make_opponent(config, seed=seed * 1000 + rank),
                dense_weight=config.alpha(0.0),
            )
            return Monitor(env)
        return _init

    vec_env = DummyVecEnv([make_one(i) for i in range(n_envs)])
    vec_env.seed(seed)
    return vec_env


def pool_opponents(vec_env: VecEnv) -> list[PoolOpponent]:
    """The PoolOpponent of every env copy (empty list for the 'bot' config)."""
    return [opp for opp in vec_env.get_attr("opponent") if isinstance(opp, PoolOpponent)]