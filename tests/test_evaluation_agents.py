
"""Tests for evaluation agents."""

import numpy as np
import pytest

from sb3_contrib import MaskablePPO

from pokemon_vgc_rl.env import Gen7SinglesBattleEnv

from pokemon_vgc_rl.evaluation.agents import (
    UniformRandomAgent,
    VGCPolicyAdapter,
    PPOAgent,
)

from vgc2.agent.battle import (
    RandomBattlePolicy,
    GreedyBattlePolicy,
    TreeSearchBattlePolicy,
)


OBS = np.zeros(98, dtype=np.float32)


def test_uniform_random_selects_legal_actions():
    agent = UniformRandomAgent(seed=42)
    mask = np.array([True, False, True, True, False, True])

    for _ in range(1000):
        action = agent.select_action(OBS, mask)
        assert mask[action]


def test_uniform_random_single_legal_action():
    agent = UniformRandomAgent(seed=42)
    mask = np.array([False, False, True, False, False, False])

    assert agent.select_action(OBS, mask) == 2


def test_uniform_random_no_legal_actions():
    agent = UniformRandomAgent(seed=42)
    mask = np.zeros(6, dtype=bool)

    with pytest.raises(ValueError, match="No legal actions"):
        agent.select_action(OBS, mask)


def test_uniform_random_reproducibility():
    agent = UniformRandomAgent(seed=42)
    mask = np.ones(6, dtype=bool)

    actions_a = [
        agent.select_action(OBS, mask) for _ in range(100)
    ]

    agent.reset(seed=42)

    actions_b = [
        agent.select_action(OBS, mask) for _ in range(100)
    ]

    assert actions_a == actions_b


def test_uniform_random_distribution():
    agent = UniformRandomAgent(seed=42)
    mask = np.array([True, False, True, True, False, True])

    actions = [
        agent.select_action(OBS, mask) for _ in range(10000)
    ]

    frequencies = np.bincount(actions, minlength=6) / len(actions)

    expected = np.array([0.25, 0, 0.25, 0.25, 0, 0.25])

    np.testing.assert_allclose(
        frequencies, expected, atol=0.02
    )


@pytest.fixture
def ppo_model():
    """Create a small PPO model for integration testing."""

    env = Gen7SinglesBattleEnv(dense_weight=0.0)

    try:
        # A short training run is sufficient to verify the
        # integration. We are not evaluating policy performance.
        model = MaskablePPO(
            "MlpPolicy",
            env,
            n_steps=64,
            batch_size=32,
            n_epochs=2,
            seed=42,
            device="cpu",
            verbose=0,
        )

        model.learn(total_timesteps=64)

        yield model, env

    finally:
        env.close()


def test_ppo_agent_legal_action(ppo_model):

    model, env = ppo_model
    agent = PPOAgent(model)

    obs, _ = env.reset(seed=42)
    mask = env.action_masks()

    action = agent.select_action(obs, mask)

    # Verify compatibility with the actual battle environment.
    assert env.action_space.contains(action)
    assert mask[action]

    env.step(action)


def test_ppo_agent_respects_mask(ppo_model):

    model, env = ppo_model
    agent = PPOAgent(model)

    obs, _ = env.reset(seed=42)

    # Artificially restrict the available actions to verify
    # that the model respects the supplied action mask.
    mask = np.array([False, False, True, False, False, False])

    assert agent.select_action(obs, mask) == 2


def test_ppo_checkpoint_loading(ppo_model, tmp_path):

    model, env = ppo_model

    # Save the model in a temporary directory managed by pytest.
    checkpoint = tmp_path / "test_model.zip"
    model.save(checkpoint)

    original_agent = PPOAgent(model)

    loaded_agent = PPOAgent.from_checkpoint(
        checkpoint,
        name="loaded_ppo",
    )

    obs, _ = env.reset(seed=42)
    mask = env.action_masks()

    # The original and loaded policies should select the same
    # action when using deterministic inference.
    assert original_agent.select_action(obs, mask) == (
        loaded_agent.select_action(obs, mask)
    )


def test_ppo_agent_empty_mask(ppo_model):

    model, env = ppo_model
    agent = PPOAgent(model)

    obs, _ = env.reset(seed=42)
    mask = np.zeros(env.action_space.n, dtype=bool)

    with pytest.raises(ValueError, match="No legal actions"):
        agent.select_action(obs, mask)
