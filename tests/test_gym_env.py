"""Tests for Gymnasium API compliance, observations, reward annealing, and MaskablePPO."""

from __future__ import annotations

import numpy as np
from gymnasium.utils.env_checker import check_env
from sb3_contrib import MaskablePPO
from vgc2.agent.battle import GreedyBattlePolicy, RandomBattlePolicy
from vgc2.battle_engine.modifiers import Category, Nature, Type
from vgc2.battle_engine.move import Move
from vgc2.battle_engine.pokemon import Pokemon, PokemonSpecies
from vgc2.battle_engine.team import Team

from pokemon_vgc_rl.env import Gen7SinglesBattleEnv, generate_team_pool, make_masked_env


def test_gymnasium_check_env_passes():
    """Verify full Gymnasium API compliance using official env_checker.check_env."""
    env = Gen7SinglesBattleEnv(
        team_size=3,
        max_moves=4,
        n_pool_teams=8,
        pool_seed=42,
        opponent=GreedyBattlePolicy(),  # Deterministic opponent so check_step_determinism passes
        strict_action_mask=False,  # check_env samples unmasked actions from action_space
    )
    check_env(env, skip_render_check=True)


def test_observation_bounds_and_no_nans_across_episodes():
    """Observations must stay float32, finite, and within [-1, 1] across full episodes."""
    pool = generate_team_pool(n_teams=8, team_size=3, max_moves=4, seed=101)
    env = Gen7SinglesBattleEnv(
        team_size=3,
        team_pool=pool,
        opponent=GreedyBattlePolicy(),
        dense_weight=0.5,
        strict_action_mask=True,
    )
    rng = np.random.default_rng(7)

    for ep in range(10):
        obs, info = env.reset(seed=ep)
        assert obs.dtype == np.float32
        assert obs.shape == env.observation_space.shape
        assert np.all(np.isfinite(obs))
        assert env.observation_space.contains(obs)

        done = False
        steps = 0
        while not done:
            mask = env.action_masks()
            assert mask.any(), "Non-terminal state must always expose at least one legal action"
            legal_actions = np.flatnonzero(mask)
            action = int(rng.choice(legal_actions))
            obs, reward, terminated, truncated, info = env.step(action)
            assert obs.dtype == np.float32
            assert np.all(np.isfinite(obs))
            assert env.observation_space.contains(obs)
            assert np.isfinite(reward)
            done = terminated or truncated
            steps += 1
        assert steps > 0
        assert "episode_behavior" in info


def test_observation_respects_imperfect_information():
    """Opponent's unrevealed reserve Pokemon must not change side 0's initial observation."""
    noop = Move(Type.NORMAL, 0, 1.0, 20, Category.OTHER, effect_prob=0.0)
    lead_species = PokemonSpecies((100, 100, 100, 100, 100, 100), [Type.NORMAL], [noop] * 4, "Lead")
    lead = Pokemon(lead_species, [0, 1, 2, 3], nature=Nature.SERIOUS)

    hidden_a = Pokemon(
        PokemonSpecies((150, 150, 150, 150, 150, 150), [Type.FIRE, Type.FLYING], [noop] * 4, "HiddenA"),
        [0, 1, 2, 3],
        nature=Nature.SERIOUS,
    )
    hidden_b = Pokemon(
        PokemonSpecies((50, 50, 50, 50, 50, 50), [Type.WATER, Type.GROUND], [noop] * 4, "HiddenB"),
        [0, 1, 2, 3],
        nature=Nature.SERIOUS,
    )

    env_a = Gen7SinglesBattleEnv(team_size=2, fixed_matchup=(Team([lead, lead]), Team([lead, hidden_a])))
    env_b = Gen7SinglesBattleEnv(team_size=2, fixed_matchup=(Team([lead, lead]), Team([lead, hidden_b])))

    obs_a, _ = env_a.reset(seed=0)
    obs_b, _ = env_b.reset(seed=0)
    np.testing.assert_array_equal(obs_a, obs_b)


def test_reward_annealing_schedule_sparse_vs_dense():
    """Verify dense_weight=0 gives pure sparse rewards and dense_weight=1 adds HP/faint shaping."""
    hit = Move(Type.NORMAL, 60, 1.0, 20, Category.PHYSICAL)
    noop = Move(Type.NORMAL, 0, 1.0, 20, Category.OTHER, effect_prob=0.0)
    p0 = Pokemon(PokemonSpecies((150, 100, 100, 100, 100, 100), [Type.NORMAL], [hit, noop, noop, noop]), [0, 1, 2, 3])
    p1 = Pokemon(PokemonSpecies((200, 100, 100, 100, 100, 100), [Type.NORMAL], [noop, noop, noop, noop]), [0, 1, 2, 3])

    env = Gen7SinglesBattleEnv(
        team_size=1,
        fixed_matchup=(Team([p0]), Team([p1])),
        opponent=RandomBattlePolicy(switch_prob=0.0),
        dense_weight=0.0,
    )
    env.reset(seed=0)
    _, r_sparse, term, _, info = env.step(0)
    assert not term
    assert r_sparse == 0.0
    assert info["dense_reward"] > 0.0

    env.set_dense_weight(1.0)
    _, r_dense, term, _, info2 = env.step(0)
    assert not term
    assert r_dense > 0.0
    assert r_dense == info2["dense_reward"]


def test_turn_limit_truncation_tiebreaker_awards_higher_hp_side():
    """When turn_limit is reached, the side with strictly more HP must win (fixing upstream inversion)."""
    chip = Move(Type.NORMAL, 20, 1.0, 20, Category.PHYSICAL)
    noop = Move(Type.NORMAL, 0, 1.0, 20, Category.OTHER, effect_prob=0.0)
    p0 = Pokemon(PokemonSpecies((150, 100, 100, 100, 100, 100), [Type.NORMAL], [chip, noop, noop, noop]), [0, 1, 2, 3])
    p1 = Pokemon(PokemonSpecies((150, 100, 100, 100, 100, 100), [Type.NORMAL], [noop, noop, noop, noop]), [0, 1, 2, 3])

    # Side 0 deals chip damage while side 1 does nothing -> Side 0 has strictly more HP at turn_limit=2
    env = Gen7SinglesBattleEnv(
        team_size=1,
        fixed_matchup=(Team([p0]), Team([p1])),
        opponent=RandomBattlePolicy(switch_prob=0.0),
        turn_limit=2,
        dense_weight=0.0,
    )
    env.reset(seed=0)
    _, r1, term1, trunc1, _ = env.step(0)
    assert not term1 and not trunc1 and r1 == 0.0

    _, r2, term2, trunc2, info2 = env.step(0)
    assert not term2
    assert trunc2 is True
    assert info2["winning_side"] == 0
    assert r2 == 1.0


def test_maskable_ppo_training_and_masked_inference():
    """Verify sb3-contrib MaskablePPO trains and predicts cleanly with strict action masking."""
    pool = generate_team_pool(n_teams=8, team_size=3, max_moves=4, seed=42)
    env = make_masked_env(
        team_size=3,
        max_moves=4,
        team_pool=pool,
        opponent=RandomBattlePolicy(),
        dense_weight=1.0,
        strict_action_mask=True,
    )

    model = MaskablePPO(
        policy="MlpPolicy",
        env=env,
        n_steps=64,
        batch_size=32,
        n_epochs=2,
        policy_kwargs={"net_arch": [128, 128]},
        seed=42,
        verbose=0,
    )
    # Must complete rollout collection + PPO update without selecting any illegal action
    model.learn(total_timesteps=128)

    # Evaluate deterministic masked inference against GreedyBattlePolicy
    env.unwrapped.set_opponent(GreedyBattlePolicy())
    env.unwrapped.set_dense_weight(0.0)
    obs, _ = env.reset(seed=99)
    done = False
    while not done:
        mask = env.action_masks()
        action, _ = model.predict(obs, action_masks=mask, deterministic=True)
        assert mask[int(action)], "MaskablePPO must never select a masked-out action"
        obs, reward, terminated, truncated, info = env.step(int(action))
        done = terminated or truncated

    assert info["winning_side"] in (-1, 0, 1)
    assert "episode_behavior" in info
