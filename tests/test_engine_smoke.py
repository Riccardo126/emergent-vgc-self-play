"""Smoke tests for the installed Python RL stack and upstream vgc2 battle engine."""

from __future__ import annotations

import gymnasium as gym
import matplotlib
import numpy as np
import sb3_contrib
import stable_baselines3
import torch
from vgc2.agent.battle import GreedyBattlePolicy, RandomBattlePolicy, TreeSearchBattlePolicy
from vgc2.battle_engine import BattleEngine
from vgc2.battle_engine.game_state import State, get_battle_teams
from vgc2.battle_engine.modifiers import Weather
from vgc2.battle_engine.view import StateView, TeamView
from vgc2.competition.match import label_teams, run_battle

from pokemon_vgc_rl.env import Gen7SinglesBattleEnv, clone_team, generate_team_pool


def test_required_packages_importable():
    """Verify all proposal stack dependencies are installed and importable."""
    assert hasattr(gym, "Env")
    assert hasattr(sb3_contrib, "MaskablePPO")
    assert hasattr(stable_baselines3, "PPO")
    assert torch.tensor([1.0]).item() == 1.0
    assert matplotlib.__version__
    assert np.__version__


def test_seeded_team_pool_reproducibility_and_gen7_weather():
    """Team pool generation with the same seed must be bit-for-bit deterministic and exclude Gen 9 Snow."""
    pool_a = generate_team_pool(n_teams=12, team_size=3, max_moves=4, seed=1234, gen7_only_weather=True)
    pool_b = generate_team_pool(n_teams=12, team_size=3, max_moves=4, seed=1234, gen7_only_weather=True)

    assert len(pool_a) == len(pool_b) == 12
    for team_a, team_b in zip(pool_a, pool_b):
        assert len(team_a.members) == len(team_b.members) == 3
        for p_a, p_b in zip(team_a.members, team_b.members):
            assert p_a.stats == p_b.stats
            assert p_a.species.types == p_b.species.types
            assert p_a.nature == p_b.nature
            assert len(p_a.moves) == len(p_b.moves) == 4
            for m_a, m_b in zip(p_a.moves, p_b.moves):
                assert m_a.pkm_type == m_b.pkm_type
                assert m_a.base_power == m_b.base_power
                assert m_a.category == m_b.category
                assert m_a.weather_start == m_b.weather_start
                # Gen 9 Snow weather must not be generated in Gen 7 mode
                assert m_a.weather_start != Weather.SNOW


def test_clone_team_isolates_views_and_instances():
    """Cloning teams per episode must prevent view-list accumulation on the shared pool."""
    pool = generate_team_pool(n_teams=2, team_size=3, max_moves=4, seed=7)
    original = pool[0]
    assert len(original.members[0]._views) == 0

    env = Gen7SinglesBattleEnv(team_size=3, team_pool=pool, opponent=RandomBattlePolicy())
    for ep in range(5):
        env.reset(seed=ep)
    assert len(original.members[0]._views) == 0


def test_upstream_singles_battles_with_builtin_bots():
    """Verify upstream vgc2 runs singles battles cleanly against built-in Random, Greedy, and TreeSearch bots."""
    pool = generate_team_pool(n_teams=4, team_size=3, max_moves=4, seed=99)

    for opp_cls in (RandomBattlePolicy, GreedyBattlePolicy):
        team0, team1 = clone_team(pool[0]), clone_team(pool[1])
        label_teams((team0, team1))
        team_views = (TeamView(team0), TeamView(team1))
        state = State(get_battle_teams((team0, team1), n_active=1))
        state_views = (StateView(state, 0, team_views), StateView(state, 1, team_views))
        engine = BattleEngine(state, turn_limit=80)
        winner = run_battle(engine, (GreedyBattlePolicy(), opp_cls()), team_views, state_views)
        assert winner in (0, 1)
        assert engine.finished()

    # TreeSearchBattlePolicy (depth=1) smoke test
    team0, team1 = clone_team(pool[2]), clone_team(pool[3])
    label_teams((team0, team1))
    team_views = (TeamView(team0), TeamView(team1))
    state = State(get_battle_teams((team0, team1), n_active=1))
    state_views = (StateView(state, 0, team_views), StateView(state, 1, team_views))
    engine = BattleEngine(state, turn_limit=15)
    winner = run_battle(engine, (TreeSearchBattlePolicy(max_moves=4, max_depth=0), RandomBattlePolicy()), team_views, state_views)
    assert winner in (-1, 0, 1)
    assert engine.finished()
