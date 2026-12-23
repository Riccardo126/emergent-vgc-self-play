"""Tests for frozen-checkpoint opponents (ModelBattlePolicy, PoolOpponent)."""

import numpy as np
import pytest
from sb3_contrib import MaskablePPO
from vgc2.agent import BattlePolicy

from pokemon_vgc_rl.env import Gen7SinglesActionSpace, make_masked_env
from pokemon_vgc_rl.training.opponents import ModelBattlePolicy, PoolOpponent


# ----------------------------------------------------------------------------- helpers

@pytest.fixture(scope="module")
def fake_checkpoints(tmp_path_factory) -> list[str]:
    """Three untrained models saved as v0001..v0003 in a temporary folder (created once per file)."""
    folder = tmp_path_factory.mktemp("checkpoints")
    env = make_masked_env()
    paths = []
    for v in range(1, 4):
        path = folder / f"v{v:04d}.zip"
        MaskablePPO("MlpPolicy", env, seed=v).save(path)   # different seed -> different random weights
        paths.append(str(path))
    return paths


class LegalityChecker(BattlePolicy):
    """Sits in the opponent seat and fails the test if the real opponent ever picks an illegal action."""

    def __init__(self, inner: BattlePolicy) -> None:
        self.inner = inner
        self.actions = Gen7SinglesActionSpace()
        self.n_checked = 0

    def on_new_battle(self) -> None:
        self.inner.on_new_battle()

    def set_rng(self, rng) -> None:
        if hasattr(self.inner, "set_rng"):
            self.inner.set_rng(rng)

    def decision(self, state, opp_view=None):
        cmds = self.inner.decision(state, opp_view)
        assert len(cmds) == 1, "singles: exactly one command per turn"
        mask = self.actions.action_mask(state.sides[0].team)
        idx = self.actions.encode(cmds[0])
        assert mask[idx], f"illegal opponent action {self.actions.describe(idx)}, mask={mask.tolist()}"
        self.n_checked += 1
        return cmds


def play_battle(env, seed: int, side0=None) -> dict:
    """Play one battle to the end. side0 = a MaskablePPO model, or None for random legal moves."""
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    done = False
    while not done:
        mask = env.action_masks()
        if side0 is None:
            action = rng.choice(np.flatnonzero(mask))
        else:
            action, _ = side0.predict(obs, action_masks=mask)
        obs, _, term, trunc, info = env.step(int(action))
        done = term or trunc
    return info


# ----------------------------------------------------------------------------- tests

def test_frozen_opponent_never_makes_illegal_move(fake_checkpoints):
    checker = LegalityChecker(ModelBattlePolicy(fake_checkpoints[0]))
    env = make_masked_env(opponent=checker)
    for seed in range(10):
        play_battle(env, seed)
    assert checker.n_checked > 0          # make sure the opponent was actually asked


def test_random_fallback_before_first_checkpoint_is_legal():
    pool = PoolOpponent(seed=0)
    checker = LegalityChecker(pool)
    env = make_masked_env(opponent=checker)
    for seed in range(5):
        play_battle(env, seed)
        assert pool.current_version is None
    assert checker.n_checked > 0


def test_window_contents():
    pool = PoolOpponent(delta=0.5)
    assert pool.window() == []
    for v in range(1, 11):
        pool.add_checkpoint(f"unused_v{v}.zip", v)   # window() never opens the files
    assert pool.window() == [5, 6, 7, 8, 9, 10]
    pool.delta = 1.0
    assert pool.window() == [10]                     # naive self-play: latest only
    pool.delta = 0.0
    assert pool.window() == list(range(1, 11))       # whole history


def test_sampled_versions_stay_inside_window(fake_checkpoints):
    pool = PoolOpponent(delta=0.5, seed=0)
    for v in range(1, 11):
        pool.add_checkpoint(fake_checkpoints[0], v)  # same file for all 10 versions -> loaded only once
    picked = set()
    for _ in range(200):
        pool.on_new_battle()
        picked.add(pool.current_version)
    assert picked <= set(range(5, 11))   # never outside [5, 10]
    assert len(picked) > 1               # and it really varies
    assert len(pool._cache) == 1         # cache: one file, one load


def test_battle_between_two_checkpoints_runs_to_the_end(fake_checkpoints):
    agent = MaskablePPO.load(fake_checkpoints[0], device="cpu")   # side 0: a checkpoint
    pool = PoolOpponent(delta=0.0, seed=0)                         # side 1: any of the three
    for v, path in enumerate(fake_checkpoints, start=1):
        pool.add_checkpoint(path, v)
    env = make_masked_env(opponent=LegalityChecker(pool))
    for seed in range(5):
        info = play_battle(env, seed, side0=agent)
        assert info["winning_side"] in (-1, 0, 1)
        assert "episode_behavior" in info
        assert pool.current_version in (1, 2, 3)