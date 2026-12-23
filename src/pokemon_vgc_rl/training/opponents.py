"""Opponents built from frozen MaskablePPO checkpoints (Person B)."""

from __future__ import annotations

from sb3_contrib import MaskablePPO
from vgc2.agent import BattlePolicy
from vgc2.battle_engine import BattleCommand
from vgc2.battle_engine.constants import BattleRuleParam
from vgc2.battle_engine.game_state import State
from vgc2.battle_engine.view import TeamView

from pokemon_vgc_rl.env.actions import Gen7SinglesActionSpace
from pokemon_vgc_rl.env.observations import ObservationEncoder
import numpy as np

class ModelBattlePolicy(BattlePolicy):
    """Makes one saved checkpoint behave like a vgc2 bot."""

    def __init__(
        self,
        path: str,
        team_size: int = 3,
        max_moves: int = 4,
        params: BattleRuleParam | None = None,
        deterministic: bool = False,
        device: str = "cpu",
    ) -> None:
        self.model = MaskablePPO.load(path, device=device)
        self.encoder = ObservationEncoder(team_size=team_size, max_moves=max_moves, params=params)
        self.actions = Gen7SinglesActionSpace(team_size=team_size, max_moves=max_moves)
        self.deterministic = deterministic

        # Fail early if the checkpoint was trained with a different env shape.
        if self.model.observation_space.shape != (self.encoder.obs_dim,):
            raise ValueError(
                f"{path}: model expects obs shape {self.model.observation_space.shape}, "
                f"encoder produces ({self.encoder.obs_dim},)"
            )
        if self.model.action_space.n != self.actions.n_actions:
            raise ValueError(
                f"{path}: model has {self.model.action_space.n} actions, env has {self.actions.n_actions}"
            )

    def decision(self, state: State, opp_view: TeamView | None = None) -> list[BattleCommand]:
        obs = self.encoder.encode(state)                       # what it sees (its own side = sides[0])
        mask = self.actions.action_mask(state.sides[0].team)   # what it is allowed to do
        if not mask.any():                                     # should never happen mid-battle; just in case
            return [(0, 0)]
        action, _ = self.model.predict(obs, action_masks=mask, deterministic=self.deterministic)
        return [self.actions.decode(int(action))]              
class MaskedRandomPolicy(BattlePolicy):
    """Picks uniformly among LEGAL actions. Used before any checkpoint exists."""

    def __init__(self, team_size: int = 3, max_moves: int = 4, rng: np.random.Generator | None = None) -> None:
        self.actions = Gen7SinglesActionSpace(team_size=team_size, max_moves=max_moves)
        self.rng = rng if rng is not None else np.random.default_rng()

    def set_rng(self, rng: np.random.Generator) -> None:
        self.rng = rng

    def decision(self, state: State, opp_view: TeamView | None = None) -> list[BattleCommand]:
        legal = np.flatnonzero(self.actions.action_mask(state.sides[0].team))
        if len(legal) == 0:
            return [(0, 0)]
        return [self.actions.decode(int(self.rng.choice(legal)))]

class PoolOpponent(BattlePolicy):
    """Opponent that plays a different past checkpoint each battle, sampled from [delta*v, v]."""

    def __init__(
        self,
        delta: float = 0.5,
        team_size: int = 3,
        max_moves: int = 4,
        params: BattleRuleParam | None = None,
        deterministic: bool = False,
        device: str = "cpu",
        seed: int | None = None,
    ) -> None:
        if not 0.0 <= delta <= 1.0:
            raise ValueError(f"delta must be in [0, 1], got {delta}")
        self.delta = delta
        self.team_size = team_size
        self.max_moves = max_moves
        self.params = params
        self.deterministic = deterministic
        self.device = device

        self.rng = np.random.default_rng(seed)
        self.checkpoints: dict[int, str] = {}                 # version -> file path
        self._cache: dict[str, ModelBattlePolicy] = {}        # file path -> loaded model
        self._random = MaskedRandomPolicy(team_size, max_moves, rng=self.rng)

        self.current: BattlePolicy = self._random             # who plays the current battle
        self.current_version: int | None = None               # None = random player

    def add_checkpoint(self, path: str, version: int) -> None:
        self.checkpoints[int(version)] = str(path)

    def set_rng(self, rng: np.random.Generator) -> None:
        """Called by env.reset() with a per-episode seeded generator."""
        self.rng = rng
        self._random.set_rng(rng)

    def on_new_battle(self) -> None:
        versions = self.window()
        if not versions:                                      # nothing saved yet
            self.current, self.current_version = self._random, None
            return
        v = int(self.rng.choice(versions))
        self.current = self._load(self.checkpoints[v])
        self.current_version = v

    def decision(self, state: State, opp_view: TeamView | None = None) -> list[BattleCommand]:
        return self.current.decision(state, opp_view)

    def window(self) -> list[int]:
        """Saved versions inside [delta * latest, latest]."""
        if not self.checkpoints:
            return []
        latest = max(self.checkpoints)
        return sorted(v for v in self.checkpoints if v >= self.delta * latest)

    def _load(self, path: str) -> ModelBattlePolicy:
        if path not in self._cache:                           # load each file only once
            self._cache[path] = ModelBattlePolicy(
                path,
                team_size=self.team_size,
                max_moves=self.max_moves,
                params=self.params,
                deterministic=self.deterministic,
                device=self.device,
            )
        return self._cache[path]