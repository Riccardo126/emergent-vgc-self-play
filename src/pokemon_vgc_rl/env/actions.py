"""Gen 7 2-player single-battle action space and legality masking.

Standard Generation 7 single battles (excluding Gen 8 Dynamax/Gigantamax and
Gen 9 Terastallization) expose the following discrete turn actions for the
active Pokemon:
  - Actions 0 .. max_moves - 1: Use move slot i against the opponent's active Pokemon.
  - Actions max_moves .. max_moves + (team_size - 1) - 1: Switch active Pokemon
    to reserve bench slot r = action - max_moves.
  - Struggle fallback: When all moves are exhausted (0 PP) or otherwise unusable,
    action 0 is kept legal to invoke Struggle via the battle engine.
"""

from __future__ import annotations

import numpy as np
from vgc2.battle_engine import BattleCommand
from vgc2.battle_engine.team import BattlingTeam


class Gen7SinglesActionSpace:
    """Discrete action encoder/decoder and legal action mask for Gen 7 singles."""

    def __init__(self, team_size: int = 3, max_moves: int = 4) -> None:
        if team_size < 1:
            raise ValueError(f"team_size must be >= 1, got {team_size}")
        if max_moves < 1 or max_moves > 4:
            raise ValueError(f"max_moves must be in [1, 4] for standard Gen 7, got {max_moves}")

        self.team_size = team_size
        self.max_moves = max_moves
        self.n_reserve = team_size - 1
        self.n_actions = max_moves + self.n_reserve

    def is_move_action(self, action: int) -> bool:
        return 0 <= action < self.max_moves

    def is_switch_action(self, action: int) -> bool:
        return self.max_moves <= action < self.n_actions

    def move_index(self, action: int) -> int:
        if not self.is_move_action(action):
            raise ValueError(f"Action {action} is not a move action (valid: 0..{self.max_moves - 1})")
        return int(action)

    def reserve_index(self, action: int) -> int:
        if not self.is_switch_action(action):
            raise ValueError(
                f"Action {action} is not a switch action (valid: {self.max_moves}..{self.n_actions - 1})"
            )
        return int(action - self.max_moves)

    def decode(self, action: int) -> BattleCommand:
        """Convert discrete action index into a vgc2 BattleCommand `(action, target)`."""
        action_int = int(action)
        if not (0 <= action_int < self.n_actions):
            raise ValueError(f"Action {action_int} out of bounds [0, {self.n_actions - 1}]")

        if self.is_move_action(action_int):
            # In singles, opponent active target is always index 0.
            return (action_int, 0)
        return (-1, self.reserve_index(action_int))

    def encode(self, cmd: BattleCommand) -> int:
        """Convert a vgc2 BattleCommand back to a discrete action index."""
        act, target = int(cmd[0]), int(cmd[1])
        if act >= 0:
            if not (0 <= act < self.max_moves):
                raise ValueError(f"Move index {act} out of bounds [0, {self.max_moves - 1}]")
            return act
        if not (0 <= target < self.n_reserve):
            raise ValueError(f"Reserve index {target} out of bounds [0, {self.n_reserve - 1}]")
        return self.max_moves + target

    def describe(self, action: int) -> str:
        action_int = int(action)
        if self.is_move_action(action_int):
            return f"MOVE_{action_int}"
        if self.is_switch_action(action_int):
            return f"SWITCH_{self.reserve_index(action_int)}"
        raise ValueError(f"Action {action_int} out of bounds [0, {self.n_actions - 1}]")

    def is_struggle_state(self, team: BattlingTeam) -> bool:
        """Return True if the active Pokemon has no usable (PP > 0 and not disabled) move."""
        if not team.active or team.active[0].fainted():
            return False
        moves = team.active[0].battling_moves[: self.max_moves]
        return len(moves) > 0 and not any(m.pp > 0 and not m.disabled for m in moves)

    def action_mask(self, team: BattlingTeam) -> np.ndarray:
        """Compute boolean legality mask of shape `(n_actions,)` for `team`."""
        mask = np.zeros(self.n_actions, dtype=bool)
        if team.fainted() or not team.active:
            return mask

        active = team.active[0]
        if not active.fainted():
            for idx, move in enumerate(active.battling_moves[: self.max_moves]):
                if move.pp > 0 and not move.disabled:
                    mask[idx] = True

        for r_idx, reserve_pkm in enumerate(team.reserve[: self.n_reserve]):
            if not reserve_pkm.fainted():
                mask[self.max_moves + r_idx] = True

        # Struggle fallback: if all moves are unusable (e.g. 0 PP), allow action 0
        # so the active Pokemon can Struggle (in addition to any legal switches).
        if not active.fainted() and not mask[: self.max_moves].any() and len(active.battling_moves) > 0:
            mask[0] = True

        return mask
