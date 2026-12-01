"""Compact, normalized observation vector encoder for Gen 7 single battles.

Follows Section 2 of the project proposal:
  - Active Pokemon HP fractions
  - Remaining healthy team counts (using public/revealed info for opponent)
  - Active stat boosts and major status conditions
  - Available move base powers, accuracies, PP fractions, categories, STAB,
    type-matchup multipliers against the opponent's active Pokemon, usability,
    and priority
  - Benched reserve HP fractions, alive flags, and offensive/defensive type matchups
  - Field conditions (Gen 7 weather, Gen 7 terrains, Trick Room) and side conditions
"""

from __future__ import annotations

import numpy as np
from vgc2.battle_engine.constants import BattleRuleParam
from vgc2.battle_engine.damage_calculator import type_effectiveness_modifier
from vgc2.battle_engine.game_state import State
from vgc2.battle_engine.modifiers import Category, Stat, Status, Terrain, Type, Weather
from vgc2.battle_engine.pokemon import BattlingPokemon

_STATUS_SLOTS: tuple[Status, ...] = (
    Status.SLEEP,
    Status.BURN,
    Status.FROZEN,
    Status.PARALYZED,
    Status.POISON,
    Status.TOXIC,
)
_GEN7_WEATHER_SLOTS: tuple[Weather, ...] = (Weather.RAIN, Weather.SUN, Weather.SAND)
_GEN7_TERRAIN_SLOTS: tuple[Terrain, ...] = (
    Terrain.ELECTRIC_TERRAIN,
    Terrain.GRASSY_TERRAIN,
    Terrain.MISTY_TERRAIN,
    Terrain.PSYCHIC_TERRAIN,
)

_MOVE_FEAT_DIM = 10
_RESERVE_FEAT_DIM = 4


class ObservationEncoder:
    """Encodes a player's `StateView` into a fixed-length float32 vector in [-1, 1]."""

    def __init__(
        self,
        team_size: int = 3,
        max_moves: int = 4,
        params: BattleRuleParam | None = None,
    ) -> None:
        self.team_size = team_size
        self.max_moves = max_moves
        self.n_reserve = team_size - 1
        self.params = params if params is not None else BattleRuleParam()

        self.obs_dim = (
            2  # my_active_hp_frac, opp_active_hp_frac
            + 2  # my_healthy_frac, opp_healthy_frac (public)
            + 7 * 2  # my_boosts[1:8], opp_boosts[1:8]
            + len(_STATUS_SLOTS) * 2  # my_status one-hot, opp_status one-hot
            + 2  # my_speed_norm, opp_speed_norm
            + self.max_moves * _MOVE_FEAT_DIM  # own active moves
            + self.n_reserve * _RESERVE_FEAT_DIM  # own reserve bench
            + len(_GEN7_WEATHER_SLOTS)  # Gen 7 weather (Rain, Sun, Sand)
            + len(_GEN7_TERRAIN_SLOTS)  # Gen 7 terrains (Electric, Grassy, Misty, Psychic)
            + 1  # trick room
            + 5 * 2  # own & opponent side conditions (reflect, lightscreen, tailwind, sr, tspikes)
        )

    def encode(self, state_view: State) -> np.ndarray:
        """Encode `state_view` (from side 0's perspective) into a 1D float32 array."""
        obs = np.zeros(self.obs_dim, dtype=np.float32)
        idx = 0

        my_side = state_view.sides[0]
        opp_side = state_view.sides[1]
        my_team = my_side.team
        opp_team = opp_side.team

        my_active: BattlingPokemon | None = my_team.active[0] if my_team.active else None
        opp_active: BattlingPokemon | None = opp_team.active[0] if opp_team.active else None

        # 1. Active HP fractions (2)
        obs[idx] = self._hp_frac(my_active)
        obs[idx + 1] = self._hp_frac(opp_active)
        idx += 2

        # 2. Remaining healthy team fractions using only observable info (2)
        my_healthy = sum(1 for p in my_team.active + my_team.reserve if not p.fainted())
        opp_revealed_fainted = sum(1 for p in opp_team.active + opp_team.reserve if p.fainted())
        opp_healthy_est = max(0, self.team_size - opp_revealed_fainted)
        obs[idx] = my_healthy / self.team_size
        obs[idx + 1] = opp_healthy_est / self.team_size
        idx += 2

        # 3. Stat boosts for own & opponent active Pokemon (14)
        for pkm in (my_active, opp_active):
            if pkm is not None:
                for b_i in range(1, 8):
                    obs[idx + b_i - 1] = np.clip(pkm.boosts[b_i] / 6.0, -1.0, 1.0)
            idx += 7

        # 4. Major status one-hot for own & opponent active Pokemon (12)
        for pkm in (my_active, opp_active):
            if pkm is not None and pkm.status in _STATUS_SLOTS:
                obs[idx + _STATUS_SLOTS.index(pkm.status)] = 1.0
            idx += len(_STATUS_SLOTS)

        # 5. Normalized speed stats (2)
        obs[idx] = self._speed_norm(my_active)
        obs[idx + 1] = self._speed_norm(opp_active)
        idx += 2

        # 6. Own active Pokemon move features (max_moves * 10)
        opp_types = list(opp_active.types) if opp_active is not None else []
        if my_active is not None:
            my_types = list(my_active.types)
            for m_i, b_move in enumerate(my_active.battling_moves[: self.max_moves]):
                base = idx + m_i * _MOVE_FEAT_DIM
                m_const = b_move.constants
                obs[base + 0] = np.clip(m_const.base_power / 140.0, 0.0, 1.0)
                obs[base + 1] = np.clip(m_const.accuracy, 0.0, 1.0)
                obs[base + 2] = (b_move.pp / m_const.max_pp) if m_const.max_pp > 0 else 0.0
                if m_const.category == Category.OTHER:
                    obs[base + 3] = 1.0
                elif m_const.category == Category.PHYSICAL:
                    obs[base + 4] = 1.0
                elif m_const.category == Category.SPECIAL:
                    obs[base + 5] = 1.0
                if opp_types and m_const.category != Category.OTHER and m_const.base_power > 0:
                    eff = type_effectiveness_modifier(self.params, m_const.pkm_type, opp_types)
                    obs[base + 6] = np.clip(eff / 4.0, 0.0, 1.0)
                elif m_const.category == Category.OTHER:
                    obs[base + 6] = 0.25  # Neutral reference for status moves
                obs[base + 7] = 1.0 if (m_const.pkm_type in my_types and m_const.pkm_type != Type.TYPELESS) else 0.0
                obs[base + 8] = 1.0 if (b_move.pp > 0 and not b_move.disabled) else 0.0
                obs[base + 9] = np.clip(m_const.priority / 5.0, -1.0, 1.0)
        idx += self.max_moves * _MOVE_FEAT_DIM

        # 7. Own reserve bench features (n_reserve * 4)
        for r_i, reserve_pkm in enumerate(my_team.reserve[: self.n_reserve]):
            base = idx + r_i * _RESERVE_FEAT_DIM
            alive = not reserve_pkm.fainted()
            obs[base + 0] = self._hp_frac(reserve_pkm)
            obs[base + 1] = 1.0 if alive else 0.0
            if alive and opp_types:
                best_off = 0.0
                for b_move in reserve_pkm.battling_moves:
                    if b_move.pp > 0 and b_move.constants.base_power > 0 and b_move.constants.category != Category.OTHER:
                        eff = type_effectiveness_modifier(self.params, b_move.constants.pkm_type, opp_types)
                        if eff > best_off:
                            best_off = eff
                obs[base + 2] = np.clip(best_off / 4.0, 0.0, 1.0)

                worst_def = 0.0
                res_types = list(reserve_pkm.types)
                for opp_t in opp_types:
                    eff = type_effectiveness_modifier(self.params, opp_t, res_types)
                    if eff > worst_def:
                        worst_def = eff
                obs[base + 3] = np.clip(worst_def / 4.0, 0.0, 1.0)
        idx += self.n_reserve * _RESERVE_FEAT_DIM

        # 8. Field conditions: Gen 7 Weather (3), Gen 7 Terrain (4), Trick Room (1)
        if state_view.weather in _GEN7_WEATHER_SLOTS:
            obs[idx + _GEN7_WEATHER_SLOTS.index(state_view.weather)] = 1.0
        idx += len(_GEN7_WEATHER_SLOTS)

        if state_view.field in _GEN7_TERRAIN_SLOTS:
            obs[idx + _GEN7_TERRAIN_SLOTS.index(state_view.field)] = 1.0
        idx += len(_GEN7_TERRAIN_SLOTS)

        obs[idx] = 1.0 if state_view.trickroom else 0.0
        idx += 1

        # 9. Side conditions for own side and opponent side (5 + 5)
        for side in (my_side, opp_side):
            cond = side.conditions
            obs[idx + 0] = 1.0 if cond.reflect else 0.0
            obs[idx + 1] = 1.0 if cond.lightscreen else 0.0
            obs[idx + 2] = 1.0 if cond.tailwind else 0.0
            obs[idx + 3] = 1.0 if cond.stealth_rock else 0.0
            obs[idx + 4] = 1.0 if cond.poison_spikes else 0.0
            idx += 5

        np.clip(obs, -1.0, 1.0, out=obs)
        return obs

    @staticmethod
    def _hp_frac(pkm: BattlingPokemon | None) -> float:
        if pkm is None:
            return 0.0
        max_hp = pkm.constants.stats[Stat.MAX_HP]
        if max_hp <= 0:
            return 0.0
        return float(np.clip(pkm.hp / max_hp, 0.0, 1.0))

    @staticmethod
    def _speed_norm(pkm: BattlingPokemon | None) -> float:
        if pkm is None:
            return 0.0
        return float(np.clip(pkm.constants.stats[Stat.SPEED] / 500.0, 0.0, 1.0))
