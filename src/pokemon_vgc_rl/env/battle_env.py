"""Gymnasium environment wrapper for Gen 7 2-player single battles on vgc2.

Designed for MaskablePPO (`sb3-contrib`), dense-to-sparse reward annealing,
historical opponent self-play, and emergent behavior logging.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from sb3_contrib.common.wrappers import ActionMasker
from vgc2.agent import BattlePolicy
from vgc2.agent.battle import RandomBattlePolicy
from vgc2.battle_engine import BattleCommand, BattleEngine
from vgc2.battle_engine.constants import BattleRuleParam
from vgc2.battle_engine.damage_calculator import type_effectiveness_modifier
from vgc2.battle_engine.game_state import State, get_battle_teams
from vgc2.battle_engine.modifiers import Category, Stat
from vgc2.battle_engine.team import Team
from vgc2.battle_engine.view import StateView, TeamView

from pokemon_vgc_rl.env.actions import Gen7SinglesActionSpace
from pokemon_vgc_rl.env.observations import ObservationEncoder
from pokemon_vgc_rl.env.teams import clone_team, ensure_labeled_pair, generate_team_pool


class Gen7SinglesBattleEnv(gym.Env):
    """Single-battle (1v1 active with bench) Gymnasium environment over `vgc2`.

    Action space:
      Discrete(max_moves + (team_size - 1))
        - 0 .. max_moves - 1 : use active Pokemon's move i
        - max_moves .. end   : switch to reserve slot r = action - max_moves

    Observation space:
      Box(-1.0, 1.0, shape=(obs_dim,), dtype=float32)

    Reward:
      sparse_reward + dense_weight * dense_reward
        - sparse_reward: +1.0 on win, -1.0 on loss, 0.0 on tie or non-terminal step
        - dense_reward: HP fraction damage dealt minus HP fraction damage taken,
          plus +0.2 per opponent Pokemon fainted (super-effective and status moves
          are deliberately NOT rewarded, per proposal Section 3).
    """

    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        team_size: int = 3,
        max_moves: int = 4,
        team_pool: Sequence[Team] | None = None,
        n_pool_teams: int = 16,
        pool_seed: int = 42,
        fixed_matchup: tuple[Team, Team] | None = None,
        opponent: BattlePolicy | None = None,
        params: BattleRuleParam | None = None,
        turn_limit: int = 100,
        dense_weight: float = 0.0,
        strict_action_mask: bool = True,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.team_size = team_size
        self.max_moves = max_moves
        self.params = params if params is not None else BattleRuleParam()
        self.turn_limit = turn_limit
        self.dense_weight = float(np.clip(dense_weight, 0.0, 1.0))
        self.strict_action_mask = strict_action_mask
        self.render_mode = render_mode
        self.fixed_matchup = fixed_matchup

        if team_pool is not None:
            if len(team_pool) == 0:
                raise ValueError("team_pool must be non-empty")
            self.team_pool = list(team_pool)
        elif fixed_matchup is None:
            self.team_pool = generate_team_pool(
                n_teams=n_pool_teams,
                team_size=team_size,
                max_moves=max_moves,
                seed=pool_seed,
            )
        else:
            self.team_pool = [fixed_matchup[0], fixed_matchup[1]]

        self.opponent: BattlePolicy = opponent if opponent is not None else RandomBattlePolicy()
        self.action_codec = Gen7SinglesActionSpace(team_size=team_size, max_moves=max_moves)
        self.obs_encoder = ObservationEncoder(team_size=team_size, max_moves=max_moves, params=self.params)

        self.action_space = spaces.Discrete(self.action_codec.n_actions)
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.obs_encoder.obs_dim,),
            dtype=np.float32,
        )

        self._default_seed = pool_seed
        self.engine: BattleEngine | None = None
        self.team_views: tuple[TeamView, TeamView] | None = None
        self.state_views: tuple[StateView, StateView] | None = None
        self._episode_stats: dict[str, int] = {}

    def set_opponent(self, opponent: BattlePolicy) -> None:
        self.opponent = opponent

    def set_dense_weight(self, alpha: float) -> None:
        """Update dense shaping reward weight alpha in [0.0, 1.0] for reward annealing."""
        self.dense_weight = float(np.clip(alpha, 0.0, 1.0))

    def action_masks(self) -> np.ndarray:
        """Return boolean legal action mask for side 0 (compatible with sb3-contrib ActionMasker)."""
        if self.engine is None:
            return np.ones(self.action_codec.n_actions, dtype=bool)
        return self.action_codec.action_mask(self.engine.state.sides[0].team)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)

        if options and "matchup" in options:
            raw_t0, raw_t1 = options["matchup"]
        elif self.fixed_matchup is not None:
            raw_t0, raw_t1 = self.fixed_matchup
        else:
            idx0 = int(self.np_random.integers(0, len(self.team_pool)))
            idx1 = int(self.np_random.integers(0, len(self.team_pool)))
            raw_t0, raw_t1 = self.team_pool[idx0], self.team_pool[idx1]

        team0 = clone_team(raw_t0)
        team1 = clone_team(raw_t1)
        ensure_labeled_pair(team0, team1)

        team_views = (TeamView(team0), TeamView(team1))
        state = State(get_battle_teams((team0, team1), n_active=1))
        state_views = (StateView(state, 0, team_views), StateView(state, 1, team_views))

        # Per-episode seeded RNG streams for accuracy, secondary effects, status checks, and seeded opponents.
        ep_seeds = self.np_random.integers(0, 2**31 - 1, size=7)
        acc_rng = ((np.random.default_rng(int(ep_seeds[0])),), (np.random.default_rng(int(ep_seeds[1])),))
        eff_rng = ((np.random.default_rng(int(ep_seeds[2])),), (np.random.default_rng(int(ep_seeds[3])),))
        sta_rng = ((np.random.default_rng(int(ep_seeds[4])),), (np.random.default_rng(int(ep_seeds[5])),))
        if hasattr(self.opponent, "set_rng"):
            self.opponent.set_rng(np.random.default_rng(int(ep_seeds[6])))

        self.engine = BattleEngine(
            state=state,
            params=self.params,
            acc_rng=acc_rng,
            eff_rng=eff_rng,
            sta_rng=sta_rng,
            turn_limit=self.turn_limit,
            debug=False,
        )
        self.team_views = team_views
        self.state_views = state_views
        self.opponent.on_new_battle()
        self._episode_stats = {
            "turns": 0,
            "switches": 0,
            "moves": 0,
            "status_moves": 0,
            "super_effective_moves": 0,
            "struggles": 0,
        }

        obs = self._get_obs()
        info = {
            "turn": 0,
            "action_mask": self.action_masks(),
        }
        return obs, info

    def step(self, action: int | np.integer) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self.engine is None or self.state_views is None or self.team_views is None:
            raise RuntimeError("Environment must be reset() before calling step().")

        action_int = int(action)
        mask = self.action_masks()
        if not (0 <= action_int < self.action_codec.n_actions):
            raise ValueError(f"Action {action_int} out of bounds [0, {self.action_codec.n_actions - 1}]")
        if not mask[action_int]:
            if self.strict_action_mask:
                raise ValueError(
                    f"Illegal action {action_int} ({self.action_codec.describe(action_int)}) selected; "
                    f"legal mask={mask.tolist()}"
                )
            legal_indices = np.flatnonzero(mask)
            if len(legal_indices) == 0:
                raise RuntimeError("No legal actions available in non-terminal battle state.")
            action_int = int(legal_indices[0])

        my_team = self.engine.state.sides[0].team
        opp_team = self.engine.state.sides[1].team

        # Snapshot pre-turn metrics for dense shaping & emergent behavior logging.
        pre_my_hp = self._team_hp_fraction_sum(my_team)
        pre_opp_hp = self._team_hp_fraction_sum(opp_team)
        pre_opp_fainted = self._team_fainted_count(opp_team)

        step_behavior = self._classify_action(action_int, my_team, opp_team)

        # Guard the rare upstream vgc2 StopIteration edge case when all remaining PP moves are disabled.
        self._prepare_struggle_if_all_disabled(my_team, action_int)

        my_cmd: list[BattleCommand] = [self.action_codec.decode(action_int)]
        opp_cmd = self._sanitize_opponent_command(
            self.opponent.decision(self.state_views[1], self.team_views[0]),
            opp_team,
        )

        self.engine.run_turn((my_cmd, opp_cmd))

        # Determine true terminal / truncated outcome.
        # Note: upstream vgc2 sets `winning_side = int(hp0 > hp1)` on turn_limit (inverted);
        # we explicitly recompute the tie-breaker winner here when turn_limit is reached.
        terminated = bool(self.engine.state.terminal())
        truncated = False
        winning_side = self.engine.winning_side
        if not terminated and self.engine.turn >= self.engine.turn_limit:
            truncated = True
            hp0 = my_team.tie_breaker()
            hp1 = opp_team.tie_breaker()
            if hp0 > hp1:
                winning_side = 0
            elif hp1 > hp0:
                winning_side = 1
            else:
                winning_side = -1
            self.engine.winning_side = winning_side

        # Compute sparse + annealed dense reward.
        post_my_hp = self._team_hp_fraction_sum(my_team)
        post_opp_hp = self._team_hp_fraction_sum(opp_team)
        post_opp_fainted = self._team_fainted_count(opp_team)

        damage_dealt_frac = max(0.0, pre_opp_hp - post_opp_hp)
        damage_taken_frac = max(0.0, pre_my_hp - post_my_hp)
        opp_fainted_delta = max(0, post_opp_fainted - pre_opp_fainted)

        dense_reward = (damage_dealt_frac - damage_taken_frac) + 0.2 * opp_fainted_delta
        sparse_reward = 0.0
        if terminated or truncated:
            if winning_side == 0:
                sparse_reward = 1.0
            elif winning_side == 1:
                sparse_reward = -1.0

        reward = float(sparse_reward + self.dense_weight * dense_reward)

        self._episode_stats["turns"] += 1
        if step_behavior["is_switch"]:
            self._episode_stats["switches"] += 1
        elif step_behavior["is_struggle"]:
            self._episode_stats["struggles"] += 1
        else:
            self._episode_stats["moves"] += 1
            if step_behavior["is_status_move"]:
                self._episode_stats["status_moves"] += 1
            if step_behavior["is_super_effective"]:
                self._episode_stats["super_effective_moves"] += 1

        obs = self._get_obs()
        info: dict[str, Any] = {
            "turn": self.engine.turn,
            "winning_side": winning_side,
            "sparse_reward": sparse_reward,
            "dense_reward": dense_reward,
            "action_mask": self.action_masks(),
            **step_behavior,
        }
        if terminated or truncated:
            info["episode_behavior"] = dict(self._episode_stats)

        return obs, reward, terminated, truncated, info

    def render(self) -> str | None:
        if self.render_mode == "ansi" and self.engine is not None:
            return str(self.engine)
        return None

    def _get_obs(self) -> np.ndarray:
        assert self.state_views is not None
        return self.obs_encoder.encode(self.state_views[0])

    def _classify_action(self, action_int: int, my_team, opp_team) -> dict[str, Any]:
        is_switch = self.action_codec.is_switch_action(action_int)
        is_struggle = (not is_switch) and self.action_codec.is_struggle_state(my_team)
        is_status_move = False
        is_super_effective = False

        if not is_switch and not is_struggle and my_team.active:
            active = my_team.active[0]
            move_idx = self.action_codec.move_index(action_int)
            if move_idx < len(active.battling_moves):
                move = active.battling_moves[move_idx].constants
                if move.category == Category.OTHER:
                    is_status_move = True
                elif move.base_power > 0 and opp_team.active:
                    eff = type_effectiveness_modifier(self.params, move.pkm_type, opp_team.active[0].types)
                    is_super_effective = eff > 1.0

        action_type = "switch" if is_switch else ("struggle" if is_struggle else "move")
        return {
            "action_type": action_type,
            "is_switch": is_switch,
            "is_struggle": is_struggle,
            "is_status_move": is_status_move,
            "is_super_effective": is_super_effective,
        }

    def _prepare_struggle_if_all_disabled(self, team, action_int: int) -> None:
        """Prevent upstream StopIteration if all remaining PP moves are disabled."""
        if self.action_codec.is_switch_action(action_int) or not team.active:
            return
        active = team.active[0]
        if self.action_codec.is_struggle_state(team) and any(m.pp > 0 for m in active.battling_moves):
            # All moves with PP > 0 are disabled; clear PP so engine cleanly invokes STRUGGLE.
            for m in active.battling_moves:
                if m.disabled:
                    m.pp = 0

    def _sanitize_opponent_command(self, opp_cmd: list[BattleCommand], opp_team) -> list[BattleCommand]:
        """Ensure opponent command is valid for singles and guards against all-disabled crash."""
        if not opp_cmd:
            return [(0, 0)]
        cmd = opp_cmd[0]
        if cmd[0] >= 0 and opp_team.active:
            active = opp_team.active[0]
            if self.action_codec.is_struggle_state(opp_team) and any(m.pp > 0 for m in active.battling_moves):
                for m in active.battling_moves:
                    if m.disabled:
                        m.pp = 0
        return [cmd]

    @staticmethod
    def _team_hp_fraction_sum(team) -> float:
        total = 0.0
        for pkm in team.active + team.reserve:
            max_hp = pkm.constants.stats[Stat.MAX_HP]
            if max_hp > 0:
                total += pkm.hp / max_hp
        return total

    @staticmethod
    def _team_fainted_count(team) -> int:
        return sum(1 for pkm in team.active + team.reserve if pkm.fainted())


def _mask_fn(env: gym.Env) -> np.ndarray:
    return env.unwrapped.action_masks()  # type: ignore[attr-defined]


def make_masked_env(
    mask_fn: Callable[[gym.Env], np.ndarray] = _mask_fn,
    **env_kwargs: Any,
) -> ActionMasker:
    """Factory returning a `Gen7SinglesBattleEnv` wrapped with `sb3_contrib.ActionMasker`."""
    base_env = Gen7SinglesBattleEnv(**env_kwargs)
    return ActionMasker(base_env, mask_fn)
