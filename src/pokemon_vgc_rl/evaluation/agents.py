
"""Agent interfaces and policies for battle evaluation."""

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray

from vgc2.agent import BattlePolicy
from vgc2.battle_engine.view import StateView, TeamView
from pathlib import Path
from sb3_contrib import MaskablePPO
from vgc2.battle_engine import BattleCommand
from pokemon_vgc_rl.env.observations import ObservationEncoder

from pokemon_vgc_rl.env.actions import Gen7SinglesActionSpace


class BaseAgent(ABC):
    """Common interface for evaluation agents."""

    name: str

    def reset(self, seed: int | None = None) -> None:
        """Reset the agent at the beginning of a battle."""
        pass

    # The @abstractmethod decorator indicates that this method must
    # be implemented by any subclass of BaseAgent. It defines the
    # interface for selecting an action based on the current
    # observation and action mask.
    @abstractmethod
    def select_action(  # Returns the action index to take.
        self,
        observation: NDArray[np.float32],
        action_mask: NDArray[np.bool_],
        *,
        state_view: StateView | None = None,
        opponent_team_view: TeamView | None = None,
    ) -> int:
        """Select a legal action given the current observation."""

        # StateView and TeamView provide the additional battle
        # information required by native vgc2 policies.

        raise NotImplementedError


class UniformRandomAgent(BaseAgent):
    """Sample uniformly from all currently legal actions."""

    name = "uniform_random"

    def __init__(self, seed: int | None = None):
        self.reset(seed)

    def reset(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(seed)

    def select_action(
        self,
        observation: NDArray[np.float32],
        action_mask: NDArray[np.bool_],
        *,
        state_view: StateView | None = None,
        opponent_team_view: TeamView | None = None,
    ) -> int:

        mask = np.asarray(action_mask, dtype=bool)

        if mask.ndim != 1:
            raise ValueError("Action mask must be one-dimensional.")

        # Find the indices of all legal actions based on the action
        # mask. This agent does not use any strategy or learning;
        # it simply samples uniformly from the available actions.
        legal_actions = np.flatnonzero(mask)

        if legal_actions.size == 0:
            raise ValueError("No legal actions available.")

        # Randomly select an action from the array of legal actions
        # and return its index as an integer.
        return int(self.rng.choice(legal_actions))


class VGCPolicyAdapter(BaseAgent):
    """Adapt native vgc2 policies to discrete Gymnasium actions."""

    def __init__(
        self,
        policy: BattlePolicy,
        action_codec: Gen7SinglesActionSpace,
        seed: int | None = None,
    ):
        self.policy = policy  # Native vgc2 policy.

        # Converts between native BattleCommands and discrete
        # Gymnasium action indices.
        self.action_codec = action_codec

        self.name = type(policy).__name__  # Retrieve the policy class name.

        self.reset(seed)

    def reset(self, seed: int | None = None) -> None:
        """Reset the policy and its fallback counter."""

        self.rng = np.random.default_rng(seed)

        # Count how many times the original policy proposes
        # an invalid action that requires a fallback.
        self.fallback_count = 0

        # Check whether the native policy supports an external
        # random number generator.
        set_rng = getattr(self.policy, "set_rng", None)

        if callable(set_rng):
            # Generate a separate seed for the native policy,
            # keeping its RNG independent from the fallback RNG.
            policy_seed = int(self.rng.integers(0, 2**31 - 1))
            set_rng(np.random.default_rng(policy_seed))

        # Notify the native policy that a new battle has started.
        self.policy.on_new_battle()

    def select_action(
        self,
        observation: NDArray[np.float32],
        action_mask: NDArray[np.bool_],
        *,
        state_view: StateView | None = None,
        opponent_team_view: TeamView | None = None,
    ) -> int:

        # Native vgc2 policies require a StateView rather than
        # just the numerical Gymnasium observation.
        if state_view is None:
            raise ValueError("A StateView is required.")

        mask = np.asarray(action_mask, dtype=bool)

        # Verify that the mask size matches the action space.
        if mask.shape != (self.action_codec.n_actions,):
            raise ValueError("Invalid action mask shape.")

        legal_actions = np.flatnonzero(mask)

        if legal_actions.size == 0:
            raise ValueError("No legal actions available.")

        # Delegate the decision-making process to the original
        # vgc2 policy without modifying its internal strategy.
        commands = self.policy.decision(
            state_view,
            opponent_team_view,
        )

        # In singles battles, only one Pokemon is active per side,
        # so the policy must return exactly one BattleCommand.
        if commands is not None and len(commands) == 1:
            try:
                move, target = commands[0]

                # A move index of -1 indicates a switch, while
                # non-negative indices represent move slots.
                # In singles, the opponent's active target is 0.
                if move == -1 or (move >= 0 and target == 0):

                    # Convert the native BattleCommand into
                    # a discrete Gymnasium action index.
                    action = self.action_codec.encode(commands[0])

                    # Return the proposed action only if it is
                    # allowed by the current action mask.
                    if mask[action]:
                        return int(action)

            except (ValueError, TypeError, IndexError):
                # Invalid commands are handled by the fallback below.
                pass

        # If the native policy proposes an invalid action,
        # record the event and uniformly sample a legal alternative.
        self.fallback_count += 1

        return int(self.rng.choice(legal_actions))


class PPOAgent(BaseAgent):
    """Evaluate a trained MaskablePPO policy."""

    def __init__(
        self,
        model: MaskablePPO,
        name: str = "ppo",
    ):
        self.model = model  # Stores the trained RL model.
        self.name = name
        self.checkpoint: str | None = None

    # The classmethod decorator allows us to create a PPOAgent
    # directly from a saved checkpoint without manually loading
    # the model before initializing the agent.
    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        name: str | None = None,
        device: str = "cpu",
    ) -> "PPOAgent":

        # Load the trained policy and its learned parameters.
        # CPU inference is sufficient for our small MLP.
        model = MaskablePPO.load(path, device=device)

        agent = cls(model=model, name=Path(path).stem if name is None else name)
        agent.checkpoint = Path(path).name
        return agent

    def select_action(
        self,
        observation: NDArray[np.float32],
        action_mask: NDArray[np.bool_],
        *,
        state_view: StateView | None = None,
        opponent_team_view: TeamView | None = None,
    ) -> int:

        mask = np.asarray(action_mask, dtype=bool)

        # Verify that the mask matches the action space
        # of the trained model.
        if mask.shape != (self.model.action_space.n,):
            raise ValueError("Invalid action mask shape.")

        if not mask.any():
            raise ValueError("No legal actions available.")

        # Use the trained neural network to select an action.
        # The action mask prevents illegal actions from being
        # selected, while deterministic=True selects the action
        # with the highest probability instead of sampling.
        action, _ = self.model.predict(
            observation,
            action_masks=mask,
            deterministic=True,
        )

        # SB3 returns a NumPy value or array. Convert the
        # selected action into a standard Python integer.
        action = int(np.asarray(action).item())

        # Verify that the model has respected the action mask.
        # Unlike native policies, MaskablePPO should already
        # exclude illegal actions, so no fallback is applied.
        if not (0 <= action < len(mask)) or not mask[action]:
            raise RuntimeError("PPO selected an illegal action.")

        return action


class AgentOpponentAdapter(BattlePolicy):
    """Allow any evaluation agent to act as a native vgc2 opponent."""

    def __init__(
        self,
        agent: BaseAgent,
        action_codec: Gen7SinglesActionSpace,
        obs_encoder: ObservationEncoder,
    ):
        self.agent = agent
        self.name = agent.name

        # Reuse the environment's action codec and observation
        # encoder to ensure compatibility with both players.
        self.action_codec = action_codec
        self.obs_encoder = obs_encoder

        self.rng = np.random.default_rng()

    def set_rng(self, rng: np.random.Generator) -> None:
        """Receive the seeded RNG provided by the environment."""

        self.rng = rng

    def on_new_battle(self) -> None:
        """Reset the wrapped agent at the beginning of each battle."""

        # Derive a reproducible seed from the opponent's RNG,
        # independently from the agent playing on side 0.
        seed = int(self.rng.integers(0, 2**31 - 1))

        self.agent.reset(seed=seed)

    def decision(
        self,
        state: StateView,
        opp_view: TeamView | None = None,
    ) -> list[BattleCommand]:

        # StateView represents the battle from the current
        # player's perspective, including when it plays as side 1.
        observation = self.obs_encoder.encode(state)

        # The player's own team is represented by sides[0]
        # within its perspective-specific state view.
        own_team = state.sides[0].team

        action_mask = self.action_codec.action_mask(own_team)

        # Delegate action selection to the wrapped agent,
        # regardless of whether it is random, heuristic or PPO.
        action = self.agent.select_action(
            observation=observation,
            action_mask=action_mask,
            state_view=state,
            opponent_team_view=opp_view,
        )

        # Verify that the selected action is legal before
        # passing the command to the battle engine.
        if not (0 <= action < len(action_mask)):
            raise ValueError("Opponent action out of bounds.")

        if not action_mask[action]:
            raise RuntimeError("Opponent selected an illegal action.")

        # Convert the discrete action index back into a native
        # BattleCommand required by the vgc2 simulator.
        return [self.action_codec.decode(action)]
