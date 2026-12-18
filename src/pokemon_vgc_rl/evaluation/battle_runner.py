
"""Functions for running and recording evaluation battles."""

from typing import Any

import numpy as np

from pokemon_vgc_rl.env import Gen7SinglesBattleEnv
from pokemon_vgc_rl.evaluation.agents import AgentOpponentAdapter, BaseAgent


def run_battle(
    env: Gen7SinglesBattleEnv,
    agent: BaseAgent,
    seed: int = 42,
    team_indices: tuple[int, int] | None = None
) -> dict[str, Any]:
    """Run a single evaluation battle and collect its results."""

    # Disable reward shaping during evaluation.
    # The final reward should reflect only the battle outcome.
    original_weight = env.dense_weight
    try:
        env.set_dense_weight(0.0)
        return _play_battle(env, agent, seed, team_indices)
    finally:
        env.set_dense_weight(original_weight)


def _play_battle(
    env: Gen7SinglesBattleEnv,
    agent: BaseAgent,
    seed: int,
    team_indices: tuple[int, int] | None,
) -> dict[str, Any]:

    # Generate independent seeds for the environment and agent
    # to make their random processes reproducible.
    env_seed, agent_seed = np.random.SeedSequence(
        seed
    ).generate_state(2)


    options = None

    # If explicit team indices are provided, select the corresponding
    # teams from the fixed pool instead of sampling them randomly.
    if team_indices is not None:

        team_0, team_1 = team_indices

        if not all(
            0 <= idx < len(env.team_pool)
            for idx in team_indices
        ):
            raise ValueError("Team index out of bounds.")

        options = {
            "matchup": (
                env.team_pool[team_0],
                env.team_pool[team_1],
            )
        }

    # Reset the environment using either an explicit matchup
    # or its original team-selection mechanism.
    obs, info = env.reset(
        seed=int(env_seed),
        options=options,
    )

    agent.reset(seed=int(agent_seed))

    terminated = False
    truncated = False
    total_reward = 0.0


    # Execute turns until the battle naturally ends or reaches the maximum number of allowed turns.
    while not (terminated or truncated):

        mask = env.action_masks()

        # Pass both the numerical observation and native battle views to support different types of evaluation agents.
        action = agent.select_action(
            observation=obs,
            action_mask=mask,
            state_view=env.state_views[0],
            opponent_team_view=env.team_views[1],
        )

        # Execute the selected action and receive the updated observation, reward and battle termination flags.
        obs, reward, terminated, truncated, info = env.step(action)

        total_reward += reward

    # Retrieve the behavioral counters already collected by the environment throughout the battle.
    behavior = info["episode_behavior"]

    winning_side = info["winning_side"]

    # Translate the winning side into an outcome from the perspective of the evaluated agent (side 0).
    if winning_side == 0:
        outcome = "win"
    elif winning_side == 1:
        outcome = "loss"
    elif winning_side == -1:
        outcome = "draw"
    else:
        raise RuntimeError(f"Unknown winning side: {winning_side}")

    #DICTIONARY TO STORE BATTLE RESULTS
    # Store one structured record per battle, which can later be exported to CSV and used to calculate metrics.
    return {

        "agent": agent.name,
        "opponent": getattr(env.opponent,"name",type(env.opponent).__name__,), # Retrieve the opponent's custom name if available; otherwise, use its class name as a fallback.
        "seed": seed,
        "env_seed": int(env_seed),
        "agent_seed": int(agent_seed),
        "winning_side": winning_side,
        "outcome": outcome,
        "total_reward": total_reward,
        "terminated": terminated,
        "truncated": truncated,
        "fallback_count": getattr(agent, "fallback_count", 0), **behavior,
        "side0_team_index": (team_indices[0] if team_indices is not None else None),
        "side1_team_index": (team_indices[1] if team_indices is not None else None),

    }


def run_batch(
    env: Gen7SinglesBattleEnv,
    agent: BaseAgent,
    n_battles: int = 100,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Run multiple evaluation battles and collect their results."""

    if n_battles <= 0:
        raise ValueError("Number of battles must be positive.")

    results = []

    # Generate independent seed sequences for each battle,
    # allowing the same experimental setup to be reproduced.
    battle_seeds = np.random.SeedSequence(seed).spawn(n_battles)

    for i, seed_sequence in enumerate(battle_seeds):

        battle_seed = int(seed_sequence.generate_state(1)[0])

        # Reuse the single-battle function instead of
        # duplicating the simulation logic.
        result = run_battle(
            env=env,
            agent=agent,
            seed=battle_seed,
        )

        # Store additional information to identify each
        # battle within the current experimental batch.
        result["battle_index"] = i
        result["batch_seed"] = seed

        results.append(result)

    return results

def run_paired_batch(
    env: Gen7SinglesBattleEnv,
    agent_a: BaseAgent,
    agent_b: BaseAgent,
    n_pairs: int = 50,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Evaluate two agents using paired battles."""

    if n_pairs <= 0:
        raise ValueError("Number of pairs must be positive.")

    if len(env.team_pool) < 2:
        raise ValueError("At least two teams are required.")

    if agent_a is agent_b:
        raise ValueError("Agents must be separate instances.")

    results = []

    original_opponent = env.opponent

    # Generate an independent seed sequence for each pair.
    pair_seeds = np.random.SeedSequence(seed).spawn(n_pairs)

    try:
        for pair_index, pair_seq in enumerate(pair_seeds):

            # Separate team sampling from battle randomness.
            team_seed, battle_seq = pair_seq.spawn(2)

            rng = np.random.default_rng(team_seed)

            # Select two distinct teams from the team pool.
            team_indices = tuple(
                int(i) for i in rng.choice(
                    len(env.team_pool),
                    size=2,
                    replace=False,
                )
            )

            battle_seed = int(battle_seq.generate_state(1)[0])

            # Play both agent configurations using the same teams and battle seed.
            for swapped in (False, True):

                if swapped:
                    side0, side1 = agent_b, agent_a
                else:
                    side0, side1 = agent_a, agent_b

                # Wrap the side 1 agent as an environment opponent.
                env.set_opponent(
                    AgentOpponentAdapter(
                        side1,
                        env.action_codec,
                        env.obs_encoder,
                    )
                )

                result = run_battle(
                    env,
                    side0,
                    seed=battle_seed,
                    team_indices=team_indices,
                )

                # Store metadata identifying the battle and pair.
                result["pair_index"] = pair_index
                result["battle_index"] = len(results)
                result["batch_seed"] = seed
                result["swapped"] = swapped

                # Track the position of agent A independently of the environment's original perspective.
                agent_a_side = 1 if swapped else 0
                result["agent_a_side"] = agent_a_side

                winning_side = result["winning_side"]

                # Convert the battle outcome to agent A's perspective.
                if winning_side not in (0, 1):
                    result["agent_a_outcome"] = "draw"
                elif winning_side == agent_a_side:
                    result["agent_a_outcome"] = "win"
                else:
                    result["agent_a_outcome"] = "loss"

                results.append(result)

    finally:
        # Restore the original environment configuration.
        env.set_opponent(original_opponent)

    return results
