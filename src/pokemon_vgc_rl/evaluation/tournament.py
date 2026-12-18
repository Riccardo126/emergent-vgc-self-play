"""Round-robin tournaments for evaluating battle agents."""

from itertools import combinations
from typing import Any
from random import Random

from pokemon_vgc_rl.env import Gen7SinglesBattleEnv
from pokemon_vgc_rl.evaluation.agents import BaseAgent
from pokemon_vgc_rl.evaluation.battle_runner import run_paired_batch
from pokemon_vgc_rl.evaluation.metrics import summarize_paired_battles


def _validate_participants(agents: list[BaseAgent], n_pairs: int) -> None:
    if len(agents) < 2:
        raise ValueError("At least two agents are required.")

    if n_pairs <= 0:
        raise ValueError("Number of pairs must be positive.")

    names = [agent.name for agent in agents]

    # Unique names allow us to identify each participant, including different checkpoints of the same model.
    if len(set(names)) != len(names):
        raise ValueError("Agent names must be unique.")


def run_round_robin(
    env: Gen7SinglesBattleEnv,
    agents: list[BaseAgent],
    n_pairs: int = 50,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Evaluate every unique pair of tournament participants."""

    _validate_participants(agents, n_pairs)

    results = []

    # combinations generates every unique pair without
    # comparing an agent against itself or duplicating matchups.
    for i, (agent_a, agent_b) in enumerate(
        combinations(agents, 2)
    ):

        print(f"Evaluating {agent_a.name} vs {agent_b.name}")

        # Reuse the same seed across matchups to evaluate participants under comparable team assignments.
        records = run_paired_batch(
            env=env,
            agent_a=agent_a,
            agent_b=agent_b,
            n_pairs=n_pairs,
            seed=seed,
        )

        for record in records:

            # Pair indices restart within each matchup.
            # Store a matchup ID to distinguish them.
            record["matchup_id"] = f"matchup_{i}"

            # Preserve the original participant identities independently of the side occupied in each battle.
            record["agent_a_name"] = agent_a.name
            record["agent_b_name"] = agent_b.name

        results.extend(records)

    return results

def summarize_tournament(
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute pairwise tournament results."""

    if not results:
        raise ValueError("No tournament results available.")

    matchups = {}

    # Group battles by matchup before aggregating metrics.
    for record in results:
        matchup_id = record["matchup_id"]
        matchups.setdefault(matchup_id, []).append(record)

    names = list(dict.fromkeys(
        record[key]
        for record in results
        for key in ("agent_a_name", "agent_b_name")
    ))

    # Initialize the pairwise matrices.
    # None indicates that a matchup has not been evaluated.
    win_rates = {
        name: {opponent: None for opponent in names}
        for name in names
    }

    draw_rates = {
        name: {opponent: None for opponent in names}
        for name in names
    }

    matchup_summaries = {}

    for matchup_id, records in matchups.items():

        summary = summarize_paired_battles(records)

        a = summary["agent_a"]
        b = summary["agent_b"]

        name_a = a["name"]
        name_b = b["name"]

        # Store directional win rates from the perspective
        # of each participant, considering both sides.
        win_rates[name_a][name_b] = a["outcomes"]["win_rate"]
        win_rates[name_b][name_a] = b["outcomes"]["win_rate"]

        draw_rates[name_a][name_b] = a["outcomes"]["draw_rate"]
        draw_rates[name_b][name_a] = b["outcomes"]["draw_rate"]

        # Preserve the detailed performance and behavioral
        # metrics for each individual matchup.
        matchup_summaries[matchup_id] = summary

    return {
        "n_agents": len(names),
        "n_matchups": len(matchups),
        "n_battles": len(results),
        "participants": names,
        "win_rate_matrix": win_rates,
        "draw_rate_matrix": draw_rates,
        "matchups": matchup_summaries,
    }

def compute_elo(
    results: list[dict[str, Any]],
    initial_rating: float = 1000.0,
    k_factor: float = 32.0,
    order_seed: int = 42,
) -> dict[str, float]:
    """Compute Elo ratings from tournament battle records."""

    if not results:
        raise ValueError("No tournament results available.")

    if k_factor <= 0:
        raise ValueError("K-factor must be positive.")

    # Initialize all participants with the same rating.
    ratings = {
        record[key]: initial_rating
        for record in results
        for key in ("agent_a_name", "agent_b_name")
    }

    scores = {
        "win": 1.0,
        "draw": 0.5,
        "loss": 0.0,
    }

    # Sequential Elo depends on match order.
    # Shuffle a copy using a fixed seed to avoid systematically
    # favoring the original tournament execution order.
    ordered_results = list(results)
    Random(order_seed).shuffle(ordered_results)

    for record in ordered_results:

        name_a = record["agent_a_name"]
        name_b = record["agent_b_name"]

        rating_a = ratings[name_a]
        rating_b = ratings[name_b]

        # Expected score based on the rating difference.
        expected_a = 1 / (
            1 + 10 ** ((rating_b - rating_a) / 400)
        )

        score_a = scores[record["agent_a_outcome"]]

        # Both ratings must be updated using their original values before processing the next battle.
        change = k_factor * (score_a - expected_a)

        ratings[name_a] += change
        ratings[name_b] -= change

    # Return participants in descending rating order.
    return dict(sorted(
        ratings.items(),
        key=lambda item: item[1],
        reverse=True,
    ))
