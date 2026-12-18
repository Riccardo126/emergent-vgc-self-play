"""Metric computation for battle evaluation."""

from collections import Counter
from statistics import mean, pstdev
from typing import Any


def summarize_outcomes(
    results: list[dict[str, Any]],
    outcome_key: str = "outcome",
) -> dict[str, Any]:
    """Compute win, loss and draw statistics."""

    if not results:
        raise ValueError("No battle results available.")

    outcomes = Counter(
        result[outcome_key] for result in results
    )  # count how many battles ended with each possible outcome.

    if set(outcomes) - {"win", "loss", "draw"}:
        raise ValueError("Invalid battle outcome.")

    n_battles = len(results)

    return {
        "n_battles": n_battles,
        "wins": outcomes["win"],
        "losses": outcomes["loss"],
        "draws": outcomes["draw"],

        # Normalize each outcome by the total number of battles.
        "win_rate": outcomes["win"] / n_battles,
        "loss_rate": outcomes["loss"] / n_battles,
        "draw_rate": outcomes["draw"] / n_battles,
    }


def summarize_battles(
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute aggregate statistics from the side 0 perspective."""

    return {**summarize_outcomes(results), **_side0_performance(results)}


def _side0_performance(results: list[dict[str, Any]]) -> dict[str, Any]:

    rewards = [
        result["total_reward"] for result in results
    ]  # extract the cumulative reward of each battle.

    turns = [
        result["turns"] for result in results
    ]  # extract the duration of each battle.

    return {
        "n_battles": len(results),
        "mean_reward": mean(rewards),
        "std_reward": pstdev(rewards),

        "mean_turns": mean(turns),
        "std_turns": pstdev(turns),

        # Fraction of battles interrupted by the turn limit.
        "truncation_rate": mean(
            result["truncated"] for result in results
        ),

        # Total number of recorded side 0 fallback actions.
        "total_fallbacks": sum(
            result["fallback_count"] for result in results
        ),
    }

def safe_divide(
    numerator: int,
    denominator: int,
) -> float | None:
    """Compute a ratio while handling zero denominators."""

    # Return None instead of zero because an undefined metric is not the same as a metric with a value of zero.

    if denominator == 0:
        return None  # the metric is undefined when no relevant actions are available.

    return numerator / denominator


def summarize_behavior(
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute behavioral metrics from battle records."""

    if not results:
        raise ValueError("No battle results available.")

    # Aggregate counters before computing rates so that each observed action has equal weight across battles.
    # Averaging individual battle rates would instead give equal weight to battles regardless of their length.
    turns = sum(result["turns"] for result in results)
    switches = sum(result["switches"] for result in results)
    moves = sum(result["moves"] for result in results)
    status_moves = sum(result["status_moves"] for result in results)

    super_effective_moves = sum(
        result["super_effective_moves"] for result in results
    )

    struggles = sum(
        result["struggles"] for result in results
    )

    # Non-status regular moves are used as a proxy for damaging moves. Struggle is counted separately.
    non_status_moves = moves - status_moves

    return {
        "n_battles": len(results),
        "total_turns": turns,
        "total_switches": switches,
        "total_moves": moves,
        "total_status_moves": status_moves,
        "total_non_status_moves": non_status_moves,
        "total_super_effective_moves": super_effective_moves,
        "total_struggles": struggles,

        # Normalize each counter using its relevant denominator.
        "switch_rate": safe_divide(switches, turns),
        "status_move_rate": safe_divide(status_moves, moves),
        "super_effective_move_rate": safe_divide(
            super_effective_moves, non_status_moves
        ),
        "struggle_rate": safe_divide(struggles, turns),
    }

def summarize_paired_battles(
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute agent-specific metrics from a paired batch."""

    if not results:
        raise ValueError("No battle results available.")

    # Verify that each pair contains one battle for each side assignment.
    pairs = {}

    for result in results:
        pair_index = result["pair_index"]

        pairs.setdefault(pair_index, []).append(
            result["agent_a_side"]
        )

    if any(sorted(sides) != [0, 1] for sides in pairs.values()):
        raise ValueError("Incomplete or invalid battle pair.")

    # Separate records according to the identity of the agent occupying side 0.
    agent_a_records = [
        result for result in results
        if result["agent_a_side"] == 0
    ]

    agent_b_records = [
        result for result in results
        if result["agent_a_side"] == 1
    ]

    # Agent A outcomes are already recorded from its own perspective.
    outcomes_a = summarize_outcomes(
        results,
        outcome_key="agent_a_outcome",
    )

    # Agent B wins whenever agent A loses, and vice versa.
    # Draws remain unchanged.
    reverse_outcome = {
        "win": "loss",
        "loss": "win",
        "draw": "draw",
    }

    outcomes_b = summarize_outcomes([
        {
            "outcome": reverse_outcome[result["agent_a_outcome"]]
        }
        for result in results
    ])

    return {
        "n_pairs": len(pairs),
        "n_battles": len(results),

        "agent_a": {
            "name": agent_a_records[0]["agent"],
            "outcomes": outcomes_a,
            "side0_performance": _side0_performance(agent_a_records),
            "behavior": summarize_behavior(agent_a_records),
        },

        "agent_b": {
            "name": agent_b_records[0]["agent"],
            "outcomes": outcomes_b,
            "side0_performance": _side0_performance(agent_b_records),
            "behavior": summarize_behavior(agent_b_records),
        },
    }
