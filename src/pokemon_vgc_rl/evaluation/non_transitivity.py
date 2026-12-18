"""Detect non-transitive cycles between battle agents."""

from itertools import combinations
from typing import Any


def dominance_margin(
    win_rate_matrix: dict[str, dict[str, float | None]],
    agent_a: str,
    agent_b: str,
) -> float | None:
    """Compute the directional advantage of A over B."""

    win_a = win_rate_matrix[agent_a][agent_b]
    win_b = win_rate_matrix[agent_b][agent_a]

    # Missing matchups cannot establish dominance.
    if win_a is None or win_b is None:
        return None

    return win_a - win_b


def detect_cycles(
    win_rate_matrix: dict[str, dict[str, float | None]],
    min_margin: float = 0.0,
) -> list[dict[str, Any]]:
    """Detect directed dominance cycles of three agents."""

    if not 0.0 <= min_margin <= 1.0:
        raise ValueError("Invalid dominance margin.")

    participants = list(win_rate_matrix)
    cycles = []

    # Each unique triplet is evaluated only once.
    for a, b, c in combinations(participants, 3):

        # A cycle can occur in either direction.
        orientations = [
            (a, b, c),
            (a, c, b),
        ]

        for x, y, z in orientations:

            edges = [
                (x, y),
                (y, z),
                (z, x),
            ]

            margins = [
                dominance_margin(
                    win_rate_matrix,
                    winner,
                    loser,
                )
                for winner, loser in edges
            ]

            # Each edge must have a positive advantage
            # and satisfy the requested minimum margin.
            if all(
                m is not None
                and m > 0
                and m >= min_margin
                for m in margins
            ):
                cycles.append({
                    "agents": [x, y, z],
                    "edges": [
                        {
                            "winner": winner,
                            "loser": loser,
                            "margin": margin,
                        }
                        for (winner, loser), margin
                        in zip(edges, margins)
                    ],
                    "mean_margin": sum(margins) / 3,
                    "min_margin": min(margins),
                })

    return cycles
