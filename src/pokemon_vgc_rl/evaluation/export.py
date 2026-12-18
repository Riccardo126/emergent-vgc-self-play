"""Export battle records and evaluation summaries."""

import csv
import json
from pathlib import Path
from typing import Any


def export_battles_csv(
    results: list[dict[str, Any]],
    path: str | Path,
) -> None:
    """Save raw battle records to a CSV file."""

    if not results:
        raise ValueError("No battle results to export.")

    path = Path(path)

    # Create the output directory if it does not exist.
    path.parent.mkdir(parents=True, exist_ok=True)

    # Collect all available fields while preserving their order.
    # This also supports records containing optional metadata.
    fieldnames = list(dict.fromkeys(
        key
        for result in results
        for key in result
    ))

    # Exclusive creation prevents overwriting previous experiments.
    with path.open("x", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(results)


def export_summary_json(
    summary: dict[str, Any],
    path: str | Path,
) -> None:
    """Save aggregated evaluation metrics to a JSON file."""

    path = Path(path)

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("x", encoding="utf-8") as file:

        # Preserve the nested report structure.
        # Undefined metrics (None) are serialized as JSON null.
        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False,
        )


def load_battles_csv(
    path: str | Path,
) -> list[dict[str, Any]]:
    """Load battle records and restore their original data types."""

    # CSV readers return all values as strings.
    # Explicitly define which fields require type conversion.
    integer_fields = {
        "seed",
        "env_seed",
        "agent_seed",
        "batch_seed",
        "battle_index",
        "pair_index",
        "side0_team_index",
        "side1_team_index",
        "agent_a_side",
        "winning_side",
        "turns",
        "moves",
        "switches",
        "status_moves",
        "super_effective_moves",
        "struggles",
        "fallback_count",
    }

    float_fields = {"total_reward"}

    boolean_fields = {
        "terminated",
        "truncated",
        "swapped",
    }

    results = []

    with Path(path).open(
        newline="",
        encoding="utf-8",
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            result = {}

            for key, value in row.items():

                # Empty CSV cells represent missing values.
                if value is None or value == "":
                    result[key] = None

                elif key in integer_fields:
                    result[key] = int(value)

                elif key in float_fields:
                    result[key] = float(value)

                elif key in boolean_fields:

                    # Validate boolean values before conversion.
                    if value not in {"True", "False"}:
                        raise ValueError(
                            f"Invalid boolean value: {value}"
                        )

                    result[key] = value == "True"

                else:
                    # Agent names, outcomes and other textual fields.
                    result[key] = value

            results.append(result)

    return results


def export_matrix_csv(
    matrix: dict[str, dict[str, float | None]],
    path: str | Path,
) -> None:
    """Export a pairwise evaluation matrix to CSV."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    participants = list(matrix)

    with path.open("x", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        writer.writerow(["agent", *participants])

        for agent in participants:
            writer.writerow([
                agent,
                *[
                    matrix[agent][opponent]
                    for opponent in participants
                ],
            ])


def export_elo_csv(
    ratings: dict[str, float],
    path: str | Path,
) -> None:
    """Export Elo ratings in descending order."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    ordered_ratings = sorted(
        ratings.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    with path.open("x", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        writer.writerow(["rank", "agent", "elo"])

        for rank, (agent, rating) in enumerate(
            ordered_ratings,
            start=1,
        ):
            writer.writerow([rank, agent, rating])
