"""Visualization utilities for evaluation experiments."""

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

def plot_pairwise_matrix(
    matrix: dict[str, dict[str, float | None]],
    output_path: str | Path,
    title: str = "Pairwise Win Rate",
    colorbar_label: str = "Win rate (%)",
) -> None:
    """Plot a pairwise evaluation matrix as a heatmap."""

    participants = list(matrix)

    if not participants:
        raise ValueError("Empty evaluation matrix.")

    # Convert rates to percentages.
    # Missing matchups are represented as NaN.
    values = np.array([
        [
            matrix[agent][opponent] * 100
            if matrix[agent][opponent] is not None
            else np.nan
            for opponent in participants
        ]
        for agent in participants
    ])

    size = max(6, len(participants) * 1.2)

    fig, ax = plt.subplots(
        figsize=(size + 2, size),
        layout="constrained",
    )

    cmap = plt.get_cmap("YlGnBu").copy()

    # Missing values must be visually distinct
    # from a win rate of zero.
    cmap.set_bad("#dddddd")

    image = ax.imshow(
        values,
        cmap=cmap,
        vmin=0,
        vmax=100,
    )

    fig.colorbar(
        image,
        ax=ax,
        label=colorbar_label,
    )

    ax.set_xticks(
        range(len(participants)),
        labels=participants,
        rotation=35,
        ha="right",
    )

    ax.set_yticks(
        range(len(participants)),
        labels=participants,
    )

    ax.set_xlabel("Opponent")
    ax.set_ylabel("Agent")
    ax.set_title(title)

    # Annotate every cell with its exact percentage.
    for i in range(len(participants)):
        for j in range(len(participants)):

            value = values[i, j]

            label = (
                "—"
                if np.isnan(value)
                else f"{value:.1f}%"
            )

            color = (
                "white"
                if not np.isnan(value) and value >= 60
                else "black"
            )

            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                color=color,
            )

    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def plot_elo_ratings(
    ratings: dict[str, float],
    output_path: str | Path,
) -> None:
    """Plot tournament participants ranked by Elo."""

    if not ratings:
        raise ValueError("No Elo ratings available.")

    ordered = sorted(
        ratings.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    names = [name for name, _ in ordered]
    scores = [rating for _, rating in ordered]

    fig, ax = plt.subplots(
        figsize=(9, max(4, len(names) * 0.6)),
        layout="constrained",
    )

    bars = ax.barh(
        names,
        scores,
        color="#528aac",
    )

    # Display the strongest agent at the top.
    ax.invert_yaxis()

    ax.bar_label(
        bars,
        fmt="%.1f",
        padding=5,
    )

    ax.margins(x=0.15)

    ax.set_title("Tournament Elo Ranking")
    ax.set_xlabel("Elo rating")
    ax.set_ylabel("Agent")

    ax.grid(
        axis="x",
        linestyle="--",
        alpha=0.3,
    )

    ax.set_axisbelow(True)

    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

def generate_tournament_plots(
    experiment_dir: str | Path,
) -> list[Path]:
    """Generate plots from a saved tournament."""

    experiment_dir = Path(experiment_dir)

    with (experiment_dir / "summary.json").open(
        encoding="utf-8"
    ) as file:
        summary: dict[str, Any] = json.load(file)

    figures_dir = experiment_dir / "figures"

    figures_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    win_path = figures_dir / "win_rate_heatmap.png"
    draw_path = figures_dir / "draw_rate_heatmap.png"
    elo_path = figures_dir / "elo_ranking.png"

    plot_pairwise_matrix(
        matrix=summary["win_rate_matrix"],
        output_path=win_path,
        title="Pairwise Win Rate",
        colorbar_label="Win rate (%)",
    )

    plot_pairwise_matrix(
        matrix=summary["draw_rate_matrix"],
        output_path=draw_path,
        title="Pairwise Draw Rate",
        colorbar_label="Draw rate (%)",
    )

    plot_elo_ratings(
        ratings=summary["elo_ratings"],
        output_path=elo_path,
    )

    return [win_path, draw_path, elo_path]
