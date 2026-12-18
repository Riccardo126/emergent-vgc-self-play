"""Run and store reproducible evaluation experiments."""

import platform
import subprocess

from pathlib import Path
from typing import Any

from pokemon_vgc_rl.env import Gen7SinglesBattleEnv

from pokemon_vgc_rl.evaluation.agents import BaseAgent

from pokemon_vgc_rl.evaluation.battle_runner import (
    run_paired_batch,
)

from pokemon_vgc_rl.evaluation.metrics import (
    summarize_paired_battles,
)

from pokemon_vgc_rl.evaluation.export import (
    export_battles_csv,
    export_summary_json,
    export_matrix_csv,
    export_elo_csv,
)

from pokemon_vgc_rl.evaluation.tournament import (
    _validate_participants,
    run_round_robin,
    summarize_tournament,
    compute_elo,
)

from pokemon_vgc_rl.evaluation.non_transitivity import (
    detect_cycles,
)


def get_git_metadata() -> dict[str, Any]:
    """Record the current repository version."""

    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
        ).strip()

        # Check whether the working tree contains uncommitted changes.
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            text=True,
        ).strip()

        return {
            "git_commit": commit,
            "git_dirty": bool(status),
        }

    except (OSError, subprocess.CalledProcessError):
        return {
            "git_commit": None,
            "git_dirty": None,
        }


def _build_env_config(pool_seed: int) -> dict[str, Any]:
    """Build the standard evaluation environment configuration."""
    # Explicitly define environment parameters instead of
    # relying on defaults that could change in the future.
    return {
        "team_size": 3,
        "max_moves": 4,
        "n_pool_teams": 16,
        "pool_seed": pool_seed,
        "turn_limit": 100,
        "dense_weight": 0.0,
        "strict_action_mask": True,
    }


def _build_run_metadata(
    output_dir: Path, n_pairs: int, seed: int, env_config: dict[str, Any]
) -> dict[str, Any]:
    return {
        "run_id": output_dir.name,
        "n_pairs": n_pairs,
        "seed": seed,
        "environment": env_config,
        "python_version": platform.python_version(),
        **get_git_metadata(),
    }


def _prepare_output_dir(output_dir: Path, config: dict[str, Any]) -> None:
    # Prevent accidental replacement of existing experiments.
    output_dir.mkdir(parents=True, exist_ok=False)

    export_summary_json(
        config,
        output_dir / "config.json",
    )


def run_paired_experiment(
    agent_a: BaseAgent,
    agent_b: BaseAgent,
    output_dir: str | Path,
    n_pairs: int = 50,
    seed: int = 42,
    pool_seed: int = 42,
) -> dict[str, Any]:
    """Run a paired evaluation and save all experiment artifacts."""

    output_dir = Path(output_dir)

    env_config = _build_env_config(pool_seed)

    config = {
        **_build_run_metadata(output_dir, n_pairs, seed, env_config),
        "agent_a": agent_a.name,
        "agent_b": agent_b.name,
        "agent_a_checkpoint": getattr(agent_a, "checkpoint", None),
        "agent_b_checkpoint": getattr(agent_b, "checkpoint", None),
        "agent_a_class": type(agent_a).__name__,
        "agent_b_class": type(agent_b).__name__,
    }

    _prepare_output_dir(output_dir, config)

    env = Gen7SinglesBattleEnv(**env_config)

    try:
        results = run_paired_batch(
            env,
            agent_a,
            agent_b,
            n_pairs=n_pairs,
            seed=seed,
        )

        # Associate every battle record with its experiment.
        for result in results:
            result["run_id"] = config["run_id"]

        summary = summarize_paired_battles(results)

        export_battles_csv(
            results,
            output_dir / "battles.csv",
        )

        export_summary_json(
            summary,
            output_dir / "summary.json",
        )

        return summary

    finally:
        env.close()


def run_tournament_experiment(

    agents: list[BaseAgent],
    output_dir: str | Path,
    n_pairs: int = 50,
    seed: int = 42,
    pool_seed: int = 42,
    initial_rating: float = 1000.0,
    k_factor: float = 32.0,
    order_seed: int = 42,
    min_margin: float = 0.0,

) -> dict[str, Any]:
    """Run and export a complete round-robin tournament."""

    _validate_participants(agents, n_pairs)

    if k_factor <= 0:
        raise ValueError("K-factor must be positive.")

    if not 0.0 <= min_margin <= 1.0:
        raise ValueError("Invalid dominance margin.")

    output_dir = Path(output_dir)

    env_config = _build_env_config(pool_seed)

    config = {
        **_build_run_metadata(output_dir, n_pairs, seed, env_config),
        "experiment_type": "round_robin",
        "agents": [
            {
                "name": agent.name,
                "checkpoint": getattr(agent, "checkpoint", None),
                "class": type(agent).__name__,
            }
            for agent in agents
        ],
        "elo": {
            "initial_rating": initial_rating,
            "k_factor": k_factor,
            "order_seed": order_seed,
        },
        "non_transitivity": {
            "min_margin": min_margin,
        },
    }

    # Prevent overwriting previous experiments.
    _prepare_output_dir(output_dir, config)

    env = Gen7SinglesBattleEnv(**env_config)

    try:
        results = run_round_robin(
            env=env,
            agents=agents,
            n_pairs=n_pairs,
            seed=seed,
        )

        for result in results:
            result["run_id"] = config["run_id"]

        summary = summarize_tournament(results)

        ratings = compute_elo(
            results,
            initial_rating=initial_rating,
            k_factor=k_factor,
            order_seed=order_seed,
        )

        summary["elo_ratings"] = ratings

        cycles = detect_cycles(
            summary["win_rate_matrix"],
            min_margin=min_margin,
        )

        summary["non_transitivity"] = {
            "min_margin": min_margin,
            "n_cycles": len(cycles),
            "cycles": cycles,
        }

        export_battles_csv(
            results,
            output_dir / "battles.csv",
        )

        export_summary_json(
            summary,
            output_dir / "summary.json",
        )

        export_matrix_csv(
            summary["win_rate_matrix"],
            output_dir / "win_rate_matrix.csv",
        )

        export_matrix_csv(
            summary["draw_rate_matrix"],
            output_dir / "draw_rate_matrix.csv",
        )

        export_elo_csv(
            ratings,
            output_dir / "elo_ratings.csv",
        )

        return summary

    finally:
        env.close()
