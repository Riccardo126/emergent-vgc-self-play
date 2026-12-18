"""Unit tests for evaluation metrics."""

import pytest

from pokemon_vgc_rl.evaluation.metrics import (
    safe_divide,
    summarize_outcomes,
    summarize_battles,
    summarize_behavior,
    summarize_paired_battles,
)


@pytest.fixture
def battle_records():
    """Create synthetic paired battle records with known outcomes."""

    return [
        {
            "agent": "agent_a",
            "opponent": "agent_b",
            "pair_index": 0,
            "agent_a_side": 0,
            "agent_a_outcome": "win",
            "outcome": "win",
            "total_reward": 1.0,
            "turns": 10,
            "switches": 2,
            "moves": 8,
            "status_moves": 4,
            "super_effective_moves": 2,
            "struggles": 0,
            "truncated": False,
            "fallback_count": 0,
        },
        {
            "agent": "agent_b",
            "opponent": "agent_a",
            "pair_index": 0,
            "agent_a_side": 1,
            "agent_a_outcome": "loss",
            "outcome": "win",
            "total_reward": 1.0,
            "turns": 20,
            "switches": 4,
            "moves": 14,
            "status_moves": 2,
            "super_effective_moves": 6,
            "struggles": 2,
            "truncated": False,
            "fallback_count": 0,
        },
    ]


def test_outcome_rates():
    """Verify win, loss and draw counts and rates."""

    results = [
        {"outcome": "win"},
        {"outcome": "win"},
        {"outcome": "loss"},
        {"outcome": "draw"},
    ]

    summary = summarize_outcomes(results)

    assert summary["n_battles"] == 4
    assert summary["win_rate"] == 0.5
    assert summary["loss_rate"] == 0.25
    assert summary["draw_rate"] == 0.25


def test_performance_metrics(battle_records):
    """Verify aggregate performance metrics."""

    summary = summarize_battles(battle_records)

    assert summary["mean_reward"] == 1.0
    assert summary["mean_turns"] == 15.0
    assert summary["std_turns"] == 5.0
    assert summary["truncation_rate"] == 0.0
    assert summary["total_fallbacks"] == 0


def test_behavior_metrics(battle_records):
    """Verify behavioral rates based on pooled action counters."""

    summary = summarize_behavior(battle_records)

    assert summary["switch_rate"] == pytest.approx(6 / 30)
    assert summary["status_move_rate"] == pytest.approx(6 / 22)
    assert summary["super_effective_move_rate"] == pytest.approx(8 / 16)
    assert summary["struggle_rate"] == pytest.approx(2 / 30)


def test_safe_divide():
    """Distinguish undefined rates from observed zero frequencies."""

    assert safe_divide(1, 2) == 0.5
    assert safe_divide(0, 5) == 0.0
    assert safe_divide(0, 0) is None


def test_empty_results():
    """Reject empty evaluation batches."""

    with pytest.raises(ValueError):
        summarize_battles([])

    with pytest.raises(ValueError):
        summarize_behavior([])

    with pytest.raises(ValueError):
        summarize_paired_battles([])


def test_paired_metrics(battle_records):
    """Verify that metrics are attributed to the correct agent."""

    summary = summarize_paired_battles(battle_records)

    assert summary["n_pairs"] == 1
    assert summary["n_battles"] == 2

    a = summary["agent_a"]
    b = summary["agent_b"]

    # Outcomes must consider both side assignments.
    assert a["outcomes"]["win_rate"] == 0.5
    assert b["outcomes"]["win_rate"] == 0.5

    # Behavioral counters must only include the corresponding
    # agent's battles played on side 0.
    assert a["behavior"]["total_moves"] == 8
    assert b["behavior"]["total_moves"] == 14

    assert a["behavior"]["status_move_rate"] == 0.5
    assert b["behavior"]["status_move_rate"] == pytest.approx(2 / 14)


def test_incomplete_pair(battle_records):
    """Reject pairs missing one of the side assignments."""

    with pytest.raises(ValueError):
        summarize_paired_battles(battle_records[:1])
