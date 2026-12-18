"""Integration tests for the evaluation pipeline."""

import json

from pokemon_vgc_rl.evaluation.agents import UniformRandomAgent
from pokemon_vgc_rl.evaluation.experiment import run_paired_experiment
from pokemon_vgc_rl.evaluation.export import load_battles_csv
from pokemon_vgc_rl.evaluation.metrics import summarize_paired_battles


def test_evaluation_pipeline(tmp_path):
    """Verify the complete evaluation pipeline and its reproducibility."""

    def experiment(output_dir):

        agent_a = UniformRandomAgent()
        agent_a.name = "random_a"

        agent_b = UniformRandomAgent()
        agent_b.name = "random_b"

        return run_paired_experiment(
            agent_a,
            agent_b,
            output_dir=output_dir,
            n_pairs=3,
            seed=42,
            pool_seed=42,
        )

    # Run two independent experiments with identical parameters.
    run_a = tmp_path / "run_a"
    run_b = tmp_path / "run_b"

    summary_a = experiment(run_a)
    summary_b = experiment(run_b)

    assert summary_a["n_battles"] == 6
    assert summary_a["n_pairs"] == 3

    # Verify that all experiment artifacts were generated.
    for filename in ("battles.csv", "summary.json", "config.json"):
        assert (run_a / filename).is_file()
        assert (run_b / filename).is_file()

    records_a = load_battles_csv(run_a / "battles.csv")
    records_b = load_battles_csv(run_b / "battles.csv")

    assert len(records_a) == 6

    # Verify that each pair uses identical battle conditions.
    for first, second in zip(records_a[::2], records_a[1::2]):
        assert first["seed"] == second["seed"]
        assert first["side0_team_index"] == second["side0_team_index"]
        assert first["side1_team_index"] == second["side1_team_index"]
        assert first["agent_a_side"] != second["agent_a_side"]

    # Verify correct action counter bookkeeping.
    for record in records_a:
        assert record["turns"] == (
            record["moves"]
            + record["switches"]
            + record["struggles"]
        )

    # Verify offline metric computation.
    assert summarize_paired_battles(records_a) == summary_a

    # Verify reproducibility across independently initialized runs.
    assert summary_a == summary_b

    # Run IDs differ intentionally between experiments.
    for record in records_a + records_b:
        record.pop("run_id")

    assert records_a == records_b

    with (run_a / "config.json").open() as file:
        config = json.load(file)

    assert config["seed"] == 42
    assert config["environment"]["dense_weight"] == 0.0
