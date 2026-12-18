# Evaluation Framework

Compare Gen 7 singles policies under the same team assignments, then inspect how they play. Start with two random agents to check the pipeline. For trained policies, see [Training integration](#training-integration).

## Architecture

```mermaid
flowchart TD
    A["Saved MaskablePPO"] --> B["PPOAgent"]
    C["Native BattlePolicy"] --> D["VGCPolicyAdapter"]
    B --> E["BaseAgent interface"]
    D --> E
    F["UniformRandomAgent"] --> E
    E --> G["Paired battles"]
    G --> H["Outcomes and behavior"]
    G --> I["Round-robin tournament"]
    I --> J["Matrices and Elo"]
    J --> K["Three-agent cycles"]
    H --> L["Experiment files"]
    J --> L
    K --> L
    L --> M["Tournament plots"]
```

## Module reference

| Module | Responsibility |
| --- | --- |
| [agents.py](agents.py) | Defines the action interface and converts between policy formats. |
| [battle_runner.py](battle_runner.py) | Use `run_battle` for one episode, `run_batch` for a fixed opponent or `run_paired_batch` to exchange sides. |
| [experiment.py](experiment.py) | Creates and closes the environment, records configuration and saves paired or tournament results. |
| [metrics.py](metrics.py) | Aggregates outcomes, side-specific performance and pooled action counts. |
| [tournament.py](tournament.py) | Schedules each unordered matchup once, builds matrices and computes Elo. |
| [non_transitivity.py](non_transitivity.py) | Finds directed three-agent cycles from pairwise win rates. |
| [export.py](export.py) | Writes CSV and JSON files and restores typed battle records from CSV. |
| [visualization.py](visualization.py) | Generates heatmaps and Elo rankings from a saved tournament. |

## Agent interfaces

`BaseAgent.reset(seed)` starts a battle. Implement `select_action(observation, action_mask, *, state_view=None, opponent_team_view=None)` to return one legal integer index. Give each tournament participant a unique name and a separate instance.

- `UniformRandomAgent` samples uniformly from legal indices, including switches. It provides an untrained baseline.
- `PPOAgent` passes the observation and mask to deterministic MaskablePPO inference. It checks the returned action before play.
- `VGCPolicyAdapter` brings a native bot into evaluation. It encodes the bot's battle command as an index. If the command fails validation, it samples a legal action and increments the fallback counter.
- `AgentOpponentAdapter` goes in the opposite direction. It builds an observation and mask from the opponent's view and decodes the chosen index into a simulator command. This lets any evaluation agent play side 1.

## Evaluation protocol

The experiment helpers use 3 Pokémon per team, 4 moves, 16 pool teams, strict masking and a 100-turn limit. Sparse evaluation isolates battle outcomes from the training reward schedule. The runner restores the original dense weight even after an exception. Use a separate environment for evaluation because each battle resets the episode.

For each pair, the runner samples two distinct team indices and plays twice with the same battle seed. Teams stay on their original sides. Agents exchange sides so each controls both teams. The runner translates the winner back to agent A's perspective. At the turn limit the environment uses its HP tie-breaker, so a truncated battle can still have a winner.

`seed` controls the pair schedule and battle randomness. `pool_seed` generates the team pool. Both default to 42. The examples use 2026 for illustration. Reserve a separate evaluation pool and check actual team overlap against training and validation before claiming held-out results.

## Metrics

With P pairs, each agent has **2P outcomes** and **P side 0 episodes**. Each section reports its own `n_battles`. Read win rates from `outcomes`. The paired summary omits duplicate rates from `side0_performance`. Standalone `summarize_battles` retains side 0 outcomes.

| Metric | Calculation per agent | Interpretation |
| --- | --- | --- |
| Win rate | wins / 2P | Success across both sides |
| Loss rate | losses / 2P | Defeats across both sides |
| Draw rate | draws / 2P | Tied outcomes |
| Mean reward | sum of episode returns / P | Sparse return on side 0 |
| Mean battle length | total turns / P | Typical duration on side 0 |
| Switch rate | switches / turns | Frequency of selected switches |
| Status move rate | status moves / moves | Share of moves devoted to status |
| Super-effective move rate | super-effective moves / non-status moves | Type advantage at action selection |
| Struggle rate | Struggles / turns | Frequency of forced Struggle |
| Truncation rate | truncated episodes / P | Frequency of reaching the limit |
| Fallback count | sum of recorded fallbacks | Native policy commands replaced on side 0 |

Behavior rates pool counts across side 0 episodes. Longer battles contribute more actions. Moves exclude switches and Struggle. A zero denominator produces JSON `null`. Reward and duration also include population standard deviations.

## Running experiments

Follow the [installation instructions](../../../README.md#environment-setup). Run the blocks in order from the repository root, using a fresh directory per run. The first two comparisons work without checkpoints.

### Random vs random

```python
from pokemon_vgc_rl.evaluation.agents import UniformRandomAgent
from pokemon_vgc_rl.evaluation.experiment import run_paired_experiment

a, b = UniformRandomAgent(), UniformRandomAgent()
a.name, b.name = "random_a", "random_b"
summary = run_paired_experiment(
    a, b, "results/random_pair", n_pairs=3, seed=42, pool_seed=2026
)
print(summary["agent_a"]["outcomes"])
```

### Random vs greedy

```python
from vgc2.agent.battle import GreedyBattlePolicy
from pokemon_vgc_rl.env.actions import Gen7SinglesActionSpace
from pokemon_vgc_rl.evaluation.agents import VGCPolicyAdapter

codec = Gen7SinglesActionSpace(team_size=3, max_moves=4)
greedy = VGCPolicyAdapter(GreedyBattlePolicy(), codec)
settings = dict(n_pairs=100, seed=42, pool_seed=2026)
run_paired_experiment(a, greedy, "results/random_greedy", **settings)
```

### PPO vs a bot and PPO vs PPO

Replace the example paths with the team's saved models.

```python
from pokemon_vgc_rl.evaluation.agents import PPOAgent

dense = PPOAgent.from_checkpoint("checkpoints/ppo_dense_100k.zip")
sparse = PPOAgent.from_checkpoint("checkpoints/ppo_sparse_100k.zip")
run_paired_experiment(dense, greedy, "results/dense_greedy", **settings)
run_paired_experiment(dense, sparse, "results/dense_vs_sparse", **settings)
```

### Round-robin and plots

```python
from pokemon_vgc_rl.evaluation.experiment import run_tournament_experiment
from pokemon_vgc_rl.evaluation.visualization import generate_tournament_plots

folder = "results/league"
league = run_tournament_experiment(
    [a, greedy, dense, sparse], folder, order_seed=42, min_margin=0.05, **settings
)
print(league["elo_ratings"])
print(generate_tournament_plots(folder))
```

### Recompute paired metrics offline

```python
from pokemon_vgc_rl.evaluation.export import load_battles_csv
from pokemon_vgc_rl.evaluation.metrics import summarize_paired_battles

rows = load_battles_csv("results/random_pair/battles.csv")
assert summarize_paired_battles(rows) == summary
```

For tournament CSVs use `summarize_tournament(rows)` to group by matchup before aggregating. Recompute Elo and cycles separately with the saved settings.

## Experiment outputs

Every run writes `config.json` (agents, checkpoint filenames where available, environment, seeds, Python and Git metadata), `battles.csv` (one row per game) and `summary.json` (aggregates). Git metadata comes from the working directory when available.

Tournaments add `win_rate_matrix.csv`, `draw_rate_matrix.csv` and `elo_ratings.csv`. Read each matrix row against the column opponent. The diagonal is undefined. Calling the plot helper creates `figures/win_rate_heatmap.png`, `figures/draw_rate_heatmap.png` and `figures/elo_ranking.png`.

## Training integration

| Training team provides | Evaluation use |
| --- | --- |
| MaskablePPO ZIP at each chosen training step | Load with `PPOAgent.from_checkpoint`. The filename stem becomes the default name. Override with `name=` for repeated filenames. |
| Matching observation encoder, ordering and preprocessing | Feed the same partial-information features. External normalization requires separate integration. |
| Matching action codec and masks | Preserve move slots 0–3 and reserve slots 4–5 for the standard experiment. |
| Training seed, pool configuration and team identities | Check separation and repeat across independent training runs. |
| Reward schedule, opponent history, step count and training commit | Keep a training manifest keyed by checkpoint filename. Evaluation stores the basename only. |
| Historical checkpoints and final models | Compare generations against the same baselines and one another. |

First run a short paired comparison against Greedy and inspect the masks, fallback counts and output configuration. Then freeze the evaluation protocol across training conditions. Use validation data for checkpoint selection.

## Research applications and limitations

Compare dense, sparse and annealed runs at matched training budgets. Track switching and move selection alongside win rate. In self-play, evaluate earlier generations to check whether gains persist against historical opponents.

Elo starts at 1000 by default, uses K = 32 and scores draws as 0.5. The seeded shuffle makes the update order reproducible. Ratings remain order-sensitive. Inspect the pairwise matrix for matchups a single ranking hides.

A cycle requires A beating B, B beating C and C beating A by positive differences between forward and reverse win rates, each at least `min_margin`. The default 0 accepts any positive edge. The example uses five percentage points. Neither cutoff establishes statistical significance.

Current logging covers side 0 actions only. Full two-sided behavior analysis requires additional environment instrumentation. Future work can estimate uncertainty by resampling whole pairs and repeating training seeds. Consult the [engine audit](../../../README.md#upstream-vgc2-audit-notes) before interpreting status effects.
