# Emergent Battle Strategies in Pokémon VGC via Self-Play and Reward Annealing

**Group G03** — Reinforcement Learning Project (adapting Bansal et al., 2018 to discrete, turn-based, imperfect-information Pokémon single battles via `pokemon-vgc-engine` / `vgc2`).

## Project Structure

```text
RL_pokemon/
├── external/
│   └── pokemon-vgc-engine/        # Upstream vgc2==2.1.5 simulator (cloned from GitLab)
├── src/
│   └── pokemon_vgc_rl/
│       ├── env/                   # Module 1: Gymnasium wrapper, Gen 7 action masking, obs encoder, seeded team pools
│       │   ├── actions.py
│       │   ├── observations.py
│       │   ├── teams.py
│       │   └── battle_env.py
│       ├── training/              # Module 2: Self-play training & reward annealing
│       │   ├── configs.py
│       │   ├── opponents.py
│       │   ├── envs.py
│       │   ├── callbacks.py
│       │   ├── checkpoints.py
│       │   └── train.py
│       └── evaluation/            # Module 3: Elo tournament & emergent behavior evaluation (upcoming)
├── tests/
│   ├── test_engine_smoke.py       # Stack imports, seeded team pool, built-in bots smoke tests
│   ├── test_actions_gen7.py       # Exhaustive Gen 7 single-battle action & masking tests
│   ├── test_gym_env.py            # Gymnasium check_env, obs/reward checks, MaskablePPO test
│   └── test_opponents.py          # Frozen-checkpoint opponents & historical pool sampling tests
├── checkpoints/                   # Created by training: <config>/seed<N>/v0001.zip, ... (git-ignored)
├── logs/                          # Created by training: <config>/seed<N>/progress.csv, run_info.json (git-ignored)
├── pyproject.toml
└── requirements.txt               # Pinned dependencies
```

## File Descriptions

### Environment Module (`src/pokemon_vgc_rl/env/`)
- [`src/pokemon_vgc_rl/env/actions.py`](src/pokemon_vgc_rl/env/actions.py) — `Gen7SinglesActionSpace`: Discrete action space `Discrete(max_moves + (team_size - 1))` mapping `0..3` to the active Pokémon's moves and `4..end` to bench switches, with legality masking (PP > 0, not disabled, non-fainted bench) and automatic Struggle fallback when all moves are unusable. Supports 3v3, 4v4, and full 6v6 parties.
- [`src/pokemon_vgc_rl/env/teams.py`](src/pokemon_vgc_rl/env/teams.py) — `generate_team_pool` & `clone_team`: Bit-for-bit reproducible fixed pool of `N` teams (seeding both NumPy and Python's `random`), filtering out Gen 9 `Weather.SNOW` to keep weather strictly Gen 7 (`RAIN`, `SUN`, `SAND`), and isolating per-episode clones to prevent view leaks.
- [`src/pokemon_vgc_rl/env/observations.py`](src/pokemon_vgc_rl/env/observations.py) — `ObservationEncoder`: Compact 1D `float32` vector in `[-1.0, 1.0]` built strictly from `StateView` (imperfect information), encoding active HP fractions, remaining healthy counts, stat boosts, status conditions, speeds, move powers/categories/PP/STAB/type-effectiveness/priority, bench matchups, and Gen 7 field/side conditions.
- [`src/pokemon_vgc_rl/env/battle_env.py`](src/pokemon_vgc_rl/env/battle_env.py) — `Gen7SinglesBattleEnv` & `make_masked_env`: Standard Gymnasium wrapper with `sb3-contrib` `ActionMasker` compatibility, `set_dense_weight(alpha)` for dense-to-sparse reward annealing (HP damage + faints only, deliberately excluding super-effective/status shaping), and per-step behavioral logging (`is_switch`, `is_status_move`, `is_super_effective`).

### Training Module (`src/pokemon_vgc_rl/training/`)
- [`src/pokemon_vgc_rl/training/train.py`](src/pokemon_vgc_rl/training/train.py) — Command-line entry point: trains one configuration with one seed using `MaskablePPO`. Holds the PPO hyperparameters shared by all configurations.
- [`src/pokemon_vgc_rl/training/configs.py`](src/pokemon_vgc_rl/training/configs.py) — `RunConfig` & `CONFIGS`: the five configurations from the proposal plus the 25% annealing sensitivity run, and the `alpha(progress)` schedule.
- [`src/pokemon_vgc_rl/training/opponents.py`](src/pokemon_vgc_rl/training/opponents.py) — `ModelBattlePolicy` (makes a frozen checkpoint play as a `vgc2` bot, with action masking), `PoolOpponent` (samples a past checkpoint for each battle), and `MaskedRandomPolicy` (random legal moves, used until the first checkpoint exists).
- [`src/pokemon_vgc_rl/training/envs.py`](src/pokemon_vgc_rl/training/envs.py) — `make_vec_env`: builds the parallel environment copies (8 by default), each with its own opponent.
- [`src/pokemon_vgc_rl/training/callbacks.py`](src/pokemon_vgc_rl/training/callbacks.py) — `AnnealCallback` (updates the dense-reward weight), `SelfPlayCheckpointCallback` (saves checkpoints and adds them to the opponent pools), and `BattleStatsCallback` (logs battle results and behavior statistics).
- [`src/pokemon_vgc_rl/training/checkpoints.py`](src/pokemon_vgc_rl/training/checkpoints.py) — `checkpoint_path`: the shared checkpoint naming scheme.

### Verification Tests (`tests/`)
- [`tests/test_actions_gen7.py`](tests/test_actions_gen7.py) (21 tests): Verifies every Gen 7 single-battle action and rule — Physical/Special moves, STAB, type effectiveness (`0x` immunity, `0.5x`, `1x`, `2x`/`4x`), priority moves, recoil & drain/heal, status moves (Burn, Poison, Paralysis, Freeze + Fire thaw), self boosts & target debuffs, Protect, Gen 7 weathers (Rain/Sun/Sand) & terrains (Electric/Grassy/Misty/Psychic blocking priority), Trick Room (including speed-order reversal), side conditions & type change, pivot (`self_switch`) & phazing (`force_switch`), voluntary switching across all 5 bench slots in 6v6, switch-before-attack priority & boost reset, fainted-slot masking, PP exhaustion & disabled-move masking with Struggle fallback, simultaneous double switches, and absence of Gen 8/9 gimmicks.
- [`tests/test_engine_smoke.py`](tests/test_engine_smoke.py) (4 tests): Verifies stack imports, deterministic team pool generation (no Gen 9 Snow), team clone isolation, and built-in `RandomBattlePolicy`, `GreedyBattlePolicy`, and `TreeSearchBattlePolicy` singles battles.
- [`tests/test_gym_env.py`](tests/test_gym_env.py) (6 tests): Verifies official `gymnasium.utils.env_checker.check_env`, observation bounds/finiteness, imperfect-information isolation, dense-to-sparse reward annealing, turn-limit tie-breaker truncation, and end-to-end `sb3_contrib.MaskablePPO` rollout, training, and masked inference with `strict_action_mask=True`.
- [`tests/test_opponents.py`](tests/test_opponents.py) (5 tests): Verifies that frozen-checkpoint opponents and the random fallback only pick legal actions, that the pool window is correct for `δ = 0`, `0.5` and `1`, that sampled versions stay inside the window with each file loaded once, and that battles between two checkpoints run to the end.

### Configuration
- [`pyproject.toml`](pyproject.toml): Package metadata, dependency bounds, and `pytest` configuration.
- [`requirements.txt`](requirements.txt): Pinned dependency versions (`vgc2==2.1.5`, `gymnasium==1.0.0`, `numpy==2.2.6`, `torch==2.12.1`, `stable-baselines3==2.9.2`, `sb3-contrib==2.9.2`, `matplotlib==3.11.2`, `pytest==9.2.0`).

## Environment Setup

### Prerequisites
- Python 3.10+ (tested on Python 3.13.1)
- Git

### Installation (Windows PowerShell)

```powershell
# 1. Clone upstream pokemon-vgc-engine (if not already present)
git clone https://gitlab.com/DracoStriker/pokemon-vgc-engine.git external/pokemon-vgc-engine

# 2. Create and activate the virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install pinned dependencies and the local package
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps --no-build-isolation
```

### Installation (Linux / macOS)

```bash
git clone https://gitlab.com/DracoStriker/pokemon-vgc-engine.git external/pokemon-vgc-engine
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps --no-build-isolation
```

## Running the Verification Tests

```powershell
.\.venv\Scripts\pytest.exe tests/
```

To also run upstream `vgc2` core unit tests:

```powershell
.\.venv\Scripts\pytest.exe external/pokemon-vgc-engine/test/test_2026_fixes.py external/pokemon-vgc-engine/test/test_elo.py external/pokemon-vgc-engine/test/test_meta.py
```

## Training

### How It Works

The agent is trained with `MaskablePPO` against an opponent that plays the other side of each battle. Following Bansal et al. (2018), two mechanisms can be switched on or off by the configuration:

- **Historical opponent sampling**: a checkpoint is saved every 5 PPO updates and added to the opponent pool. At the start of each battle the opponent is drawn uniformly from the saved versions in `[δv, v]`, where `v` is the latest version. Opponents are frozen, and sample their moves from the policy instead of always taking the most likely one. Before the first checkpoint, the opponent plays random legal moves.
- **Dense-to-sparse reward annealing**: the reward is `sparse + α · dense`, where `sparse` is `+1` for a win and `-1` for a loss, and `dense` is HP damage dealt minus HP damage taken, plus `0.2` per opponent Pokémon fainted. `α` decreases linearly from 1 to 0 over the first half of training and is updated before every rollout.

### Configurations

| `--config` | Opponent | `δ` | Dense weight `α` | Role in the proposal |
| :--- | :--- | :--- | :--- | :--- |
| `full` | Checkpoint pool | `0.5` | 1 → 0 over the first 50% | Full method |
| `naive` | Latest checkpoint only | `1.0` | 1 → 0 over the first 50% | Ablation 1: naive self-play |
| `sparse` | Checkpoint pool | `0.5` | Always 0 | Ablation 2a: sparse reward only |
| `dense` | Checkpoint pool | `0.5` | Always 1 | Ablation 2b: fixed dense reward |
| `bot` | Built-in `GreedyBattlePolicy` | n/a | 1 → 0 over the first 50% | Single-agent baseline |
| `full_a25` | Checkpoint pool | `0.5` | 1 → 0 over the first 25% | Sensitivity study on the annealing horizon |

### Running a Training

```bash
python -m pokemon_vgc_rl.training.train --config full --seed 0
```

| Option | Default | Meaning |
| :--- | :--- | :--- |
| `--config` | required | One of the configurations above |
| `--seed` | `0` | Random seed, also used in the output folder name |
| `--timesteps` | `2000000` (provisional) | Environment steps collected by the learning agent (opponent steps are not counted) |
| `--n-envs` | `8` | Parallel environment copies |
| `--save-every` | `5` (provisional) | PPO updates between two checkpoints |
| `--overwrite` | off | Allow writing into a run folder that already has checkpoints |

Same `--timesteps`, `--n-envs` and `--save-every` for every configuration, so that the comparison is fair. 

Training runs on the CPU. As a reference, one `full` run of 20 million steps took about 4 hours 50 minutes (about 1,140 steps per second) and produced 245 checkpoints, 526 MB in total.

> **Note:** `--overwrite` replaces files with the same name but does not delete the old folder. If the new run is shorter, higher-numbered checkpoints from the old run remain, so delete the folder first.

### PPO Hyperparameters

Shared by all configurations and seeds (`PPO_KWARGS` in `train.py`):

| Parameter | Value |
| :--- | :--- |
| Steps per environment per rollout (`n_steps`) | 2048 (16,384 per update with 8 environments) |
| Batch size | 512 |
| Epochs per update | 10 |
| Learning rate | 3e-4 |
| Discount `gamma` / GAE `lambda` | 0.99 / 0.95 |
| Clip range | 0.2 |
| Entropy coefficient | 0.01 |
| Policy and value networks | Separate MLPs, two hidden layers of 256 units each |

### Outputs

- `checkpoints/<config>/seed<N>/v0001.zip, v0002.zip, ...`: saved models, in order. The last one holds the final weights. Load one with `MaskablePPO.load(path)`.
- `logs/<config>/seed<N>/run_info.json`: the exact settings of the run.
- `logs/<config>/seed<N>/progress.csv`: one row per PPO rollout. Besides the standard PPO metrics, it contains:

| Column | Meaning |
| :--- | :--- |
| `train/alpha` | Current dense-reward weight |
| `pool/latest_version` | Latest saved checkpoint (filled only in rows where one was saved) |
| `battle/win_rate`, `battle/loss_rate`, `battle/tie_rate` | Results of the battles finished in the rollout |
| `battle/n_battles`, `battle/turns_per_battle` | Number of finished battles and their average length |
| `behavior/switch_rate` | Switches / turns |
| `behavior/status_move_rate` | Status moves / moves used |
| `behavior/super_effective_rate` | Super-effective moves / damaging moves used |

In self-play, `battle/win_rate` is measured against opponents that improve together with the agent, so it can stay near 0.5 even while the agent gets stronger. Measuring real strength is the job of the evaluation module.

## Gen 7 Single-Battle Action Space

The environment models standard **Generation 7 2-player single battles** (1 active Pokémon per side with a benched party of `team_size - 1` Pokémon), explicitly excluding Gen 8 Dynamax/Gigantamax and Gen 9 Terastallization:

| Action Index | Meaning | `vgc2` Command | Legality Condition |
| :--- | :--- | :--- | :--- |
| `0 .. max_moves - 1` (`0..3`) | Use active Pokémon's move `i` | `(i, 0)` | `move.pp > 0 and not move.disabled` |
| `max_moves .. max_moves + (team_size - 2)` | Switch to reserve bench slot `r = action - max_moves` | `(-1, r)` | `not reserve[r].fainted()` |
| `0` (fallback when no move is usable) | **Struggle** | `(0, 0)` | Automatically enabled when all moves have `0` PP or are disabled |

- Supports any `team_size` (e.g., `3` for 3v3 Battle Spot Singles / default `vgc2`, `4`, or `6` for full 6v6 singles parties).
- Compatible with `sb3_contrib.MaskablePPO` via `make_masked_env(...)` (`ActionMasker`).

## Upstream `vgc2` Audit Notes

During environment setup and testing, several upstream `vgc2==2.1.5` implementation details were identified and handled in our wrapper without mutating upstream files:

1. **Turn-limit tie-breaker inversion**: In `BattleEngine.run_turn`, hitting `turn_limit` computes `winning_side = int(hp0 > hp1)` (which assigns `1` when side 0 has higher HP). `Gen7SinglesBattleEnv.step()` recomputes the true tie-breaker winner and sets `truncated=True`.
2. **Gen 9 Snow weather in random move generation**: `vgc2.util.generator.gen_move` can sample `Weather.SNOW` (a Gen 9 mechanic). `generate_team_pool(..., gen7_only_weather=True)` restricts generated weather moves to Gen 7 (`RAIN`, `SUN`, `SAND`).
3. **Team generator seeding**: `vgc2.util.generator` mixes NumPy's `Generator` with Python's global `random.sample`. `generate_team_pool` seeds and restores both RNGs for bit-for-bit reproducibility.
4. **All-disabled PP Struggle crash**: If the only moves with `pp > 0` are `disabled`, upstream `BattleEngine._perform_moves` raises `StopIteration`. `Gen7SinglesBattleEnv` guards this so Struggle executes cleanly.
5. **Known upstream engine behaviors to keep in mind during experiments**:
   - Forced replacement on faint is automatic (`first_from_reserve()`) rather than a separate mid-turn decision step.
   - `vgc2` has no held items, abilities, Mega Evolution, or Z-Moves (synthetic creature model per proposal Section 2 & Section 5).
   - In upstream `vgc2`, `BattlingPokemon.on_move_used` does not populate `last_used_move` (so `Disable` moves have no target move), `Status.SLEEP` initializes `_wake_turns = 0`, `heal > 0` scales by `damage * heal` (drain moves only), and `stealth_rock`/`poison_spikes`/`reflect`/`lightscreen` reference the acting side index in `BattleEngine`/`damage_calculator`. Keep these in mind when interpreting emergent status-move behavior in Stage 3.
