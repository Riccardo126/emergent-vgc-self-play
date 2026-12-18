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
│       ├── training/              # Module 2: Self-play training & reward annealing (upcoming)
│       └── evaluation/            # Module 3: Paired battles, behavior metrics and Elo tournaments
├── tests/
│   ├── test_engine_smoke.py       # Stack imports, seeded team pool, built-in bots smoke tests
│   ├── test_actions_gen7.py       # Exhaustive Gen 7 single-battle action & masking tests
│   ├── test_gym_env.py            # Gymnasium check_env, obs/reward checks, MaskablePPO test
│   ├── test_evaluation_agents.py
│   ├── test_evaluation_pipeline.py
│   └── test_metrics.py
├── pyproject.toml
└── requirements.txt               # Pinned dependencies
```

## File Descriptions

### Environment Module (`src/pokemon_vgc_rl/env/`)
- [`src/pokemon_vgc_rl/env/actions.py`](src/pokemon_vgc_rl/env/actions.py) — `Gen7SinglesActionSpace`: Discrete action space `Discrete(max_moves + (team_size - 1))` mapping `0..3` to the active Pokémon's moves and `4..end` to bench switches, with legality masking (PP > 0, not disabled, non-fainted bench) and automatic Struggle fallback when all moves are unusable. Supports 3v3, 4v4, and full 6v6 parties.
- [`src/pokemon_vgc_rl/env/teams.py`](src/pokemon_vgc_rl/env/teams.py) — `generate_team_pool` & `clone_team`: Bit-for-bit reproducible fixed pool of `N` teams (seeding both NumPy and Python's `random`), filtering out Gen 9 `Weather.SNOW` to keep weather strictly Gen 7 (`RAIN`, `SUN`, `SAND`), and isolating per-episode clones to prevent view leaks.
- [`src/pokemon_vgc_rl/env/observations.py`](src/pokemon_vgc_rl/env/observations.py) — `ObservationEncoder`: Compact 1D `float32` vector in `[-1.0, 1.0]` built strictly from `StateView` (imperfect information), encoding active HP fractions, remaining healthy counts, stat boosts, status conditions, speeds, move powers/categories/PP/STAB/type-effectiveness/priority, bench matchups, and Gen 7 field/side conditions.
- [`src/pokemon_vgc_rl/env/battle_env.py`](src/pokemon_vgc_rl/env/battle_env.py) — `Gen7SinglesBattleEnv` & `make_masked_env`: Standard Gymnasium wrapper with `sb3-contrib` `ActionMasker` compatibility, `set_dense_weight(alpha)` for dense-to-sparse reward annealing (HP damage + faints only, deliberately excluding super-effective/status shaping), and per-step behavioral logging (`is_switch`, `is_status_move`, `is_super_effective`).

### Verification Tests (`tests/`)
- [`tests/test_actions_gen7.py`](tests/test_actions_gen7.py) (21 tests): Verifies every Gen 7 single-battle action and rule — Physical/Special moves, STAB, type effectiveness (`0x` immunity, `0.5x`, `1x`, `2x`/`4x`), priority moves, recoil & drain/heal, status moves (Burn, Poison, Paralysis, Freeze + Fire thaw), self boosts & target debuffs, Protect, Gen 7 weathers (Rain/Sun/Sand) & terrains (Electric/Grassy/Misty/Psychic blocking priority), Trick Room (including speed-order reversal), side conditions & type change, pivot (`self_switch`) & phazing (`force_switch`), voluntary switching across all 5 bench slots in 6v6, switch-before-attack priority & boost reset, fainted-slot masking, PP exhaustion & disabled-move masking with Struggle fallback, simultaneous double switches, and absence of Gen 8/9 gimmicks.
- [`tests/test_engine_smoke.py`](tests/test_engine_smoke.py) (4 tests): Verifies stack imports, deterministic team pool generation (no Gen 9 Snow), team clone isolation, and built-in `RandomBattlePolicy`, `GreedyBattlePolicy`, and `TreeSearchBattlePolicy` singles battles.
- [`tests/test_gym_env.py`](tests/test_gym_env.py) (6 tests): Verifies official `gymnasium.utils.env_checker.check_env`, observation bounds/finiteness, imperfect-information isolation, dense-to-sparse reward annealing, turn-limit tie-breaker truncation, and end-to-end `sb3_contrib.MaskablePPO` rollout, training, and masked inference with `strict_action_mask=True`.

- [Evaluation agents](tests/test_evaluation_agents.py) checks legal actions, random sampling and MaskablePPO checkpoint loading.
- [Evaluation pipeline](tests/test_evaluation_pipeline.py) checks paired runs, reproducibility and CSV replay.
- [Metrics](tests/test_metrics.py) checks rates, side attribution and incomplete pairs.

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

## Evaluation framework

The Gen 7 environment and evaluation pipeline support built-in policies, uniform legal-action baselines and saved MaskablePPO agents. Self-play training and reward annealing experiments still require the training module and trained checkpoints.

### Quick start

After installation, run this example from the repository root. It plays six battles and saves the configuration, battle records and summary. Choose a fresh output directory for each run.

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

See the [evaluation guide](src/pokemon_vgc_rl/evaluation/README.md) for the training handoff, metric definitions, round-robin tournaments, Elo, cycles and plots.

## Running the Verification Tests

```powershell
.\.venv\Scripts\pytest.exe tests/
```

To also run upstream `vgc2` core unit tests:

```powershell
.\.venv\Scripts\pytest.exe external/pokemon-vgc-engine/test/test_2026_fixes.py external/pokemon-vgc-engine/test/test_elo.py external/pokemon-vgc-engine/test/test_meta.py
```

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
