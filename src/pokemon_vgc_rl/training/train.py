"""Train one configuration with one seed.

Run from the repo root:
    python -m pokemon_vgc_rl.training.train --config full --seed 0
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from sb3_contrib import MaskablePPO
from stable_baselines3.common.logger import configure

from pokemon_vgc_rl.training.callbacks import AnnealCallback, BattleStatsCallback, SelfPlayCheckpointCallback
from pokemon_vgc_rl.training.checkpoints import checkpoint_path
from pokemon_vgc_rl.training.configs import CONFIGS
from pokemon_vgc_rl.training.envs import make_vec_env

LOG_ROOT = Path("logs")

# Shared by ALL configurations and seeds (the proposal requires identical settings).
N_ENVS = 8
TOTAL_TIMESTEPS = 2_000_000          # provisional: fixed after the smoke test (step 7)
SAVE_EVERY = 5                       # provisional: PPO updates between checkpoints
PPO_KWARGS = dict(
    n_steps=2048,                    # steps per env per rollout -> 2048 x 8 = 16,384 per update
    batch_size=512,
    n_epochs=10,
    learning_rate=3e-4,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.01,
    policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one configuration with one seed.")
    parser.add_argument("--config", required=True, choices=sorted(CONFIGS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timesteps", type=int, default=TOTAL_TIMESTEPS)
    parser.add_argument("--n-envs", type=int, default=N_ENVS)
    parser.add_argument("--save-every", type=int, default=SAVE_EVERY)
    parser.add_argument("--overwrite", action="store_true", help="replace an existing run with the same config and seed")
    args = parser.parse_args()

    config = CONFIGS[args.config]
    ckpt_dir = checkpoint_path(config.name, args.seed, 1).parent
    log_dir = LOG_ROOT / config.name / f"seed{args.seed}"

    if any(ckpt_dir.glob("*.zip")) and not args.overwrite:
        raise SystemExit(f"{ckpt_dir} already has checkpoints. Use --overwrite to replace this run.")
    log_dir.mkdir(parents=True, exist_ok=True)

    # Record exactly how this run was made, next to its logs.
    run_info = {"config": asdict(config), "seed": args.seed, "timesteps": args.timesteps,
                "n_envs": args.n_envs, "save_every": args.save_every, "ppo": PPO_KWARGS}
    (log_dir / "run_info.json").write_text(json.dumps(run_info, indent=2))

    env = make_vec_env(config, seed=args.seed, n_envs=args.n_envs)
    model = MaskablePPO("MlpPolicy", env, seed=args.seed, device="cpu", verbose=1, **PPO_KWARGS)
    model.set_logger(configure(str(log_dir), ["stdout", "csv"]))

    model.learn(
        total_timesteps=args.timesteps,
        callback=[
            AnnealCallback(config, args.timesteps),
            SelfPlayCheckpointCallback(config, args.seed, save_every=args.save_every),
            BattleStatsCallback(),
        ],
    )
    env.close()
    print(f"Done. Checkpoints in {ckpt_dir}, logs in {log_dir / 'progress.csv'}")


if __name__ == "__main__":
    main()