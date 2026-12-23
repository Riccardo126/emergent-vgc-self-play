"""SB3 callbacks used by the trainer."""

from __future__ import annotations

from stable_baselines3.common.callbacks import BaseCallback

from pokemon_vgc_rl.training.configs import RunConfig
from pokemon_vgc_rl.training.checkpoints import checkpoint_path
from pokemon_vgc_rl.training.envs import pool_opponents

class AnnealCallback(BaseCallback):
    """Before every rollout, sets the dense-reward weight alpha in all env copies."""

    def __init__(self, config: RunConfig, total_timesteps: int, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.config = config
        self.total_timesteps = total_timesteps

    def _on_rollout_start(self) -> None:
        progress = min(1.0, self.model.num_timesteps / self.total_timesteps)
        alpha = self.config.alpha(progress)
        self.training_env.env_method("set_dense_weight", alpha)
        self.logger.record("train/alpha", alpha)
        if self.verbose > 0:
            in_envs = self.training_env.get_attr("dense_weight")
            print(f"step {self.model.num_timesteps:>7}  progress {progress:.2f}  alpha {alpha:.2f}  envs {in_envs}")

    def _on_step(self) -> bool:
        return True

class SelfPlayCheckpointCallback(BaseCallback):
    """Every `save_every` PPO updates: save the model and add it to every env's PoolOpponent."""

    def __init__(self, config: RunConfig, seed: int, save_every: int = 5, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.config = config
        self.seed = seed
        self.save_every = save_every
        self.updates_done = 0
        self.version = 0

    def _on_rollout_end(self) -> None:
        self.updates_done += 1                 # PPO runs its update right after this

    def _on_rollout_start(self) -> None:
        if self.updates_done > 0 and self.updates_done % self.save_every == 0:
            self._save()

    def _on_training_end(self) -> None:
        self._save()                           # the final weights are never saved otherwise

    def _on_step(self) -> bool:
        return True

    def _save(self) -> None:
        self.version += 1
        path = checkpoint_path(self.config.name, self.seed, self.version)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save(path)

        opponents = pool_opponents(self.training_env)          # empty list for the 'bot' config
        for opp in opponents:
            opp.add_checkpoint(str(path), self.version)

        self.logger.record("pool/latest_version", self.version)
        if self.verbose > 0:
            window = opponents[0].window() if opponents else "-"
            print(f"update {self.updates_done:>4}  saved v{self.version:04d}  "
                  f"sent to {len(opponents)} opponents  window {window}")

def _ratio(a: int, b: int) -> float:
    return a / b if b > 0 else float("nan")       # nan = "nothing to measure", skipped by plots

class BattleStatsCallback(BaseCallback):
    """Collects win/loss and behaviour statistics of finished battles; logs them once per rollout."""

    def __init__(self, verbose: int = 0) -> None:
        super().__init__(verbose)
        self._reset()

    def _reset(self) -> None:
        self.battles = 0
        self.results = {"win": 0, "loss": 0, "tie": 0}
        self.totals: dict[str, int] = {}

    def _on_step(self) -> bool:
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if not done:
                continue                                          # this env copy is mid-battle
            self.battles += 1
            side = info.get("winning_side", -1)
            self.results["win" if side == 0 else "loss" if side == 1 else "tie"] += 1
            for key, value in info.get("episode_behavior", {}).items():
                self.totals[key] = self.totals.get(key, 0) + value
        return True

    def _on_rollout_end(self) -> None:
        if self.battles > 0:
            t = self.totals
            damaging = t.get("moves", 0) - t.get("status_moves", 0)
            self.logger.record("battle/n_battles", self.battles)
            for result, count in self.results.items():
                self.logger.record(f"battle/{result}_rate", count / self.battles)
            self.logger.record("battle/turns_per_battle", t.get("turns", 0) / self.battles)
            self.logger.record("behavior/switch_rate", _ratio(t.get("switches", 0), t.get("turns", 0)))
            self.logger.record("behavior/status_move_rate", _ratio(t.get("status_moves", 0), t.get("moves", 0)))
            self.logger.record("behavior/super_effective_rate", _ratio(t.get("super_effective_moves", 0), damaging))
        self._reset()