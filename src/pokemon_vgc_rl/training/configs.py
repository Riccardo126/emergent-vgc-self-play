"""The five training configurations from the proposal (+ the 25% sensitivity run)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RunConfig:
    name: str                  # folder name under checkpoints/ and logs/
    opponent: str              # "pool" = past checkpoints, "bot" = built-in greedy bot
    delta: float               # pool window [delta*v, v]
    reward: str                # "anneal", "sparse" or "dense"
    anneal_frac: float = 0.5   # fraction of training over which alpha goes from 1 to 0

    def alpha(self, progress: float) -> float:
        """Dense-reward weight at a training progress between 0.0 (start) and 1.0 (end)."""
        if self.reward == "sparse":
            return 0.0
        if self.reward == "dense":
            return 1.0
        return max(0.0, 1.0 - progress / self.anneal_frac)


CONFIGS: dict[str, RunConfig] = {
    "full":     RunConfig("full",     opponent="pool", delta=0.5, reward="anneal"),
    "naive":    RunConfig("naive",    opponent="pool", delta=1.0, reward="anneal"),
    "sparse":   RunConfig("sparse",   opponent="pool", delta=0.5, reward="sparse"),
    "dense":    RunConfig("dense",    opponent="pool", delta=0.5, reward="dense"),
    "bot":      RunConfig("bot",      opponent="bot",  delta=0.5, reward="anneal"),
    "full_a25": RunConfig("full_a25", opponent="pool", delta=0.5, reward="anneal", anneal_frac=0.25),
}