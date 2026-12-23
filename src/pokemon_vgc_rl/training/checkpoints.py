"""Shared checkpoint naming. Person A (trainer) and Person B (opponents) both import this."""
from pathlib import Path

CHECKPOINT_ROOT = Path("checkpoints")


def checkpoint_path(run: str, seed: int, version: int) -> Path:
    """e.g. checkpoint_path("full", 0, 3) -> checkpoints/full/seed0/v0003.zip"""
    return CHECKPOINT_ROOT / run / f"seed{seed}" / f"v{version:04d}.zip"