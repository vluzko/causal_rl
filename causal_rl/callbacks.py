"""Callbacks attached to every training run."""

import subprocess
from pathlib import Path
from typing import Any

import lightning as L

from causal_rl.configurable import Value

COMMIT = "commit"
MAIN_COMMIT = "main_commit"
CONFIG = "config"


def commit_hash() -> str | None:
    """Return the commit this repository has checked out, if there is one."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def trunk_commit() -> str | None:
    """Return the latest commit of the remote's default branch the checkout descends from."""
    try:
        result = subprocess.run(
            ["git", "merge-base", "HEAD", "origin/HEAD"],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


class StoreConfig(L.Callback):
    """Stores the run's config and the code's commits in every checkpoint."""

    def __init__(self, config: Value):
        self.config = config
        self.commit = commit_hash()
        self.main_commit = trunk_commit()

    def on_save_checkpoint(self, trainer, pl_module, checkpoint: dict[str, Any]):
        checkpoint[COMMIT] = self.commit
        checkpoint[MAIN_COMMIT] = self.main_commit
        checkpoint[CONFIG] = self.config


def default_callbacks(config: Value) -> tuple[L.Callback, ...]:
    """Return the callbacks every run gets, given its config with targets by name."""
    return (StoreConfig(config),)
