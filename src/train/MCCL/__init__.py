"""MCCL training package.

Keep package import side-effect free.  The legacy ``pipeline`` module is an
executable entry point with historical top-level import paths; importing it
here breaks consumers that only need the trainer.
"""

from .trainer import MCCLTrainer

__all__ = ["MCCLTrainer"]
