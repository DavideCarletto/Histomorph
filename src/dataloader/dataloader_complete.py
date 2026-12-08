"""
dataloader_complete.py
======================
Shared dataloader factories for models that use HistologyCompletePatchDataset
(e.g. HistDiST and future models built on the Complete pipeline).

Functions
---------
create_normal_dataloader   : plain DataLoader, no weighting (val / test / debug)
create_balanced_dataloader : WeightedRandomSampler for a configurable DAB-high
                             fraction; epoch size defaults to len(dataset) but
                             can be overridden via ``num_samples``.
"""

import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

try:
    from accelerate import PartialState
except Exception:  # pragma: no cover
    PartialState = None

from .histdist_dataset import HistDiSTCompleteDataset


def _get_process_info():
    """Return (process_index, num_processes) using Accelerate or environment variables."""
    if PartialState is not None:
        try:
            state = PartialState()
            return int(state.process_index), int(state.num_processes)
        except Exception:
            pass
    rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    return rank, max(world, 1)


def seed_worker(worker_id: int) -> None:
    """Deterministic worker seeding for PyTorch DataLoader workers."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _make_dataset_and_seed(
    dataset_root: str,
    splits_config: str,
    split: str,
    sem_cache_dir: str = None,
    seed: int = 42,
    dataset_cls=None,
    **dataset_kwargs,
):
    """Seed everything (rank-aware) and instantiate the dataset.

    Parameters
    ----------
    dataset_cls:
        Dataset class to instantiate.  Defaults to HistDiSTCompleteDataset.
        Pass any other HistologyCompletePatchDataset subclass to reuse this
        factory for a different model.
    dataset_kwargs:
        Extra keyword arguments forwarded verbatim to the dataset constructor.
    """
    if dataset_cls is None:
        dataset_cls = HistDiSTCompleteDataset

    process_index, _ = _get_process_info()
    effective_seed = int(seed) + int(process_index)

    torch.manual_seed(effective_seed)
    random.seed(effective_seed)
    np.random.seed(effective_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(effective_seed)
        torch.cuda.manual_seed_all(effective_seed)

    generator = torch.Generator()
    generator.manual_seed(effective_seed)

    dataset = dataset_cls(
        root_dir=dataset_root,
        splits_config=splits_config,
        split=split,
        sem_cache_dir=sem_cache_dir,
        **dataset_kwargs,
    )
    if len(dataset) == 0:
        raise ValueError(
            f"No samples found for split={split!r} using dataset_root={dataset_root!r} "
            f"and splits_config={splits_config!r}. Check the pair IDs and patch layout."
        )
    return dataset, generator


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def create_normal_dataloader(
    dataset_root: str,
    splits_config: str,
    split: str,
    batch_size: int = 16,
    num_workers: int = 8,
    sem_cache_dir: str = None,
    seed: int = 42,
    dataset_cls=None,
    **dataset_kwargs,
) -> DataLoader:
    """Plain DataLoader — no weighted sampling.

    Intended for validation / test splits, or as a baseline for ablations.
    The dataloader is shuffled only for the ``train`` split.

    Parameters
    ----------
    dataset_cls:
        Dataset class (default: HistDiSTCompleteDataset).
    dataset_kwargs:
        Forwarded to the dataset constructor (e.g. ``max_samples`` for debug).
    """
    dataset, generator = _make_dataset_and_seed(
        dataset_root, splits_config, split,
        sem_cache_dir=sem_cache_dir, seed=seed,
        dataset_cls=dataset_cls, **dataset_kwargs,
    )
    is_train = (split == "train")
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,
        num_workers=num_workers,
        pin_memory=True,
        generator=generator if is_train else None,
        worker_init_fn=seed_worker,
    )


def create_balanced_dataloader(
    dataset_root: str,
    splits_config: str,
    split: str,
    batch_size: int = 16,
    num_workers: int = 8,
    sem_cache_dir: str = None,
    seed: int = 42,
    num_samples: int = None,
    target_dab_high_fraction: float = 0.5,
    dataset_cls=None,
    **dataset_kwargs,
) -> DataLoader:
    """DataLoader with a configurable expected DAB-high fraction.

    Only the ``train`` split is balanced; val/test fall back to a plain
    unshuffled DataLoader.

    Parameters
    ----------
    num_samples : int or None
        Number of samples drawn per epoch by the sampler.
        ``None``  → ``len(dataset)``  (full-size epoch, balanced).
        Set to a fixed value (e.g. ``20000``) to equalise epoch length
        across folds with different class distributions.
    target_dab_high_fraction : float
        Expected DAB-high fraction among samples drawn with replacement.
        The default 0.5 preserves the previous HistDiST behavior.
    dataset_cls:
        Dataset class (default: HistDiSTCompleteDataset).
    dataset_kwargs:
        Forwarded to the dataset constructor (e.g. ``max_samples`` for debug).
    """
    dataset, generator = _make_dataset_and_seed(
        dataset_root, splits_config, split,
        sem_cache_dir=sem_cache_dir, seed=seed,
        dataset_cls=dataset_cls, **dataset_kwargs,
    )

    if split != "train":
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            worker_init_fn=seed_worker,
        )

    target_dab_high_fraction = float(target_dab_high_fraction)
    weights = dataset.get_sample_weights(
        target_high_fraction=target_dab_high_fraction
    )
    n_dab_high = sum(1 for s in dataset.samples if s["class_label"] == 1)
    n_dab_low = len(dataset) - n_dab_high

    epoch_size = int(num_samples) if num_samples is not None else len(dataset)

    print(
        f"[BalancedSampler] {split}: total={len(dataset):,} "
        f"| dab_high={n_dab_high:,} dab_low={n_dab_low:,} "
        f"| target_dab_high={target_dab_high_fraction:.1%} "
        f"| epoch_size={epoch_size:,}"
        + (" (fixed)" if num_samples is not None else " (=dataset size)")
    )

    sampler = WeightedRandomSampler(
        weights=weights,
        num_samples=epoch_size,
        replacement=True,
        generator=generator,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
    )
