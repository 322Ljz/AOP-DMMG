"""Small data preparation helpers used by train.py and test.py."""

from __future__ import annotations

from typing import Sequence

from torch.utils.data import DataLoader, Subset

from .dataset import AOPDataset, FastaRecord


def create_dataloader(dataset, batch_size: int, shuffle: bool, num_workers: int, pin_memory: bool, drop_last: bool = False) -> DataLoader:
    """Create a DataLoader with deterministic-friendly defaults."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
    )


def subset_dataset(dataset: AOPDataset, indices: Sequence[int]) -> Subset:
    """Create a PyTorch subset from integer indices."""
    return Subset(dataset, list(indices))


def balanced_dry_run_records(records: Sequence[FastaRecord], per_class: int = 8) -> list[FastaRecord]:
    """Select a small class-balanced subset for dry-run checks."""
    positives = [record for record in records if record.label == 1][:per_class]
    negatives = [record for record in records if record.label == 0][:per_class]
    if not positives or not negatives:
        return list(records[: max(2, per_class)])
    return positives + negatives
