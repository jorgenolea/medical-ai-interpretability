"""Unit tests for cluster-level deduplication and stratified splitting (PROTOCOL.md Section 3)."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from src.data.hashing import ImageRecord
from src.data.splitting import (
    SPLIT_COLUMNS,
    build_clusters,
    build_split_rows,
    compute_split_summary,
    separate_conflicting_clusters,
    stratified_cluster_split,
    write_split_csv,
)


def _spaced_hash(idx: int) -> int:
    """Encode an integer ID so any two distinct IDs have Hamming distance >= 4."""
    return (idx << 48) | (idx << 32) | (idx << 16) | idx


def _make_synthetic_dataset(tmp_path: Path) -> tuple[list[ImageRecord], np.ndarray]:
    """Create 122 synthetic records across 4 classes with duplicate clusters and 1 conflict."""
    classes = ["glioma", "meningioma", "notumor", "pituitary"]
    records: list[ImageRecord] = []
    hashes: list[int] = []
    next_id = 1

    for cls in classes:
        # 30 images per class: 20 singletons + 5 pairs (2 images each, cross-folder)
        for i in range(20):
            split = "Training" if i < 15 else "Testing"
            rel = f"{split}/{cls}/single_{i}.jpg"
            records.append(ImageRecord(rel, tmp_path / rel, cls, split))
            hashes.append(_spaced_hash(next_id))
            next_id += 1

        for p in range(5):
            h_val = _spaced_hash(next_id)
            next_id += 1
            for k, split in enumerate(("Training", "Testing")):
                rel = f"{split}/{cls}/pair_{p}_{k}.jpg"
                records.append(ImageRecord(rel, tmp_path / rel, cls, split))
                # Distance 0 or 1 within pair
                hashes.append(h_val ^ k)

    # Add 1 conflicting-label cluster (2 images with identical hash, different labels)
    conflict_hash = _spaced_hash(9999)
    records.append(
        ImageRecord("Training/glioma/conf_0.jpg", tmp_path / "c0.jpg", "glioma", "Training")
    )
    records.append(
        ImageRecord("Testing/meningioma/conf_1.jpg", tmp_path / "c1.jpg", "meningioma", "Testing")
    )
    hashes.extend([conflict_hash, conflict_hash])

    return records, np.array(hashes, dtype=np.uint64)


def test_split_invariants_and_reproducibility(tmp_path: Path) -> None:
    records, hashes = _make_synthetic_dataset(tmp_path)
    ratios = {"train": 0.70, "val": 0.15, "test": 0.15}

    all_clusters = build_clusters(records, hashes, threshold=2)
    clean, conflicting = separate_conflicting_clusters(all_clusters)

    assert len(conflicting) == 1
    assert sum(len(c.member_indices) for c in conflicting) == 2

    split_1 = stratified_cluster_split(clean, ratios=ratios, seed=0)
    split_2 = stratified_cluster_split(clean, ratios=ratios, seed=0)
    assert split_1 == split_2  # Reproducible from seed 0

    rows = build_split_rows(records, clean, split_1, compute_checksums=False)

    # Every retained image appears exactly once
    paths = [str(r["relative_path"]) for r in rows]
    assert len(paths) == len(set(paths)) == len(records) - 2

    # No cluster spans two splits
    cid_to_splits: dict[int, set[str]] = {}
    for r in rows:
        cid_to_splits.setdefault(int(r["cluster_id"]), set()).add(str(r["split"]))
    assert all(len(s) == 1 for s in cid_to_splits.values())

    # Class proportions close to 70/15/15
    by_class_split = Counter((str(r["label"]), str(r["split"])) for r in rows)
    for cls in ("glioma", "meningioma", "notumor", "pituitary"):
        total_c = sum(by_class_split[(cls, s)] for s in ("train", "val", "test"))
        assert abs(by_class_split[(cls, "train")] / total_c - 0.70) < 0.08
        assert abs(by_class_split[(cls, "val")] / total_c - 0.15) < 0.08
        assert abs(by_class_split[(cls, "test")] / total_c - 0.15) < 0.08

    # Cross-folder duplicate cluster count
    summary = compute_split_summary(records, all_clusters, clean, conflicting, split_1)
    # 5 cross-folder pairs * 4 classes + 1 conflicting cross-folder pair = 21
    assert summary["num_cross_folder_duplicate_clusters"] == 21
    assert summary["num_conflicting_clusters"] == 1


def test_write_split_csv_no_overwrite_guard(tmp_path: Path) -> None:
    out = tmp_path / "split_v1.csv"
    rows = [
        {
            "relative_path": "Training/glioma/a.jpg",
            "label": "glioma",
            "split": "train",
            "cluster_id": 0,
            "sha256": "abc123",
        }
    ]
    write_split_csv(rows, out, allow_overwrite=False)

    with out.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == SPLIT_COLUMNS

    # Frozen file must refuse overwrite
    with pytest.raises(FileExistsError):
        write_split_csv(rows, out, allow_overwrite=False)

    # Draft path allows overwrite
    write_split_csv(rows, out, allow_overwrite=True)
